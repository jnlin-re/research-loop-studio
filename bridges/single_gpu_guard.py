"""
Strict Single-GPU Quota Guard for shared server `node106` (4x NVIDIA A100 80GB PCIe).

User Policy:
  - Maximum allowed GPUs without explicit prior user approval: **1 GPU**.
  - Must check `nvidia-smi` for a genuinely idle card if `CUDA_VISIBLE_DEVICES` is unset.
  - Must immediately abort if `CUDA_VISIBLE_DEVICES` exposes >1 GPU.
"""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

MAX_DEFAULT_GPUS = 1
MAX_EMERGENCY_TEMP_GPUS = 2
PINNED_SHARED_GPU_INDEX = 0
LOCK_FILE_PATH = Path.home() / ".gpu0_experiment.lock"
OWNER_FILE_PATH = Path.home() / ".gpu0_owner.json"
TEMP_2ND_GPU_AUDIT_PATH = Path.home() / ".gpu_temp_2nd_card_audit.jsonl"
_ACTIVE_LOCK_FH = None


def _probe_nvidia_smi() -> List[Dict[str, Any]]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True, timeout=10).strip()
    gpus: List[Dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        gpus.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "memory_used_mib": int(parts[2]),
                "memory_total_mib": int(parts[3]),
                "util_pct": int(parts[4]),
            }
        )
    return gpus


def _acquire_cross_thread_gpu_flock(
    owner_tag: str = "autoresearch-wam",
    wait_timeout_sec: int | None = None,
) -> Dict[str, Any]:
    """
    Cross-thread OS mutex (`/home/linjunnuo/.gpu0_experiment.lock`) shared between:
      - Thread A: AutoResearch Loop Studio (`~/autoresearch-wam`)
      - Thread B: Embodied Chip 4x3 Benchmark (`~/embodied-chip-bench`)
    Guarantees both threads strictly time-share the SAME single A100 (`GPU 0`),
    never exceeding the 1-GPU user quota and never corrupting each other's P99 latency runs.
    """
    global _ACTIVE_LOCK_FH
    if wait_timeout_sec is None:
        wait_timeout_sec = int(os.environ.get("GPU0_LOCK_TIMEOUT_SEC", "3600"))
    if os.name == "nt":
        return {"locked": False, "reason": "windows-local"}

    import fcntl

    LOCK_FILE_PATH.touch(exist_ok=True)
    fh = open(LOCK_FILE_PATH, "r+", encoding="utf-8")
    t0 = time.monotonic()
    while True:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() - t0 > wait_timeout_sec:
                fh.close()
                raise TimeoutError(
                    f"等待跨线程单卡互斥锁 {LOCK_FILE_PATH} 超时 ({wait_timeout_sec}s)，另一实验线程正在占用 GPU 0。"
                )
            time.sleep(1.0)

    meta = {
        "owner": owner_tag,
        "pid": os.getpid(),
        "gpu_index": PINNED_SHARED_GPU_INDEX,
        "acquired_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    OWNER_FILE_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _ACTIVE_LOCK_FH = fh

    def _release():
        global _ACTIVE_LOCK_FH
        try:
            if OWNER_FILE_PATH.exists():
                OWNER_FILE_PATH.unlink()
        except OSError:
            pass
        try:
            if _ACTIVE_LOCK_FH is not None:
                fcntl.flock(_ACTIVE_LOCK_FH.fileno(), fcntl.LOCK_UN)
                _ACTIVE_LOCK_FH.close()
                _ACTIVE_LOCK_FH = None
        except OSError:
            pass

    atexit.register(_release)
    return {"locked": True, "lock_file": str(LOCK_FILE_PATH), **meta}


def enforce_single_a100_quota(
    max_idle_mem_mib: int = 1024,
    max_idle_util_pct: int = 10,
    owner_tag: str = "autoresearch-wam",
    allow_temp_second_gpu: bool = False,
    temp_second_gpu_reason: str = "",
) -> Dict[str, Any]:
    """
    Call BEFORE importing/initializing `torch.cuda` (or immediately at script entrypoint).
    Default: strictly pins 1 GPU (`GPU 0`).
    Emergency OOM exception (authorized by user): if single 80GB VRAM is insufficient and
    `allow_temp_second_gpu=True` with a concrete `temp_second_gpu_reason`, allows temporary
    2-GPU burst (preferring NUMA-aligned `GPU 0,1`), logs an audit record, and emits a
    MANDATORY RED ALERT string that the agent MUST highlight in RED to the user!
    """
    lock_info = _acquire_cross_thread_gpu_flock(owner_tag=owner_tag)
    all_gpus = _probe_nvidia_smi()
    if not all_gpus:
        raise RuntimeError("未检测到任何 NVIDIA GPU (nvidia-smi 返回为空)。")

    max_allowed = MAX_EMERGENCY_TEMP_GPUS if allow_temp_second_gpu else MAX_DEFAULT_GPUS
    if allow_temp_second_gpu and not temp_second_gpu_reason.strip():
        raise ValueError("临时借用第 2 张 A100 必须提供明确的显存不足原因 (temp_second_gpu_reason)！")

    raw_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    chosen_indices: List[int] = []
    if raw_cvd:
        tokens = [t.strip() for t in raw_cvd.split(",") if t.strip()]
        if len(tokens) > max_allowed:
            raise PermissionError(
                f"配额门禁拦截：检测到 CUDA_VISIBLE_DEVICES='{raw_cvd}' ({len(tokens)} 张卡) 超出上限 ({max_allowed} 张)！"
                "默认仅限 1 张卡；仅当单卡 80GB 显存不足时可显式开启临时双卡并标红告知用户。"
            )
        chosen_indices = [int(t) for t in tokens]
    else:
        idle = [
            g["index"]
            for g in all_gpus
            if g["memory_used_mib"] <= max_idle_mem_mib and g["util_pct"] <= max_idle_util_pct
        ]
        if not idle:
            raise RuntimeError(
                f"node106 当前无空闲显卡 (全部显存占用 > {max_idle_mem_mib} MiB): {all_gpus}"
            )
        if allow_temp_second_gpu:
            if len(idle) < 2:
                raise RuntimeError(f"申请临时第 2 张卡失败：当前空闲卡不足 2 张 ({idle})。")
            # Prefer NUMA-0 pair (0, 1) if both idle
            chosen_indices = [0, 1] if (0 in idle and 1 in idle) else idle[:2]
        else:
            # STRICT PIN: never silently drift to another physical card (the previous version did, and the
            # lock ledger still said GPU 0). If GPU 0 is not idle, fail loudly so the user can decide.
            if PINNED_SHARED_GPU_INDEX not in idle:
                raise RuntimeError(
                    f"GPU {PINNED_SHARED_GPU_INDEX} 当前非空闲（可能被另一线程或其他用户占用），"
                    f"为遵守「共用同一张卡」约定已中止，未自动漂移到其他卡。空闲卡: {idle}。"
                )
            chosen_indices = [PINNED_SHARED_GPU_INDEX]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in chosen_indices)

    for idx in chosen_indices:
        matched = next((g for g in all_gpus if g["index"] == idx), None)
        if matched and matched["memory_used_mib"] > max_idle_mem_mib:
            raise RuntimeError(
                f"GPU {idx} 当前已被其他用户占用 ({matched['memory_used_mib']} MiB)，为避免干扰共享服务器已中止。"
            )

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch CUDA 不可用，请检查安装与驱动。")

    visible_count = torch.cuda.device_count()
    if visible_count > max_allowed:
        raise PermissionError(f"配额门禁拦截：torch.cuda.device_count()={visible_count} > {max_allowed}！")

    red_alert = None
    if visible_count == 2:
        red_alert = (
            f"🔴【标红告警：临时启用第 2 张 A100 ({os.environ['CUDA_VISIBLE_DEVICES']})】"
            f"触发线程={owner_tag} | 显存不足原因={temp_second_gpu_reason} | 任务结束后立即释放回单卡！"
        )
        audit_entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "owner": owner_tag,
            "gpus": chosen_indices,
            "reason": temp_second_gpu_reason,
            "red_alert": red_alert,
        }
        with open(TEMP_2ND_GPU_AUDIT_PATH, "a", encoding="utf-8") as af:
            af.write(json.dumps(audit_entry, ensure_ascii=False) + "\n")
        print(f"\033[1;31m{red_alert}\033[0m", flush=True)

    # Make the shared ledger record the physical card actually used (it used to hard-code GPU 0).
    try:
        if OWNER_FILE_PATH.exists():
            _meta = json.loads(OWNER_FILE_PATH.read_text(encoding="utf-8"))
            _meta["gpu_index"] = chosen_indices
            OWNER_FILE_PATH.write_text(json.dumps(_meta, indent=2), encoding="utf-8")
    except (OSError, ValueError):
        pass

    props = torch.cuda.get_device_properties(0)
    return {
        "physical_gpu_indices": chosen_indices,
        "physical_gpu_index": chosen_indices[0],
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "visible_device_count": visible_count,
        "temp_second_gpu_active": visible_count == 2,
        "mandatory_user_red_alert": red_alert,
        "cross_thread_mutex": lock_info,
        "device_name": props.name,
        "total_vram_gib": round(props.total_memory / (1024**3), 2),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    }
