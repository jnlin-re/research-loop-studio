#!/usr/bin/env python3
"""
ICML 2027 Track 1 — v5.1 4-GPU Sustained-Occlusion 28-Unseen-Task (N = 140) Suite
==================================================================================
Fixes the `occ_now = (not clean_unoccluded) and ((step_idx % 12) < 8)` modular leak
where `n_action_steps = 10` caused `step_idx = 10, 20` (`10 % 12 = 10 >= 8`,
`20 % 12 = 8 >= 8`) to be 100% unoccluded during the critical grasp-approach window.

Protocol:
  1. Stationary-camera (`pan_deg = 0.0` strictly) sanitized `PRO-DynRevisit` pre-exec:
       - 16 clean pre-shift obs across 4 free-air corridor stations
       - 1 sanitized collision-free target shift (`0.045 <= d <= 0.105` & `not env.check_success()`)
       - 4 clean post-shift re-observations across the 4 corridor stations
       - 16-step collision-free peripheral arm excursion at `pan_deg = 0.0` -> return `home_eef`
  2. TRUE SUSTAINED third-person foreground occlusion during closed-loop execution:
       - `occ_now = True` ALWAYS for EVERY execution chunk (`step_idx = 0, 10, 20, ... < max_steps`)
       - `occ_type = "full"` on `agentview`, while `wrist` camera remains clean!
       - Native official `V51_SUITE_MAX_STEPS = {220, 280, 300, 460}`.
  3. Evaluates ALL 28/28 held-out unseen tasks (`Tasks 3..9` across all 4 LIBERO suites)
     x 5 paired seeds (`seed_idx in 0..4`) = `N = 140` paired episodes/method (`840` rollouts)
     across 6 key methods:
       `no_mem`, `wrist_only_mask`, `fifo16_tight`, `same_key_1nn`, `worldmem_kin`, `spnw_v51_kin`.
  4. 4-GPU parallel coordinator + multi-worker pool (`--gpus 0,1,2,3 --workers_per_gpu 4` = 16
     workers) using greedy LPT + swap bin-packing over `(task, seed_idx)` clusters by total
     step budget (`max_steps * 6`), per-GPU `fcntl.flock` locks, `nvidia-smi < 2500 MiB` checks,
     atomic per-episode shard checkpoints, `--resume`, and B = 10,000 hierarchical cluster
     bootstrap + exact 2^28 Meet-in-the-Middle cluster sign-flip + Holm-Bonferroni tests.
"""
from __future__ import annotations

import os
import sys


def _preparse_cli_flag(flag: str) -> Optional[str]:
    for idx, tok in enumerate(sys.argv):
        if tok == flag and idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def _parse_gpu_list_str(raw_gpus: Optional[str]) -> list[int]:
    txt = (raw_gpus or "0,1,2,3").strip()
    out = [int(x.strip()) for x in txt.split(",") if x.strip()]
    if not out:
        raise ValueError("--gpus must specify at least one physical GPU index")
    return out


def _configure_early_env() -> None:
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    wid_str = _preparse_cli_flag("--worker_id")
    if wid_str is not None:
        try:
            wid = int(wid_str)
        except ValueError:
            wid = -1
        if wid >= 0:
            pgpu_str = _preparse_cli_flag("--physical_gpu")
            if pgpu_str is not None:
                phys_gpu = int(pgpu_str)
            else:
                gpus = _parse_gpu_list_str(_preparse_cli_flag("--gpus"))
                wpg = max(1, int(_preparse_cli_flag("--workers_per_gpu") or "4"))
                phys_gpu = gpus[wid // wpg]
            os.environ["CUDA_VISIBLE_DEVICES"] = str(phys_gpu)
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(phys_gpu)


from typing import Any, Dict, List, Optional, Sequence, Tuple

_configure_early_env()

import argparse
import atexit
import gc
import json
import math
import re
import signal
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, "/home/linjunnuo/research/LIBERO-PRO")
sys.path.insert(0, str(THIS_DIR))

import numpy as np
import run_libero_pro_pi05_spnw_a100 as R

# ---------------------------------------------------------------------------
# Paths, Frozen Stage-0 Hyperparameters, 28 Unseen Tasks & 6 Key Methods
# ---------------------------------------------------------------------------
DEFAULT_OUTPUT_JSON = (
    "/home/linjunnuo/research/outputs/a100_icml2027_v51_sustained_28unseen_140ep.json"
)
DEFAULT_SHARD_PREFIX = "/home/linjunnuo/research/outputs/a100_icml2027_v51_sustained_w"

ALL_SUITES: Tuple[str, ...] = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)

V51_SUITE_MAX_STEPS: Dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 460,
}

SUITE_INDEX_MAP: Dict[str, int] = {
    "libero_spatial": 0,
    "libero_object": 1,
    "libero_goal": 2,
    "libero_10": 3,
}

FROZEN_V51_HYPERPARAMETERS: Dict[str, Any] = {
    "sigma_loc": 0.05,
    "variable_knn_clip": [0.025, 0.050],
    "variable_knn_rule": "clip(d_knn / sqrt(2), 0.5 * sigma_loc, sigma_loc)",
    "lambda_rot": 0.10,
    "lambda_g": 4.0,
    "top_k": 3,
    "conformal_alpha": 0.01,
    "K": 16,
    "sigma_flush": 0.10,
    "r_support": 0.125,
    "zero_new_hyperparameters_over_v50": True,
}

SUSTAINED_6_METHODS: Tuple[str, ...] = (
    "no_mem",
    "wrist_only_mask",
    "fifo16_tight",
    "same_key_1nn",
    "worldmem_kin",
    "spnw_v51_kin",
)

BASELINE_5_METHODS: Tuple[str, ...] = (
    "no_mem",
    "wrist_only_mask",
    "fifo16_tight",
    "same_key_1nn",
    "worldmem_kin",
)

ALL_28_UNSEEN_TASKS: Tuple[Tuple[str, int, int], ...] = tuple(
    (suite, tid, s_idx)
    for tid in range(3, 10)
    for s_idx, suite in enumerate(ALL_SUITES)
)

SEEDS_PER_TASK: Tuple[int, ...] = (0, 1, 2, 3, 4)

DISP_MIN_M = 0.045
DISP_MAX_M = 0.105

_ACTIVE_GPU_LOCKS: List[Tuple[int, Any, Path]] = []
_LOCKS_ATEXIT_REGISTERED = False


def resolve_server_method_and_hyperparams(method_label: str) -> Tuple[str, Dict[str, Any]]:
    """Map benchmark method label to exact `pi05_spnw_server.py` method + hyperparams."""
    if method_label == "same_key_1nn":
        return "worldmem_kin", {
            "top_k": 1,
            "use_conformal_gate": True,
            "use_centered_innovation": True,
        }
    if method_label == "worldmem_kin":
        return "worldmem_kin", {
            "top_k": 3,
            "use_conformal_gate": True,
            "use_centered_innovation": True,
        }
    if method_label == "fifo16_tight":
        return "fifo16_tight", {
            "top_k": 3,
            "use_conformal_gate": True,
            "use_centered_innovation": True,
        }
    return method_label, {}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json_local(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Greedy Bin-Packing Schedule Across All Physical GPUs & Parallel Workers
# ---------------------------------------------------------------------------
def find_completed_clusters(output_path: Path, seed_base: int) -> set[Tuple[str, int, int]]:
    done: set[Tuple[str, int, int]] = set()
    if not output_path.is_file():
        return done
    try:
        doc = json.loads(output_path.read_text(encoding="utf-8"))
        pro_raw = doc.get("pro_dyn_revisit_raw") or doc.get("raw", {}).get("pro_dyn_revisit_raw", {})
    except Exception:
        return done
    for sname, tid, s_idx in ALL_28_UNSEEN_TASKS:
        tkey = f"{sname}__t{tid}"
        t_raw = pro_raw.get(tkey, {})
        for si in SEEDS_PER_TASK:
            ep_seed = int(seed_base + 2000 + 10000 * s_idx + 100 * tid + si)
            if all(
                any(isinstance(e, dict) and int(e.get("ep_seed", -1)) == ep_seed for e in t_raw.get(m, []))
                for m in SUSTAINED_6_METHODS
            ):
                done.add((sname, int(tid), int(si)))
    return done


def build_greedy_bin_packed_schedule(
    gpus: Sequence[int],
    workers_per_gpu: int,
    seed_indices: Sequence[int] = SEEDS_PER_TASK,
    completed_clusters: Optional[set[Tuple[str, int, int]]] = None,
) -> Dict[str, Any]:
    """
    Shard all pending `(task, seed_idx)` clusters (`28 unseen tasks x 5 seeds`, each running all 6
    methods) across `total_workers = len(gpus) * workers_per_gpu` global workers by greedy
    LPT bin-packing + pairwise swap refinement over step budget `max_steps * 6`, then
    distribute sorted bins via snake order across physical GPUs.
    """
    gpu_list = [int(g) for g in gpus]
    num_gpus = len(gpu_list)
    wpg = max(1, int(workers_per_gpu))
    total_workers = num_gpus * wpg
    n_methods = len(SUSTAINED_6_METHODS)
    done_set = completed_clusters or set()

    clusters: List[Dict[str, Any]] = []
    for sname, tid, s_idx in ALL_28_UNSEEN_TASKS:
        max_steps = V51_SUITE_MAX_STEPS[sname]
        budget = int(max_steps * n_methods)
        for si in seed_indices:
            if (sname, int(tid), int(si)) in done_set:
                continue
            clusters.append(
                {
                    "suite": sname,
                    "task_id": int(tid),
                    "suite_idx": int(s_idx),
                    "seed_idx": int(si),
                    "max_steps": int(max_steps),
                    "step_budget": budget,
                    "n_rollouts": n_methods,
                }
            )

    # LPT order: heaviest step budgets first, deterministic tie-break
    clusters.sort(
        key=lambda c: (-c["step_budget"], c["suite_idx"], c["task_id"], c["seed_idx"])
    )

    raw_bins: List[List[Dict[str, Any]]] = [[] for _ in range(total_workers)]
    raw_loads: List[int] = [0] * total_workers
    for cl in clusters:
        b_idx = min(range(total_workers), key=lambda i: (raw_loads[i], len(raw_bins[i]), i))
        raw_bins[b_idx].append(cl)
        raw_loads[b_idx] += cl["step_budget"]

    # Pairwise swap refinement between heaviest & lightest bins to tighten max-min span
    if total_workers > 1:
        improved = True
        while improved:
            improved = False
            b_max = max(range(total_workers), key=lambda i: raw_loads[i])
            b_min = min(range(total_workers), key=lambda i: raw_loads[i])
            cur_span = raw_loads[b_max] - raw_loads[b_min]
            if cur_span <= 0:
                break
            for ai, ca in enumerate(raw_bins[b_max]):
                for bi, cb in enumerate(raw_bins[b_min]):
                    diff = ca["step_budget"] - cb["step_budget"]
                    if 0 < diff < cur_span:
                        cand_loads = list(raw_loads)
                        cand_loads[b_max] -= diff
                        cand_loads[b_min] += diff
                        if (max(cand_loads) - min(cand_loads)) < cur_span:
                            raw_bins[b_max][ai], raw_bins[b_min][bi] = cb, ca
                            raw_loads = cand_loads
                            improved = True
                            break
                if improved:
                    break

    # Map bins sorted descending by load across GPUs via snake draft while preserving
    # `physical_gpu_id = gpus[global_worker_id // workers_per_gpu]`.
    ranked_bin_ids = sorted(range(total_workers), key=lambda i: (-raw_loads[i], i))
    worker_bins: List[List[Dict[str, Any]]] = [[] for _ in range(total_workers)]
    worker_loads: List[int] = [0] * total_workers
    for rank, b_idx in enumerate(ranked_bin_ids):
        row = rank // num_gpus
        col_raw = rank % num_gpus
        gpu_slot = col_raw if (row % 2 == 0) else (num_gpus - 1 - col_raw)
        wid = gpu_slot * wpg + row
        worker_bins[wid] = raw_bins[b_idx]
        worker_loads[wid] = raw_loads[b_idx]

    # Inside each worker, group clusters by `(suite, task_id, suite_idx)` sorted heaviest first
    # so `OffScreenRenderEnv` is instantiated AT MOST ONCE per distinct task on that worker.
    worker_task_groups: List[List[Dict[str, Any]]] = []
    worker_summaries: List[Dict[str, Any]] = []
    gpu_loads: Dict[int, int] = {g: 0 for g in gpu_list}
    gpu_rollouts: Dict[int, int] = {g: 0 for g in gpu_list}

    for wid in range(total_workers):
        phys_gpu = gpu_list[wid // wpg]
        grouped: Dict[Tuple[str, int, int], List[int]] = {}
        for cl in worker_bins[wid]:
            gk = (cl["suite"], cl["task_id"], cl["suite_idx"])
            grouped.setdefault(gk, []).append(cl["seed_idx"])

        task_groups: List[Dict[str, Any]] = []
        for (sname, tid, s_idx), s_list in sorted(
            grouped.items(),
            key=lambda kv: (-V51_SUITE_MAX_STEPS[kv[0][0]], kv[0][2], kv[0][1]),
        ):
            s_sorted = sorted(s_list)
            ms = V51_SUITE_MAX_STEPS[sname]
            task_groups.append(
                {
                    "suite": sname,
                    "task_id": int(tid),
                    "suite_idx": int(s_idx),
                    "task_key": f"{sname}__t{tid}",
                    "seed_indices": s_sorted,
                    "max_steps": int(ms),
                    "step_budget": int(ms * len(s_sorted) * n_methods),
                    "n_rollouts": int(len(s_sorted) * n_methods),
                }
            )
        worker_task_groups.append(task_groups)
        n_roll = sum(tg["n_rollouts"] for tg in task_groups)
        gpu_loads[phys_gpu] += worker_loads[wid]
        gpu_rollouts[phys_gpu] += n_roll
        worker_summaries.append(
            {
                "worker_id": wid,
                "physical_gpu_id": phys_gpu,
                "step_budget": worker_loads[wid],
                "n_clusters": len(worker_bins[wid]),
                "n_distinct_tasks": len(task_groups),
                "n_rollouts": n_roll,
                "tasks": [
                    f"{tg['task_key']}:s{','.join(str(x) for x in tg['seed_indices'])}"
                    for tg in task_groups
                ],
            }
        )

    min_w = min(worker_loads) if worker_loads else 0
    max_w = max(worker_loads) if worker_loads else 0
    return {
        "gpus": gpu_list,
        "workers_per_gpu": wpg,
        "total_workers": total_workers,
        "total_clusters": len(clusters),
        "total_rollouts": len(clusters) * n_methods,
        "total_step_budget": sum(worker_loads),
        "worker_step_budget_min": min_w,
        "worker_step_budget_max": max_w,
        "worker_step_budget_span": max_w - min_w,
        "worker_step_budget_ratio": round(max_w / float(max(1, min_w)), 4),
        "per_gpu_step_budget": {str(g): gpu_loads[g] for g in gpu_list},
        "per_gpu_rollouts": {str(g): gpu_rollouts[g] for g in gpu_list},
        "worker_task_groups": worker_task_groups,
        "worker_summaries": worker_summaries,
    }


# ---------------------------------------------------------------------------
# Multi-GPU `fcntl.flock` Acquisition & `nvidia-smi` Pre-Flight Checks
# ---------------------------------------------------------------------------
def _query_single_gpu_nvidia_smi(gpu_id: int) -> Dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_id),
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    line = out.splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    return {
        "index": int(parts[0]),
        "name": parts[1],
        "memory_used_mib": int(parts[2]),
        "memory_total_mib": int(parts[3]),
        "util_pct": int(parts[4]),
    }


def release_all_gpu_locks() -> None:
    global _ACTIVE_GPU_LOCKS
    if not _ACTIVE_GPU_LOCKS:
        return
    for gpu_id, fh, owner_path in reversed(_ACTIVE_GPU_LOCKS):
        try:
            if owner_path.exists():
                owner_path.unlink()
        except OSError:
            pass
        if fh is not None:
            if os.name != "nt":
                try:
                    import fcntl

                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                fh.close()
            except OSError:
                pass
    _ACTIVE_GPU_LOCKS = []


def acquire_multi_gpu_locks(
    gpus: Sequence[int],
    owner_tag_prefix: str = "research-icml2027-v51-sustained-28unseen",
    max_free_mem_mib: int = 2500,
    wait_timeout_sec: int = 3600,
    poll_sec: float = 5.0,
) -> Dict[str, Any]:
    """
    Acquire `/home/linjunnuo/.gpu{g}_experiment.lock` via `fcntl.flock` for EVERY GPU `g` in
    `gpus` (in deterministic sorted order) and verify `nvidia-smi -i {g} < 2500 MiB`.
    """
    global _ACTIVE_GPU_LOCKS, _LOCKS_ATEXIT_REGISTERED
    if not _LOCKS_ATEXIT_REGISTERED:
        atexit.register(release_all_gpu_locks)
        _LOCKS_ATEXIT_REGISTERED = True

    home_dir = Path("/home/linjunnuo") if Path("/home/linjunnuo").is_dir() else Path.home()
    sorted_gpus = sorted({int(g) for g in gpus})
    hw_per_gpu: Dict[str, Any] = {}

    for gpu_id in sorted_gpus:
        lock_path = home_dir / f".gpu{gpu_id}_experiment.lock"
        owner_path = home_dir / f".gpu{gpu_id}_owner.json"
        lock_meta: Dict[str, Any] = {"locked": False, "lock_file": str(lock_path)}

        if os.name != "nt":
            import fcntl

            lock_path.touch(exist_ok=True)
            fh = open(lock_path, "r+", encoding="utf-8")
            t0 = time.monotonic()
            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() - t0 > wait_timeout_sec:
                        fh.close()
                        release_all_gpu_locks()
                        raise TimeoutError(
                            f"Timed out waiting {wait_timeout_sec}s for GPU-{gpu_id} lock {lock_path}"
                        )
                    print(
                        f"[Wait-GPU{gpu_id}] Lock {lock_path} held by another process; retrying in {poll_sec:.0f}s...",
                        flush=True,
                    )
                    time.sleep(poll_sec)

            lock_meta = {
                "locked": True,
                "lock_file": str(lock_path),
                "owner": f"{owner_tag_prefix}-gpu{gpu_id}",
                "pid": os.getpid(),
                "gpu_index": gpu_id,
                "acquired_at": utc_now_iso(),
            }
            _ACTIVE_GPU_LOCKS.append((gpu_id, fh, owner_path))
            try:
                owner_path.write_text(json.dumps(lock_meta, indent=2), encoding="utf-8")
            except OSError:
                pass

        t_wait0 = time.monotonic()
        while True:
            gpu_info = _query_single_gpu_nvidia_smi(gpu_id)
            if gpu_info["memory_used_mib"] < max_free_mem_mib:
                print(
                    f"[GPU-{gpu_id} Lock Acquired] {gpu_info['name']} | "
                    f"used={gpu_info['memory_used_mib']} MiB < {max_free_mem_mib} MiB | "
                    f"util={gpu_info['util_pct']}% | lock={lock_path}",
                    flush=True,
                )
                hw_per_gpu[str(gpu_id)] = {
                    "physical_gpu_index": gpu_id,
                    "cuda_visible_devices": str(gpu_id),
                    "mujoco_egl_device_id": str(gpu_id),
                    "device_name": gpu_info["name"],
                    "memory_used_mib_at_start": gpu_info["memory_used_mib"],
                    "memory_total_mib": gpu_info["memory_total_mib"],
                    "util_pct_at_start": gpu_info["util_pct"],
                    "mutex": lock_meta,
                }
                break
            if time.monotonic() - t_wait0 > wait_timeout_sec:
                release_all_gpu_locks()
                raise RuntimeError(
                    f"GPU {gpu_id} busy ({gpu_info['memory_used_mib']} MiB >= {max_free_mem_mib} MiB) "
                    f"after {wait_timeout_sec}s; aborting safely."
                )
            print(
                f"[Wait-GPU{gpu_id}] Physical GPU {gpu_id} has {gpu_info['memory_used_mib']} MiB used "
                f"(>= {max_free_mem_mib} MiB, util {gpu_info['util_pct']}%); waiting {poll_sec:.0f}s...",
                flush=True,
            )
            time.sleep(poll_sec)

    return {"gpus": sorted_gpus, "per_gpu": hw_per_gpu}


class PinnedGPUPI05Client(R.PI05SPNWClient):
    """
    Pins `CUDA_VISIBLE_DEVICES` and `MUJOCO_EGL_DEVICE_ID` strictly to `self.physical_gpu_id`
    with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` while connecting inside the
    single-card visibility as `--device cuda:0`.
    """

    def __init__(
        self,
        physical_gpu_id: int,
        server_python: str,
        server_script: str,
        weights_dir: str,
        tokenizer_dir: str,
        socket_path: str,
        device: str = "cuda:0",
        startup_timeout_sec: float = 600.0,
    ):
        super().__init__(
            server_python=server_python,
            server_script=server_script,
            weights_dir=weights_dir,
            tokenizer_dir=tokenizer_dir,
            socket_path=socket_path,
            device=device,
            startup_timeout_sec=startup_timeout_sec,
        )
        self.physical_gpu_id = int(physical_gpu_id)

    def start(self) -> Dict[str, Any]:
        sp = Path(self.socket_path)
        if sp.exists():
            try:
                sp.unlink()
            except OSError:
                pass

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(self.physical_gpu_id)
        env["MUJOCO_EGL_DEVICE_ID"] = str(self.physical_gpu_id)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            self.server_python,
            self.server_script,
            "--socket_path",
            self.socket_path,
            "--weights_dir",
            self.weights_dir,
            "--tokenizer_dir",
            self.tokenizer_dir,
            "--device",
            self.device,
        ]
        print(
            f"[PinnedGPUPI05Client GPU {self.physical_gpu_id}] Spawning PI0.5 server: {' '.join(cmd)}",
            flush=True,
        )
        self.proc = subprocess.Popen(cmd, env=env)

        t0 = time.monotonic()
        while time.monotonic() - t0 < self.startup_timeout_sec:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"PI0.5 server on physical GPU {self.physical_gpu_id} exited prematurely "
                    f"with code {self.proc.returncode}"
                )
            if sp.exists():
                try:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.connect(self.socket_path)
                    self.sock = s
                    resp = self._rpc({"cmd": "ping"})
                    if resp.get("ok"):
                        self.server_info = resp
                        print(
                            f"[PinnedGPUPI05Client GPU {self.physical_gpu_id}] Connected in "
                            f"{time.monotonic() - t0:.1f}s | VRAM={resp.get('vram_alloc_mb')} MiB | "
                            f"keys={resp.get('visual_keys')}",
                            flush=True,
                        )
                        return resp
                except OSError:
                    if self.sock is not None:
                        try:
                            self.sock.close()
                        except OSError:
                            pass
                        self.sock = None
            time.sleep(0.5)

        self.close()
        raise TimeoutError(
            f"Timed out waiting {self.startup_timeout_sec}s for PI0.5 server on {self.socket_path}"
        )

    def reset_episode(
        self,
        method: str,
        gate_mode: str,
        ep_seed: int,
        hyperparams: Optional[Dict[str, Any]] = None,
        keep_memory: bool = False,
    ) -> None:
        self._rpc(
            {
                "cmd": "reset_episode",
                "method": method,
                "gate_mode": gate_mode,
                "ep_seed": int(ep_seed),
                "hyperparams": hyperparams or {},
                "keep_memory": bool(keep_memory),
            }
        )


# ---------------------------------------------------------------------------
# Statistical Suite (B = 10,000 Cluster Bootstrap + Exact 2^28 Meet-in-the-Middle Sign-Flip)
# ---------------------------------------------------------------------------
def holm_bonferroni_dict(pvals: Dict[str, float]) -> Dict[str, float]:
    if not pvals:
        return {}
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, float(p) * float(m - idx))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 9)
    return adj


def wilson_ci_95_local(wins: int, total: int, z: float = 1.959963984540054) -> List[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = wins / float(total)
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)]


def mcnemar_exact_p_local(seq_a: Sequence[bool], seq_b: Sequence[bool]) -> float:
    if len(seq_a) != len(seq_b) or len(seq_a) == 0:
        return 1.0
    b = sum(1 for a, bb in zip(seq_a, seq_b) if a and not bb)
    c = sum(1 for a, bb in zip(seq_a, seq_b) if (not a) and bb)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    else:
        chi2 = (abs(b - c) - 1.0) ** 2 / float(n)
        tail = 0.5 * math.erfc(math.sqrt(chi2 / 2.0))
    return round(min(1.0, 2.0 * tail), 9)


def exact_cluster_signflip_p(task_diffs: np.ndarray, max_exact_clusters: int = 34) -> float:
    """
    Exact two-sided paired Rademacher sign-flip permutation p-value at the independent
    TASK-CLUSTER level (`C` task-level mean differences).
    Uses Meet-in-the-Middle sorted two-sum enumeration for exact 2^C evaluation in
    O(2^(C/2) log 2^(C/2)), evaluating all 2^28 = 268,435,456 permutations exactly!
    """
    diffs = np.asarray(task_diffs, dtype=np.float64)
    c_num = int(diffs.shape[0])
    if c_num == 0:
        return 1.0
    obs_abs = abs(float(diffs.sum()))
    if obs_abs <= 1e-12:
        return 1.0

    tol = max(1e-12, 1e-9 * max(1.0, obs_abs))
    thr = max(1e-12, obs_abs - tol)
    if c_num <= 16:
        total_perms = 1 << c_num
        bit_pos = np.arange(c_num, dtype=np.uint32)
        masks = np.arange(0, total_perms, dtype=np.uint32)[:, None]
        bits = ((masks >> bit_pos[None, :]) & 1).astype(np.float64)
        signs = 2.0 * bits - 1.0
        perm_abs = np.abs(signs @ diffs)
        exceed = int(np.sum(perm_abs >= thr))
        return round(min(1.0, float(exceed) / float(total_perms)), 9)

    if c_num <= max_exact_clusters:
        c1 = c_num // 2
        c2 = c_num - c1
        d1 = diffs[:c1]
        d2 = diffs[c1:]

        n1 = 1 << c1
        b1 = (
            (np.arange(n1, dtype=np.uint32)[:, None] >> np.arange(c1, dtype=np.uint32)[None, :]) & 1
        ).astype(np.float64)
        sums1 = (2.0 * b1 - 1.0) @ d1

        n2 = 1 << c2
        b2 = (
            (np.arange(n2, dtype=np.uint32)[:, None] >> np.arange(c2, dtype=np.uint32)[None, :]) & 1
        ).astype(np.float64)
        sums2_sorted = np.sort((2.0 * b2 - 1.0) @ d2)

        cnt_hi = n2 - np.searchsorted(sums2_sorted, thr - sums1, side="left")
        cnt_lo = np.searchsorted(sums2_sorted, -thr - sums1, side="right")
        exceed = int(np.sum(cnt_hi, dtype=np.int64) + np.sum(cnt_lo, dtype=np.int64))
        total_perms = 1 << c_num
        return round(min(1.0, float(exceed) / float(total_perms)), 9)

    rng = np.random.default_rng(202705)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(100000, c_num))
    perm_abs = np.abs(signs @ diffs)
    pval = float((np.sum(perm_abs >= thr) + 1.0) / 100001.0)
    return round(min(1.0, pval), 9)


def hierarchical_cluster_bootstrap(
    method_task_outcomes: Dict[str, Dict[str, List[Tuple[Any, bool]]]],
    ref_method: str,
    n_boot: int = 10000,
    seed: int = 202751,
) -> Dict[str, Any]:
    """
    Two-Stage Paired Task-Cluster Hierarchical Bootstrap (`B = 10,000` resamples) +
    Exact 2^C Independent Task-Cluster Sign-Flip Test (exact 2^28 = 268,435,456!) +
    Holm-Bonferroni step-down family-wise adjustments.
    """
    methods = list(method_task_outcomes.keys())
    if not methods or ref_method not in method_task_outcomes:
        return {"error": f"ref_method '{ref_method}' not present in outcomes"}

    common_tasks = sorted(
        set.intersection(*(set(method_task_outcomes[m].keys()) for m in methods))
    )
    if not common_tasks:
        return {"error": "No common task clusters across methods"}

    aligned_per_task: List[np.ndarray] = []
    slot_counts: List[int] = []
    valid_tasks: List[str] = []
    for tkey in common_tasks:
        key_maps = [{k: float(v) for k, v in method_task_outcomes[m][tkey]} for m in methods]
        common_subkeys = sorted(set.intersection(*(set(km.keys()) for km in key_maps)))
        if not common_subkeys:
            continue
        mat_tc = np.array(
            [[km[sk] for sk in common_subkeys] for km in key_maps], dtype=np.float64
        )
        aligned_per_task.append(mat_tc)
        slot_counts.append(len(common_subkeys))
        valid_tasks.append(tkey)

    c_num = len(aligned_per_task)
    if c_num == 0:
        return {"error": "No aligned paired rollouts found within task clusters"}

    m_num = len(methods)
    ref_idx = methods.index(ref_method)
    rng = np.random.default_rng(seed)

    uniform_s = len(set(slot_counts)) == 1
    if uniform_s:
        s_num = slot_counts[0]
        data = np.stack(aligned_per_task, axis=1)  # [M, C, S]
        cluster_idx = rng.integers(0, c_num, size=(n_boot, c_num))
        seed_idx = rng.integers(0, s_num, size=(n_boot, c_num, s_num))
        c_exp = np.broadcast_to(cluster_idx[:, :, None], (n_boot, c_num, s_num))
        boot_samples = data[:, c_exp, seed_idx]  # [M, B, C, S]
        boot_sr = boot_samples.mean(axis=(2, 3)) * 100.0
        obs_sr = data.mean(axis=(1, 2)) * 100.0
        task_means = data.mean(axis=2) * 100.0
        n_total_paired = c_num * s_num
    else:
        boot_sr = np.zeros((m_num, n_boot), dtype=np.float64)
        for b in range(n_boot):
            c_draw = rng.integers(0, c_num, size=c_num)
            num_acc = np.zeros(m_num, dtype=np.float64)
            den_acc = 0
            for ci in c_draw:
                mat_tc = aligned_per_task[ci]
                sc = mat_tc.shape[1]
                s_draw = rng.integers(0, sc, size=sc)
                num_acc += mat_tc[:, s_draw].sum(axis=1)
                den_acc += sc
            boot_sr[:, b] = (num_acc / max(1, den_acc)) * 100.0
        obs_sr = np.array(
            [
                100.0
                * sum(mat[mi].sum() for mat in aligned_per_task)
                / float(sum(slot_counts))
                for mi in range(m_num)
            ],
            dtype=np.float64,
        )
        task_means = np.array(
            [[100.0 * float(mat[mi].mean()) for mat in aligned_per_task] for mi in range(m_num)],
            dtype=np.float64,
        )
        n_total_paired = int(sum(slot_counts))

    per_method_report: Dict[str, Any] = {}
    for mi, mname in enumerate(methods):
        ci_lo, ci_hi = np.quantile(boot_sr[mi], [0.025, 0.975])
        se_boot = float(np.std(boot_sr[mi], ddof=1))
        t_se = float(np.std(task_means[mi], ddof=1) / math.sqrt(c_num)) if c_num > 1 else 0.0
        per_method_report[mname] = {
            "observed_sr_pct": round(float(obs_sr[mi]), 2),
            "task_cluster_mean_sr_pct": round(float(task_means[mi].mean()), 2),
            "task_cluster_analytic_se_pct": round(t_se, 2),
            "cluster_bootstrap_se_pct": round(se_boot, 2),
            "cluster_bootstrap_ci_95_pct": [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        }

    comparisons: Dict[str, Any] = {}
    boot_two_pvals: Dict[str, float] = {}
    boot_one_pvals: Dict[str, float] = {}
    signflip_pvals: Dict[str, float] = {}

    ref_boot = boot_sr[ref_idx]
    ref_task_m = task_means[ref_idx]

    for mi, mname in enumerate(methods):
        if mi == ref_idx:
            continue
        diff_boot = ref_boot - boot_sr[mi]
        obs_diff = float(obs_sr[ref_idx] - obs_sr[mi])
        d_lo, d_hi = np.quantile(diff_boot, [0.025, 0.975])
        d_se = float(np.std(diff_boot, ddof=1))

        le_zero = float(np.sum(diff_boot <= 0.0))
        ge_zero = float(np.sum(diff_boot >= 0.0))
        p_one = (le_zero + 1.0) / float(n_boot + 1)
        p_two = min(
            1.0,
            2.0 * min((le_zero + 1.0) / float(n_boot + 1), (ge_zero + 1.0) / float(n_boot + 1)),
        )

        tdiffs = ref_task_m - task_means[mi]
        p_signflip = exact_cluster_signflip_p(tdiffs)

        n_tasks_ref_wins = int(np.sum(tdiffs > 1e-9))
        n_tasks_base_wins = int(np.sum(tdiffs < -1e-9))
        n_tasks_tied = int(c_num - n_tasks_ref_wins - n_tasks_base_wins)

        boot_one_pvals[mname] = round(p_one, 9)
        boot_two_pvals[mname] = round(p_two, 9)
        signflip_pvals[mname] = p_signflip

        comparisons[mname] = {
            "delta_sr_pct": round(obs_diff, 2),
            "cluster_bootstrap_diff_se_pct": round(d_se, 2),
            "cluster_bootstrap_diff_ci_95_pct": [round(float(d_lo), 2), round(float(d_hi), 2)],
            "cluster_bootstrap_one_sided_p": round(p_one, 9),
            "cluster_bootstrap_two_sided_p": round(p_two, 9),
            "exact_cluster_signflip_two_sided_p": p_signflip,
            "task_cluster_win_loss_tie": [n_tasks_ref_wins, n_tasks_base_wins, n_tasks_tied],
        }

    holm_boot_two = holm_bonferroni_dict(boot_two_pvals)
    holm_boot_one = holm_bonferroni_dict(boot_one_pvals)
    holm_signflip = holm_bonferroni_dict(signflip_pvals)
    for mname in comparisons:
        comparisons[mname]["cluster_bootstrap_two_sided_holm_p"] = holm_boot_two[mname]
        comparisons[mname]["cluster_bootstrap_one_sided_holm_p"] = holm_boot_one[mname]
        comparisons[mname]["exact_cluster_signflip_holm_p"] = holm_signflip[mname]

    return {
        "reference_method": ref_method,
        "n_task_clusters": c_num,
        "n_paired_rollouts_per_method": n_total_paired,
        "n_bootstrap_resamples": n_boot,
        "exact_signflip_permutations": (1 << c_num) if c_num <= 34 else 100000,
        "task_clusters": valid_tasks,
        "per_method": per_method_report,
        "vs_reference": comparisons,
    }


def summarize_v51_episodes(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(eps)
    wins = sum(1 for e in eps if e.get("success", False))
    sr = round(100.0 * wins / total, 2) if total > 0 else 0.0
    ci = wilson_ci_95_local(wins, total)

    tp = sum(int(e["stats"].get("autogate_tp", 0)) for e in eps)
    fp = sum(int(e["stats"].get("autogate_fp", 0)) for e in eps)
    tn = sum(int(e["stats"].get("autogate_tn", 0)) for e in eps)
    fn = sum(int(e["stats"].get("autogate_fn", 0)) for e in eps)
    fpr = round(fp / float(fp + tn), 6) if (fp + tn) > 0 else 0.0

    cf_fp = sum(int(e["stats"].get("clean_frame_fp", 0)) for e in eps)
    cf_tn = sum(int(e["stats"].get("clean_frame_tn", 0)) for e in eps)
    clean_fpr = round(cf_fp / float(cf_fp + cf_tn), 6) if (cf_fp + cf_tn) > 0 else fpr

    has_pos = (tp + fn) > 0
    prec = round(tp / float(tp + fp), 4) if (has_pos and (tp + fp) > 0) else (0.0 if has_pos else None)
    rec = round(tp / float(tp + fn), 4) if has_pos else None
    f1 = (
        round(2.0 * prec * rec / (prec + rec), 4)
        if (prec is not None and rec is not None and (prec + rec) > 0)
        else (0.0 if has_pos else None)
    )

    corrupt_writes_total = sum(int(e["stats"].get("corrupt_writes", 0)) for e in eps)
    corrupt_blocks_total = sum(int(e["stats"].get("corrupt_blocks_written", 0)) for e in eps)
    act_ms = [
        float(e["stats"].get("mean_act_ms", 0.0))
        for e in eps
        if float(e["stats"].get("mean_act_ms", 0.0)) > 0.0
    ]
    ret_ms = [float(e["stats"].get("mean_retrieve_ms", 0.0)) for e in eps]
    p95_ret_ms = [float(e["stats"].get("p95_retrieve_ms", 0.0)) for e in eps]
    sigma_effs = [
        float(e["stats"].get("mean_sigma_eff_m", 0.05))
        for e in eps
        if e["stats"].get("mean_sigma_eff_m") is not None
    ]
    vram_peaks = [float(e["stats"].get("peak_vram_mb", 0.0)) for e in eps]
    step_list = [int(e.get("steps_to_success") or e.get("steps", 0)) for e in eps]
    total_sim_steps = sum(int(e.get("steps", 0)) for e in eps)
    exec_chunks_tot = sum(int(e.get("exec_chunks_total", 0)) for e in eps)
    exec_chunks_occ = sum(int(e.get("exec_chunks_occluded", 0)) for e in eps)

    return {
        "wins": wins,
        "total": total,
        "success_rate_pct": sr,
        "wilson_ci_95_pct": ci,
        "mean_steps": round(float(np.mean(step_list)), 1) if step_list else 0.0,
        "mean_success_steps": (
            round(
                float(
                    np.mean(
                        [int(e.get("steps_to_success") or e["steps"]) for e in eps if e["success"]]
                    )
                ),
                1,
            )
            if any(e["success"] for e in eps)
            else None
        ),
        "total_sim_steps": total_sim_steps,
        "exec_chunks_total": exec_chunks_tot,
        "exec_chunks_occluded": exec_chunks_occ,
        "num_slots": round(float(np.mean([e["stats"].get("num_slots", 0) for e in eps])), 2) if eps else 0.0,
        "max_num_slots": int(max([int(e["stats"].get("num_slots", 0)) for e in eps])) if eps else 0,
        "mem_slots_mb": round(float(np.mean([e["stats"].get("mem_slots_mb", 0.0) for e in eps])), 3) if eps else 0.0,
        "max_mem_slots_mb": round(float(max([float(e["stats"].get("mem_slots_mb", 0.0)) for e in eps])), 3) if eps else 0.0,
        "mean_sigma_eff_m": round(float(np.mean(sigma_effs)), 5) if sigma_effs else 0.05,
        "flushes_pre": round(float(np.mean([e["stats"].get("flushes_pre_shift", 0) for e in eps])), 2) if eps else 0.0,
        "flushes_post": round(float(np.mean([e["stats"].get("flushes_post_shift", 0) for e in eps])), 2) if eps else 0.0,
        "flushes_exec": round(float(np.mean([e["stats"].get("flushes_exec", 0) for e in eps])), 2) if eps else 0.0,
        "substitutions": round(float(np.mean([e["stats"].get("substitutions", 0) for e in eps])), 2) if eps else 0.0,
        "approach_substitutions": round(float(np.mean([e["stats"].get("approach_substitutions", 0) for e in eps])), 2) if eps else 0.0,
        "transport_substitutions": round(float(np.mean([e["stats"].get("transport_substitutions", 0) for e in eps])), 2) if eps else 0.0,
        "phase_abstentions": round(float(np.mean([e["stats"].get("phase_abstentions", 0) for e in eps])), 2) if eps else 0.0,
        "corrupt_writes_total": corrupt_writes_total,
        "mean_corrupt_writes": round(corrupt_writes_total / float(total), 2) if total > 0 else 0.0,
        "corrupt_blocks_written_total": corrupt_blocks_total,
        "autogate_fpr": fpr,
        "clean_frame_fpr": clean_fpr,
        "autogate_precision": prec,
        "autogate_recall": rec,
        "autogate_f1": f1,
        "autogate_counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "mean_retrieve_ms": round(float(np.mean(ret_ms)), 3) if ret_ms else 0.0,
        "mean_p95_retrieve_ms": round(float(np.mean(p95_ret_ms)), 3) if p95_ret_ms else 0.0,
        "mean_chunk_ms": round(float(np.mean(act_ms)), 2) if act_ms else 0.0,
        "peak_vram_mb": round(max(vram_peaks), 1) if vram_peaks else 0.0,
    }


def summarize_paired_v51_block(
    cell_eps: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]],
    ref_keys: Sequence[str] = ("spnw_v51_kin",),
    run_cluster_boot: bool = True,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    cluster_input: Dict[str, Dict[str, List[Tuple[Any, bool]]]] = {}

    for mkey, tagged in cell_eps.items():
        eps = [e for _, _, e in tagged]
        summ = summarize_v51_episodes(eps)
        per_task_sr: Dict[str, List[int]] = {}
        for tk, sd, e in tagged:
            per_task_sr.setdefault(tk, []).append(int(bool(e["success"])))
            cluster_input.setdefault(mkey, {}).setdefault(tk, []).append((sd, bool(e["success"])))
        if per_task_sr:
            tsrs = [100.0 * float(np.mean(v)) for v in per_task_sr.values()]
            summ["n_tasks"] = len(tsrs)
            summ["task_mean_sr_pct"] = round(float(np.mean(tsrs)), 2)
            summ["task_se_sr_pct"] = round(
                float(np.std(tsrs, ddof=1) / math.sqrt(len(tsrs))) if len(tsrs) > 1 else 0.0,
                2,
            )
        out[mkey] = summ

    for ref_k in ref_keys:
        if ref_k not in cell_eps:
            continue
        ref_map = {(tk, sd): bool(e["success"]) for tk, sd, e in cell_eps[ref_k]}
        pvals: Dict[str, float] = {}
        bc: Dict[str, List[int]] = {}
        for ok, otagged in cell_eps.items():
            if ok == ref_k:
                continue
            omap = {(tk, sd): bool(e["success"]) for tk, sd, e in otagged}
            common = sorted(set(ref_map.keys()) & set(omap.keys()))
            if common:
                rseq = [ref_map[k] for k in common]
                oseq = [omap[k] for k in common]
                b = sum(1 for a, bb in zip(rseq, oseq) if a and not bb)
                c = sum(1 for a, bb in zip(rseq, oseq) if (not a) and bb)
                pvals[ok] = mcnemar_exact_p_local(rseq, oseq)
                bc[ok] = [b, c]
        out[ref_k]["mcnemar_exact_p_vs_others"] = pvals
        out[ref_k]["mcnemar_holm_p_vs_others"] = holm_bonferroni_dict(pvals)
        out[ref_k]["mcnemar_bc_counts"] = bc
        if run_cluster_boot and len(cluster_input) > 1:
            out[ref_k]["cluster_bootstrap"] = hierarchical_cluster_bootstrap(
                cluster_input, ref_method=ref_k, n_boot=n_boot
            )
    return out


# ---------------------------------------------------------------------------
# Sanitized `PRO-DynRevisit` Pre-Exec & Sustained-Occlusion Rollout Evaluator
# ---------------------------------------------------------------------------
def displace_object_physically_sanitized(
    env: Any,
    jname: str,
    qaddr: int,
    rng: np.random.Generator,
    mag_range: Tuple[float, float] = (0.055, 0.080),
    min_clearance: float = 0.085,
) -> Dict[str, Any]:
    """
    Sanitized single-step MuJoCo object displacement enforcing `0.045 <= disp_xy <= 0.105`,
    vertical contact stability (`|dz| < 0.03`), and `not env.check_success()` post-settle.
    """
    sim = env.env.sim
    saved_state = sim.get_state()
    old_xyz = sim.data.qpos[qaddr : qaddr + 3].copy()

    other_xys = []
    for oname, oaddr in R.list_free_object_joints(env):
        if oname != jname:
            other_xys.append(sim.data.qpos[oaddr : oaddr + 2].copy())

    x_lo, x_hi = float(max(-0.28, old_xyz[0] - 0.105)), float(min(0.26, old_xyz[0] + 0.105))
    y_lo, y_hi = float(max(-0.31, old_xyz[1] - 0.105)), float(min(0.31, old_xyz[1] + 0.105))

    eff_lo = max(DISP_MIN_M, float(mag_range[0]))
    eff_hi = min(DISP_MAX_M - 0.005, max(eff_lo + 0.010, float(mag_range[1])))

    cand_polar: List[Tuple[float, float]] = []
    for _ in range(64):
        cand_polar.append(
            (float(rng.uniform(0.0, 2.0 * math.pi)), float(rng.uniform(eff_lo, eff_hi)))
        )
    ring_off = float(rng.uniform(0.0, 2.0 * math.pi))
    for m_try in (0.5 * (eff_lo + eff_hi), eff_lo + 0.004, 0.052):
        for k_ang in range(48):
            cand_polar.append((ring_off + (2.0 * math.pi * k_ang) / 48.0, float(m_try)))

    for clearance in (min_clearance, 0.055, 0.040):
        for ang, mag in cand_polar:
            cand_xy = np.array(
                [old_xyz[0] + mag * math.cos(ang), old_xyz[1] + mag * math.sin(ang)],
                dtype=np.float64,
            )
            if not (x_lo <= cand_xy[0] <= x_hi and y_lo <= cand_xy[1] <= y_hi):
                continue
            if any(float(np.linalg.norm(cand_xy - oxy)) < clearance for oxy in other_xys):
                continue

            sim.set_state(saved_state)
            sim.data.qpos[qaddr : qaddr + 2] = cand_xy
            sim.data.qvel[:] = 0.0
            sim.forward()
            for _ in range(6):
                env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

            already_won = bool(env.check_success())
            new_xyz = sim.data.qpos[qaddr : qaddr + 3].copy()
            disp_xy = float(np.linalg.norm(new_xyz[:2] - old_xyz[:2]))
            dz = abs(float(new_xyz[2] - old_xyz[2]))
            if (not already_won) and (dz < 0.03) and (DISP_MIN_M <= disp_xy <= DISP_MAX_M):
                return {
                    "joint": jname,
                    "old_xy": [round(float(old_xyz[0]), 4), round(float(old_xyz[1]), 4)],
                    "new_xy": [round(float(new_xyz[0]), 4), round(float(new_xyz[1]), 4)],
                    "displaced_m": round(disp_xy, 4),
                    "dz_m": round(dz, 4),
                    "post_shift_already_succeeded": False,
                    "bounds_valid": True,
                    "stable": True,
                }

    sim.set_state(saved_state)
    sim.forward()
    return {
        "joint": jname,
        "old_xy": [round(float(old_xyz[0]), 4), round(float(old_xyz[1]), 4)],
        "new_xy": [round(float(old_xyz[0]), 4), round(float(old_xyz[1]), 4)],
        "displaced_m": 0.0,
        "dz_m": 0.0,
        "post_shift_already_succeeded": bool(env.check_success()),
        "bounds_valid": False,
        "stable": False,
    }


def load_task_env_and_inits(
    bd: Any, pro_res: Any, suite_name: str, tid: int, axis: str = "lan"
) -> Tuple[Any, Any, str, Any, Dict[str, Any], Any]:
    import torch
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = bd[suite_name]()
    task = suite.get_task(tid)
    base_bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    base_inits = suite.get_task_init_states(tid)
    spec = pro_res.resolve(suite_name, tid, base_bddl, task.language, axis)
    pro_inits = None
    if spec["init_file"] is not None:
        try:
            pro_inits = torch.load(spec["init_file"], weights_only=False)
        except Exception:
            pro_inits = None
    inits_use = pro_inits if pro_inits is not None else base_inits
    env = OffScreenRenderEnv(
        bddl_file_name=spec["bddl_path"],
        camera_heights=256,
        camera_widths=256,
        hard_reset=False,
    )
    return env, task, base_bddl, base_inits, spec, inits_use


def close_env_safely(env: Any) -> None:
    if env is not None:
        try:
            env.close()
        except Exception:
            pass
    gc.collect()


def run_v51_canonical_pro_dyn_revisit_pre_exec(
    env: Any,
    client: Any,
    server_method: str,
    task_language: str,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    Stationary-Camera (`pan_deg = 0.0` strictly) Sanitized `PRO-DynRevisit` Pre-Exec:
      1. 16 clean pre-shift observations across 4 corridor stations (4 x 4 = 16 obs)
      2. 1 sanitized collision-free target shift (`0.045 <= d <= 0.105` & `not env.check_success()`)
      3. 4 clean post-shift re-observations across the 4 corridor stations (4 x 1 = 4 obs)
      4. 16-step collision-free peripheral arm excursion at `pan_deg = 0.0` (8 x 2 = 16 obs)
         -> silent return to `home_eef`.
    """
    obs = env.env._get_observations()
    home_eef = obs["robot0_eef_pos"].copy()

    corridor_stations = [
        home_eef.copy(),
        home_eef + np.array([0.025, -0.030, -0.015], dtype=np.float64),
        home_eef + np.array([0.025,  0.030, -0.015], dtype=np.float64),
        home_eef + np.array([0.042,  0.000, -0.028], dtype=np.float64),
    ]
    peripheral_waypoints = [
        home_eef + np.array([-0.16, -0.20, 0.10], dtype=np.float64),
        home_eef + np.array([-0.19, -0.15, 0.13], dtype=np.float64),
        home_eef + np.array([-0.22, -0.09, 0.15], dtype=np.float64),
        home_eef + np.array([-0.23, -0.03, 0.16], dtype=np.float64),
        home_eef + np.array([-0.23,  0.03, 0.16], dtype=np.float64),
        home_eef + np.array([-0.22,  0.09, 0.15], dtype=np.float64),
        home_eef + np.array([-0.19,  0.15, 0.13], dtype=np.float64),
        home_eef + np.array([-0.16,  0.20, 0.10], dtype=np.float64),
    ]

    skip_obs_rpc = server_method in ("no_mem", "wrist_only_mask")

    def move_and_observe(tgt_pos: np.ndarray, steps: int, phase_tag: str, record: bool = True) -> int:
        nonlocal obs
        recorded = 0
        for _ in range(steps):
            eef = obs["robot0_eef_pos"]
            delta = np.clip((tgt_pos - eef) * 5.5, -0.85, 0.85)
            obs, _, _, _ = env.step(
                [float(delta[0]), float(delta[1]), float(delta[2]), 0.0, 0.0, 0.0, -1.0]
            )
            if record and (not skip_obs_rpc):
                img_a, img_w, st8, pose7 = R.extract_pi05_obs(obs)
                grip_ap = float(np.abs(st8[6:8]).sum()) if len(st8) >= 8 else 0.0774
                client.observe_only(
                    img_agent_u8=img_a,
                    img_wrist_u8=img_w,
                    pose7=pose7,
                    oracle_occ_mask=np.zeros((2, 64), dtype=bool),
                    phase_tag=phase_tag,
                    grip_aperture=grip_ap,
                )
                recorded += 1
        return recorded

    preshift_obs = 0
    for st_idx, st_pos in enumerate(corridor_stations):
        move_and_observe(st_pos, 4, f"transit_pre_{st_idx}", record=False)
        preshift_obs += move_and_observe(st_pos, 4, "phase_a_init", record=True)
    move_and_observe(home_eef, 5, "transit_home_pre", record=False)

    jname, qaddr, is_rel = R.resolve_target_object_joint(env, task_language)
    disp = displace_object_physically_sanitized(
        env, jname, qaddr, rng, mag_range=(0.055, 0.080), min_clearance=0.085
    )
    obs = env.env._get_observations()

    postshift_obs = 0
    for st_idx, st_pos in enumerate(corridor_stations):
        move_and_observe(st_pos, 4, f"transit_post_{st_idx}", record=False)
        postshift_obs += move_and_observe(st_pos, 1, "phase_c_reobs", record=True)

    move_and_observe(peripheral_waypoints[0], 8, "transit_out", record=False)
    periph_obs = 0
    for wp in peripheral_waypoints:
        move_and_observe(wp, 2, "transit_periph", record=False)
        periph_obs += move_and_observe(wp, 2, "phase_b_peripheral", record=True)
    move_and_observe(home_eef, 10, "return_home", record=False)

    return {
        "joint": jname,
        "target_is_task_relevant": bool(is_rel),
        "pan_deg": 0.0,
        "shift": disp,
        "displaced_m": float(disp["displaced_m"]),
        "post_shift_already_succeeded": bool(disp.get("post_shift_already_succeeded", False)),
        "bounds_valid": bool(disp.get("bounds_valid", False)),
        "preshift_obs": int(preshift_obs),
        "postshift_obs": int(postshift_obs),
        "peripheral_obs": int(periph_obs),
    }


def evaluate_v51_sustained_episode(
    env: Any,
    init_state: Optional[Any],
    task_language: str,
    client: Any,
    method_label: str,
    gate_mode: str,
    ep_seed: int,
    sim_axis: Optional[str],
    max_steps: int,
    occ_type: str = "full",
    clean_unoccluded: bool = False,
    n_action_steps: int = 10,
    seed_idx: Optional[int] = None,
) -> Dict[str, Any]:
    """
    True Sustained-Occlusion rollout evaluator:
    `occ_now = not clean_unoccluded` (100% sustained `agentview` blackout across EVERY
    execution chunk `step_idx = 0, 10, 20, ... < max_steps` while `wrist` remains clean).
    """
    started_utc = utc_now_iso()
    rng = np.random.default_rng(ep_seed)
    occ_rng = np.random.default_rng(ep_seed + 99991)

    env.seed(ep_seed)
    env.reset()
    R._snapshot_or_restore_model_visuals(env)
    if init_state is not None:
        try:
            env.set_init_state(init_state)
        except Exception:
            pass
    for _ in range(10):
        env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

    pro_meta: Dict[str, Any] = {}
    if (not clean_unoccluded) and (sim_axis is not None):
        pro_meta = R.apply_sim_libero_pro_perturbation(env, sim_axis, task_language, rng)

    server_method, server_hp = resolve_server_method_and_hyperparams(method_label)
    client.reset_episode(
        method=server_method,
        gate_mode=gate_mode,
        ep_seed=ep_seed,
        hyperparams=server_hp,
    )

    if clean_unoccluded:
        pre_meta: Dict[str, Any] = {
            "pan_deg": 0.0,
            "displaced_m": 0.0,
            "post_shift_already_succeeded": False,
            "bounds_valid": True,
            "preshift_obs": 0,
            "postshift_obs": 0,
            "peripheral_obs": 0,
        }
    else:
        pre_meta = run_v51_canonical_pro_dyn_revisit_pre_exec(
            env, client, server_method, task_language, rng
        )

    obs = env.env._get_observations()
    success = False
    step_idx = 0
    exec_chunks_total = 0
    exec_chunks_occluded = 0
    grip_vals: List[float] = []
    arm_abs_max = 0.0

    while step_idx < max_steps:
        img_a, img_w, state8, pose7 = R.extract_pi05_obs(obs)
        occ_now = not clean_unoccluded
        exec_chunks_total += 1
        if occ_now:
            exec_chunks_occluded += 1
            img_a_in, img_w_in, oracle_mask = R.apply_occlusion(
                img_a, img_w, occ_type, occ_rng, occ_cams="agentview"
            )
        else:
            img_a_in, img_w_in = img_a, img_w
            oracle_mask = np.zeros((2, 64), dtype=bool)

        resp = client.act(
            img_agent_u8=img_a_in,
            img_wrist_u8=img_w_in,
            state8=state8,
            pose7=pose7,
            task_str=task_language,
            step_idx=step_idx,
            oracle_occ_mask=oracle_mask,
            n_action_steps=n_action_steps,
            phase_tag="exec",
        )
        chunk = resp["actions"]
        for ti in range(chunk.shape[0]):
            if step_idx >= max_steps:
                break
            a_exec = R.format_libero_action(chunk[ti], gripper_mode="raw")
            arm_abs_max = max(arm_abs_max, float(np.max(np.abs(a_exec[:6]))))
            grip_vals.append(float(a_exec[6]))
            obs, _, done, _ = env.step(a_exec.tolist())
            step_idx += 1
            if env.check_success():
                success = True
                break
            if done:
                break
        if success:
            break

    stats = client.get_stats()
    out = {
        "started_at_utc": started_utc,
        "completed_at_utc": utc_now_iso(),
        "method_label": method_label,
        "server_method": server_method,
        "server_hyperparams": server_hp,
        "success": bool(success),
        "steps": int(step_idx),
        "ep_seed": int(ep_seed),
        "pan_deg": 0.0,
        "occ_type": "none" if clean_unoccluded else occ_type,
        "occlusion_protocol": "clean" if clean_unoccluded else "sustained_100pct_agentview_exec",
        "exec_chunks_total": int(exec_chunks_total),
        "exec_chunks_occluded": int(exec_chunks_occluded),
        "displaced_m": float(pre_meta.get("displaced_m", 0.0)),
        "post_shift_already_succeeded": bool(pre_meta.get("post_shift_already_succeeded", False)),
        "bounds_valid": bool(pre_meta.get("bounds_valid", True)),
        "preshift_obs": int(pre_meta.get("preshift_obs", 0)),
        "postshift_obs": int(pre_meta.get("postshift_obs", 0)),
        "peripheral_obs": int(pre_meta.get("peripheral_obs", 0)),
        "pro_sim_applied": bool(pro_meta.get("applied", False)),
        "arm_abs_max": round(arm_abs_max, 4),
        "gripper_min": round(float(min(grip_vals)), 3) if grip_vals else 0.0,
        "gripper_max": round(float(max(grip_vals)), 3) if grip_vals else 0.0,
        "stats": stats,
    }
    if seed_idx is not None:
        out["seed_idx"] = int(seed_idx)
    return out


# ---------------------------------------------------------------------------
# Deduplicating Raw Store, Worker Runner & Multi-GPU Orchestrator
# ---------------------------------------------------------------------------
def empty_raw_store() -> Dict[str, Any]:
    return {"pro_dyn_revisit_raw": {}}


def merge_episode_lists_by_seed(
    existing_eps: List[Dict[str, Any]],
    incoming_eps: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    by_seed: Dict[int, Dict[str, Any]] = {}
    for e in existing_eps:
        if isinstance(e, dict) and "ep_seed" in e:
            by_seed[int(e["ep_seed"])] = e
    for e in incoming_eps:
        if isinstance(e, dict) and "ep_seed" in e:
            by_seed[int(e["ep_seed"])] = e
    return [by_seed[k] for k in sorted(by_seed.keys())]


def merge_raw_stores(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    src_pro = src.get("pro_dyn_revisit_raw", {})
    dst_pro = dst.setdefault("pro_dyn_revisit_raw", {})
    for tkey, mdict in src_pro.items():
        if not isinstance(mdict, dict):
            continue
        d_t = dst_pro.setdefault(tkey, {})
        for mkey, eps_list in mdict.items():
            if isinstance(eps_list, list) and eps_list:
                d_t[mkey] = merge_episode_lists_by_seed(d_t.get(mkey, []), eps_list)


def extract_raw_from_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    raw = empty_raw_store()
    if isinstance(doc.get("raw"), dict):
        merge_raw_stores(raw, doc["raw"])
    if isinstance(doc.get("pro_dyn_revisit_raw"), dict):
        merge_raw_stores(raw, {"pro_dyn_revisit_raw": doc["pro_dyn_revisit_raw"]})
    sus = doc.get("sustained_28unseen_140ep")
    if isinstance(sus, dict) and isinstance(sus.get("pro_dyn_revisit_raw"), dict):
        merge_raw_stores(raw, {"pro_dyn_revisit_raw": sus["pro_dyn_revisit_raw"]})
    return raw


def run_worker_process(args: argparse.Namespace) -> None:
    from libero.libero import benchmark

    gpus = _parse_gpu_list_str(args.gpus)
    wpg = max(1, int(args.workers_per_gpu))
    wid = int(args.worker_id)
    total_workers = len(gpus) * wpg
    if not (0 <= wid < total_workers):
        raise ValueError(f"worker_id {wid} out of range [0, {total_workers - 1}]")

    phys_gpu = int(args.physical_gpu) if args.physical_gpu >= 0 else gpus[wid // wpg]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(phys_gpu)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(phys_gpu)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    R.displace_object_physically = displace_object_physically_sanitized

    def _handle_sigterm(signum: int, frame: Any) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    out_path = Path(args.output)
    done_clusters = (
        find_completed_clusters(out_path, int(args.seed_base)) if args.resume else set()
    )
    schedule = build_greedy_bin_packed_schedule(gpus, wpg, completed_clusters=done_clusters)
    task_groups = schedule["worker_task_groups"][wid]
    shard_path = Path(f"{args.shard_prefix}{wid}.json")

    shard_doc: Dict[str, Any] = {
        "worker_id": wid,
        "physical_gpu_id": phys_gpu,
        "gpus": gpus,
        "workers_per_gpu": wpg,
        "total_workers": total_workers,
        "pid": os.getpid(),
        "started_at_utc": utc_now_iso(),
        "assigned_tasks": schedule["worker_summaries"][wid],
        "raw": empty_raw_store(),
    }

    if args.resume:
        if out_path.is_file():
            try:
                prev_out = json.loads(out_path.read_text(encoding="utf-8"))
                merge_raw_stores(shard_doc["raw"], extract_raw_from_doc(prev_out))
            except Exception:
                pass
        if shard_path.is_file():
            try:
                prev_shard = json.loads(shard_path.read_text(encoding="utf-8"))
                merge_raw_stores(shard_doc["raw"], extract_raw_from_doc(prev_shard))
            except Exception:
                pass

    raw_pro = shard_doc["raw"]["pro_dyn_revisit_raw"]
    pro_res = R.LiberoProResolver(R.DEFAULT_LIBERO_PRO_ROOT)
    sock_path = f"/tmp/pi05_v51_sus_g{phys_gpu}_w{wid}_{os.getpid()}.sock"
    client = PinnedGPUPI05Client(
        physical_gpu_id=phys_gpu,
        server_python=R.DEFAULT_SERVER_PYTHON,
        server_script=R.DEFAULT_SERVER_SCRIPT,
        weights_dir=R.DEFAULT_WEIGHTS_DIR,
        tokenizer_dir=R.DEFAULT_TOKENIZER_DIR,
        socket_path=sock_path,
        device="cuda:0",
    )

    t0 = time.perf_counter()
    try:
        client.start()
        shard_doc["server_info"] = client.server_info
        bd = benchmark.get_benchmark_dict()

        for tg in task_groups:
            sname = tg["suite"]
            tid = int(tg["task_id"])
            s_idx = int(tg["suite_idx"])
            tkey = tg["task_key"]
            seed_indices = tg["seed_indices"]
            max_s = int(tg["max_steps"])

            t_raw = raw_pro.setdefault(tkey, {})
            target_ep_seeds = {
                si: int(args.seed_base + 2000 + 10000 * s_idx + 100 * tid + si)
                for si in seed_indices
            }
            all_done = all(
                set(target_ep_seeds.values()).issubset(
                    {int(e["ep_seed"]) for e in t_raw.get(m_label, []) if "ep_seed" in e}
                )
                for m_label in SUSTAINED_6_METHODS
            )
            if all_done:
                print(
                    f"[GPU{phys_gpu}-W{wid:02d} {tkey:18s}] [RESUME SKIP] seeds={seed_indices}",
                    flush=True,
                )
                continue

            env_pro = None
            try:
                env_pro, _, _, _, spec, inits_use = load_task_env_and_inits(
                    bd, pro_res, sname, tid, "lan"
                )
                for si in seed_indices:
                    ep_seed = target_ep_seeds[si]
                    for m_label in SUSTAINED_6_METHODS:
                        by_seed = {
                            int(e["ep_seed"]): e
                            for e in t_raw.get(m_label, [])
                            if isinstance(e, dict) and "ep_seed" in e
                        }
                        if ep_seed in by_seed:
                            continue

                        ep = evaluate_v51_sustained_episode(
                            env=env_pro,
                            init_state=inits_use[si % len(inits_use)],
                            task_language=spec["language"],
                            client=client,
                            method_label=m_label,
                            gate_mode="auto",
                            ep_seed=ep_seed,
                            sim_axis=spec["sim_axis"],
                            max_steps=max_s,
                            occ_type="full",
                            clean_unoccluded=False,
                            seed_idx=si,
                        )
                        by_seed[ep_seed] = ep
                        t_raw[m_label] = [by_seed[k] for k in sorted(by_seed.keys())]
                        shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                        shard_doc["last_checkpoint_utc"] = utc_now_iso()
                        atomic_write_json_local(shard_path, shard_doc)

                        st = ep["stats"]
                        print(
                            f"[GPU{phys_gpu}-W{wid:02d} {tkey:18s} s{si}] {m_label:15s}: "
                            f"succ={str(ep['success']):5s} steps={ep['steps']:3d}/{max_s} "
                            f"occ={ep['exec_chunks_occluded']}/{ep['exec_chunks_total']} | "
                            f"slots={st.get('num_slots', 0):2d} ({st.get('mem_slots_mb', 0.0):4.1f} MiB) | "
                            f"fl_post={st.get('flushes_post_shift', 0)} disp={ep['displaced_m']:.3f}m",
                            flush=True,
                        )
            finally:
                close_env_safely(env_pro)
                del env_pro
                gc.collect()

        shard_doc["completed_at_utc"] = utc_now_iso()
        shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        atomic_write_json_local(shard_path, shard_doc)
        print(
            f"[GPU{phys_gpu}-W{wid:02d} DONE] Finished shard in {shard_doc['elapsed_sec']}s -> {shard_path}",
            flush=True,
        )
    finally:
        client.close()


def spawn_worker_pool_on_4gpus(
    args: argparse.Namespace,
    schedule: Dict[str, Any],
) -> None:
    gpus = schedule["gpus"]
    wpg = schedule["workers_per_gpu"]
    total_workers = schedule["total_workers"]
    script_path = str(Path(__file__).resolve())
    procs: List[Tuple[int, int, subprocess.Popen]] = []

    try:
        for wid in range(total_workers):
            phys_gpu = gpus[wid // wpg]
            child_env = os.environ.copy()
            child_env["CUDA_VISIBLE_DEVICES"] = str(phys_gpu)
            child_env["MUJOCO_GL"] = "egl"
            child_env["MUJOCO_EGL_DEVICE_ID"] = str(phys_gpu)
            child_env["PYOPENGL_PLATFORM"] = "egl"
            child_env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
            child_env["HF_HUB_OFFLINE"] = "1"
            child_env["TRANSFORMERS_OFFLINE"] = "1"
            child_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
            child_env["PYTHONUNBUFFERED"] = "1"

            cmd = [
                sys.executable,
                script_path,
                "--gpus",
                ",".join(str(g) for g in gpus),
                "--workers_per_gpu",
                str(wpg),
                "--worker_id",
                str(wid),
                "--physical_gpu",
                str(phys_gpu),
                "--skip_gpu_lock",
                "--output",
                args.output,
                "--shard_prefix",
                args.shard_prefix,
                "--seed_base",
                str(args.seed_base),
                "--n_boot",
                str(args.n_boot),
            ]
            if args.resume:
                cmd.append("--resume")

            w_sum = schedule["worker_summaries"][wid]
            if w_sum["n_rollouts"] == 0:
                print(f"[Master] Skipping W{wid:02d}/{total_workers} (0 pending rollouts)", flush=True)
                continue
            print(
                f"[Master] Launching W{wid:02d}/{total_workers} -> GPU {phys_gpu} | "
                f"rollouts={w_sum['n_rollouts']} step_budget={w_sum['step_budget']} "
                f"tasks={w_sum['n_distinct_tasks']}",
                flush=True,
            )
            p = subprocess.Popen(cmd, env=child_env)
            procs.append((wid, phys_gpu, p))
            time.sleep(2.5)

        failed: List[Tuple[int, int, int]] = []
        for wid, phys_gpu, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append((wid, phys_gpu, rc))
    except BaseException:
        for _, _, p in procs:
            if p.poll() is None:
                p.terminate()
        for _, _, p in procs:
            if p.poll() is None:
                try:
                    p.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5.0)
        raise

    if failed:
        raise RuntimeError(
            f"One or more worker subprocesses exited with non-zero status: {failed}"
        )


def collect_and_merge_shards(
    args: argparse.Namespace,
    schedule: Dict[str, Any],
    existing_final: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    merged_raw = empty_raw_store()
    if existing_final is not None:
        merge_raw_stores(merged_raw, extract_raw_from_doc(existing_final))

    total_workers = schedule["total_workers"]
    shard_paths: List[Path] = []
    seen_paths: set[str] = set()

    for wid in range(total_workers):
        sp = Path(f"{args.shard_prefix}{wid}.json")
        if sp.is_file():
            shard_paths.append(sp)
            seen_paths.add(str(sp.resolve()))

    # Also pick up any numbered shard files matching `<prefix><digits>.json` on --only_merge
    prefix_p = Path(args.shard_prefix)
    if prefix_p.parent.is_dir():
        pat = re.compile(re.escape(prefix_p.name) + r"(\d+)\.json$")
        for cand in sorted(prefix_p.parent.iterdir()):
            if cand.is_file() and pat.match(cand.name):
                res = str(cand.resolve())
                if res not in seen_paths:
                    shard_paths.append(cand)
                    seen_paths.add(res)

    worker_metas: List[Dict[str, Any]] = []
    for sp in shard_paths:
        sdoc = json.loads(sp.read_text(encoding="utf-8"))
        merge_raw_stores(merged_raw, extract_raw_from_doc(sdoc))
        worker_metas.append(
            {
                "worker_id": sdoc.get("worker_id"),
                "physical_gpu_id": sdoc.get("physical_gpu_id"),
                "shard_path": str(sp),
                "pid": sdoc.get("pid"),
                "elapsed_sec": sdoc.get("elapsed_sec"),
                "server_info": sdoc.get("server_info"),
            }
        )
    return {"raw": merged_raw, "workers": worker_metas}


# ---------------------------------------------------------------------------
# Unified 28-Unseen-Task x 5-Seed (N = 140) Analysis & Sanity Audits
# ---------------------------------------------------------------------------
def build_sustained_28unseen_summary(
    pro_raw: Dict[str, Dict[str, List[Dict[str, Any]]]],
    seed_base: int,
    n_boot: int,
) -> Dict[str, Any]:
    u_all: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]] = {m: [] for m in SUSTAINED_6_METHODS}
    u_suite: Dict[str, Dict[str, List[Tuple[str, Any, Dict[str, Any]]]]] = {
        sn: {m: [] for m in SUSTAINED_6_METHODS} for sn in ALL_SUITES
    }
    per_task_summary: Dict[str, Dict[str, Any]] = {}

    disp_vals: List[float] = []
    any_instant_win = False
    all_bounds_valid = True
    earliest_utc: Optional[str] = None

    total_exec_chunks = 0
    total_occ_chunks = 0
    any_non_full_occ = False
    any_unoccluded_chunk = False
    any_zero_chunk_ep = False

    for sname, tid, s_idx in ALL_28_UNSEEN_TASKS:
        tkey = f"{sname}__t{tid}"
        wanted_seeds = {
            int(seed_base + 2000 + 10000 * s_idx + 100 * tid + si) for si in SEEDS_PER_TASK
        }
        tr = pro_raw.get(tkey, {})
        task_cell: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]] = {
            m: [] for m in SUSTAINED_6_METHODS
        }
        for m in SUSTAINED_6_METHODS:
            for e in tr.get(m, []):
                es = int(e["ep_seed"])
                if es not in wanted_seeds:
                    continue
                u_all[m].append((tkey, es, e))
                u_suite[sname][m].append((tkey, es, e))
                task_cell[m].append((tkey, es, e))

                ts = e.get("started_at_utc")
                if ts and (earliest_utc is None or ts < earliest_utc):
                    earliest_utc = ts

                ec_tot = int(e.get("exec_chunks_total", 0))
                ec_occ = int(e.get("exec_chunks_occluded", 0))
                total_exec_chunks += ec_tot
                total_occ_chunks += ec_occ
                if ec_tot <= 0:
                    any_zero_chunk_ep = True
                if ec_occ != ec_tot:
                    any_unoccluded_chunk = True
                if e.get("occ_type") != "full":
                    any_non_full_occ = True

                if m == "spnw_v51_kin":
                    disp_vals.append(float(e.get("displaced_m", 0.0)))
                    if bool(e.get("post_shift_already_succeeded", False)):
                        any_instant_win = True
                    if not bool(e.get("bounds_valid", False)):
                        all_bounds_valid = False

        per_task_summary[tkey] = summarize_paired_v51_block(
            task_cell, ref_keys=("spnw_v51_kin",), run_cluster_boot=False, n_boot=n_boot
        )

    overall_summary = summarize_paired_v51_block(
        u_all, ref_keys=("spnw_v51_kin",), run_cluster_boot=True, n_boot=n_boot
    )
    per_suite_summary = {
        sn: summarize_paired_v51_block(
            smap, ref_keys=("spnw_v51_kin",), run_cluster_boot=True, n_boot=n_boot
        )
        for sn, smap in u_suite.items()
    }

    # Build clean focused head-to-head table (`spnw_v51_kin` vs all 5 baselines)
    ref_ov = overall_summary.get("spnw_v51_kin", {})
    cb_vs = ref_ov.get("cluster_bootstrap", {}).get("vs_reference", {})
    mc_raw = ref_ov.get("mcnemar_exact_p_vs_others", {})
    mc_holm = ref_ov.get("mcnemar_holm_p_vs_others", {})
    mc_bc = ref_ov.get("mcnemar_bc_counts", {})
    focused_vs5: Dict[str, Any] = {}
    for base_m in BASELINE_5_METHODS:
        if base_m not in overall_summary:
            continue
        cb_b = cb_vs.get(base_m, {})
        focused_vs5[f"spnw_v51_kin_vs_{base_m}"] = {
            "spnw_v51_kin_sr_pct": ref_ov.get("success_rate_pct"),
            "spnw_v51_kin_wilson_ci_95_pct": ref_ov.get("wilson_ci_95_pct"),
            "baseline_sr_pct": overall_summary[base_m].get("success_rate_pct"),
            "baseline_wilson_ci_95_pct": overall_summary[base_m].get("wilson_ci_95_pct"),
            "delta_sr_pct": cb_b.get("delta_sr_pct"),
            "mcnemar_bc_counts": mc_bc.get(base_m),
            "mcnemar_exact_two_sided_p": mc_raw.get(base_m),
            "mcnemar_holm_5way_p": mc_holm.get(base_m),
            "cluster_bootstrap_diff_ci_95_pct": cb_b.get("cluster_bootstrap_diff_ci_95_pct"),
            "cluster_bootstrap_two_sided_p": cb_b.get("cluster_bootstrap_two_sided_p"),
            "cluster_bootstrap_two_sided_holm_5way_p": cb_b.get("cluster_bootstrap_two_sided_holm_p"),
            "exact_2pow28_signflip_two_sided_p": cb_b.get("exact_cluster_signflip_two_sided_p"),
            "exact_2pow28_signflip_holm_5way_p": cb_b.get("exact_cluster_signflip_holm_p"),
            "task_cluster_win_loss_tie": cb_b.get("task_cluster_win_loss_tie"),
        }

    n_spnw = len(u_all["spnw_v51_kin"])
    n_total = sum(len(v) for v in u_all.values())
    all_methods_140 = all(len(u_all[m]) == 140 for m in SUSTAINED_6_METHODS)

    return {
        "earliest_rollout_started_at_utc": earliest_utc,
        "suite_max_steps_native": V51_SUITE_MAX_STEPS,
        "methods_evaluated": list(SUSTAINED_6_METHODS),
        "n_unseen_task_clusters": len(ALL_28_UNSEEN_TASKS),
        "n_paired_seeds_per_task": len(SEEDS_PER_TASK),
        "n_paired_episodes_per_method": n_spnw,
        "total_rollouts_collected": n_total,
        "complete_140_paired_episodes_verified": bool(
            all_methods_140 and n_spnw == 140 and n_total == 840
        ),
        "sustained_occlusion_audit": {
            "protocol": "occ_now = True unconditionally for all exec chunks step_idx >= 0",
            "occ_type": "full",
            "occ_cams": "agentview",
            "wrist_camera_clean": True,
            "pan_deg_strict": 0.0,
            "total_exec_chunks_checked": total_exec_chunks,
            "total_exec_chunks_occluded": total_occ_chunks,
            "sustained_100pct_occlusion_verified": bool(
                n_total > 0
                and total_exec_chunks > 0
                and total_exec_chunks == total_occ_chunks
                and (not any_unoccluded_chunk)
                and (not any_non_full_occ)
                and (not any_zero_chunk_ep)
            ),
        },
        "shift_sanity_audit_140ep": {
            "pan_deg_strict": 0.0,
            "n_paired_episodes_per_method": len(disp_vals),
            "min_displaced_m": round(min(disp_vals), 4) if disp_vals else 0.0,
            "max_displaced_m": round(max(disp_vals), 4) if disp_vals else 0.0,
            "mean_displaced_m": round(float(np.mean(disp_vals)), 4) if disp_vals else 0.0,
            "all_within_0045_0105": bool(all(DISP_MIN_M <= d <= DISP_MAX_M for d in disp_vals))
            if disp_vals
            else False,
            "all_bounds_valid": bool(all_bounds_valid and len(disp_vals) > 0),
            "any_post_shift_instant_success": any_instant_win,
        },
        "overall_unseen_28tasks_5seeds_140ep": overall_summary,
        "focused_spnw_v51_kin_vs_all5_baselines": focused_vs5,
        "per_suite_7unseen_tasks_5seeds_35ep": per_suite_summary,
        "per_task_28unseen_5ep": per_task_summary,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "ICML 2027 v5.1 4-GPU Sustained-Occlusion 28-Unseen-Task (N=140, 840 Rollouts) Suite "
            "(100% sustained agentview blackout across all exec chunks; 6 methods incl. same_key_1nn)"
        )
    )
    p.add_argument(
        "--gpus",
        type=str,
        default="0,1,2,3",
        help="Comma-separated physical GPU indices (default: 0,1,2,3)",
    )
    p.add_argument(
        "--workers_per_gpu",
        type=int,
        default=4,
        help="Parallel shard workers per physical GPU (default: 4 -> 16 total workers)",
    )
    p.add_argument(
        "--worker_id",
        type=int,
        default=-1,
        help="-1 = Coordinator orchestrator; 0..total_workers-1 = Shard worker subprocess",
    )
    p.add_argument(
        "--physical_gpu",
        type=int,
        default=-1,
        help="Explicit physical GPU ID passed to child worker subprocesses",
    )
    p.add_argument("--output", type=str, default=DEFAULT_OUTPUT_JSON)
    p.add_argument("--shard_prefix", type=str, default=DEFAULT_SHARD_PREFIX)
    p.add_argument("--seed_base", type=int, default=51000)
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument(
        "--max_gpu_mem_mib",
        type=int,
        default=2500,
        help="Maximum allowed used VRAM per GPU before starting (default: 2500 MiB)",
    )
    p.add_argument("--lock_wait_timeout_sec", type=int, default=3600)
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume atomically from existing shard JSONs / merged output JSON",
    )
    p.add_argument(
        "--only_merge",
        action="store_true",
        help="Merge existing shards & run B=10,000 + exact 2^28 statistics on CPU without touching GPUs",
    )
    p.add_argument(
        "--check_schedule",
        action="store_true",
        help="Print greedy bin-packing schedule & balance metrics on CPU and exit",
    )
    p.add_argument("--skip_gpu_lock", action="store_true")
    return p.parse_args()


def _print_schedule_summary(schedule: Dict[str, Any]) -> None:
    print(
        f"[Schedule] GPUs={schedule['gpus']} x {schedule['workers_per_gpu']} workers/GPU = "
        f"{schedule['total_workers']} workers | clusters={schedule['total_clusters']} | "
        f"rollouts={schedule['total_rollouts']} | total_step_budget={schedule['total_step_budget']}",
        flush=True,
    )
    print(
        f"[Schedule Balance] worker step budget min={schedule['worker_step_budget_min']} "
        f"max={schedule['worker_step_budget_max']} span={schedule['worker_step_budget_span']} "
        f"ratio={schedule['worker_step_budget_ratio']} | per_gpu_budget={schedule['per_gpu_step_budget']} "
        f"| per_gpu_rollouts={schedule['per_gpu_rollouts']}",
        flush=True,
    )
    for ws in schedule["worker_summaries"]:
        print(
            f"  W{ws['worker_id']:02d} (GPU {ws['physical_gpu_id']}): "
            f"steps={ws['step_budget']:5d} rollouts={ws['n_rollouts']:2d} "
            f"clusters={ws['n_clusters']:2d} distinct_tasks={ws['n_distinct_tasks']:2d}",
            flush=True,
        )


def main() -> None:
    args = parse_args()
    gpus = _parse_gpu_list_str(args.gpus)
    wpg = max(1, int(args.workers_per_gpu))

    if args.worker_id >= 0:
        run_worker_process(args)
        return

    out_path = Path(args.output)
    existing_final: Optional[Dict[str, Any]] = None
    if (args.resume or args.only_merge) and out_path.is_file():
        try:
            existing_final = json.loads(out_path.read_text(encoding="utf-8"))
            print(f"[Master] Loaded existing output JSON {out_path}", flush=True)
        except Exception:
            existing_final = None

    done_clusters = (
        find_completed_clusters(out_path, int(args.seed_base)) if args.resume else set()
    )
    schedule = build_greedy_bin_packed_schedule(gpus, wpg, completed_clusters=done_clusters)
    if args.check_schedule:
        _print_schedule_summary(schedule)
        return

    hw_info: Dict[str, Any] = {"skipped": True, "gpus": gpus}
    t0 = time.perf_counter()

    try:
        if (not args.only_merge) and (not args.skip_gpu_lock):
            hw_info = acquire_multi_gpu_locks(
                gpus=gpus,
                owner_tag_prefix="research-icml2027-v51-sustained-28unseen",
                max_free_mem_mib=int(args.max_gpu_mem_mib),
                wait_timeout_sec=int(args.lock_wait_timeout_sec),
            )

        if not args.only_merge:
            _print_schedule_summary(schedule)
            print(
                f"\n================ [Master 4-GPU] Launching {schedule['total_workers']} Workers "
                f"across GPUs {gpus} ({schedule['total_rollouts']} Sustained-Occlusion Rollouts) ================",
                flush=True,
            )
            spawn_worker_pool_on_4gpus(args, schedule)
    finally:
        release_all_gpu_locks()

    collected = collect_and_merge_shards(args, schedule, existing_final)
    pro_raw = collected["raw"]["pro_dyn_revisit_raw"]
    summary = build_sustained_28unseen_summary(
        pro_raw=pro_raw,
        seed_base=int(args.seed_base),
        n_boot=int(args.n_boot),
    )

    final_doc: Dict[str, Any] = {
        "benchmark": (
            "ICML 2027 v5.1 4-GPU Sustained-Occlusion 28-Unseen-Task Generalization Suite "
            "(Tasks 3..9 across all 4 LIBERO suites x 5 paired seeds = N=140 paired episodes/method, "
            "840 total rollouts; 100% sustained agentview full occlusion on every exec chunk; "
            "6 methods including learned-free same_key_1nn)"
        ),
        "frozen_hyperparameters": FROZEN_V51_HYPERPARAMETERS,
        "hardware": hw_info,
        "config": vars(args),
        "schedule_plan": {
            k: v for k, v in schedule.items() if k != "worker_task_groups"
        },
        "workers": collected["workers"],
        "sustained_28unseen_140ep": summary,
        "pro_dyn_revisit_raw": pro_raw,
        "completed_at_utc": utc_now_iso(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    atomic_write_json_local(out_path, final_doc)
    print(
        f"\n[DONE] ICML 2027 v5.1 4-GPU Sustained-Occlusion 28-Unseen Suite merged & analyzed in "
        f"{final_doc['elapsed_sec']}s -> {out_path}",
        flush=True,
    )

    ov = summary["overall_unseen_28tasks_5seeds_140ep"]
    if ov:
        print(
            f"=== Sustained-Occlusion All 28/28 Unseen Tasks x 5 Seeds "
            f"(N={summary['n_paired_episodes_per_method']} paired eps/method, "
            f"complete={summary['complete_140_paired_episodes_verified']}, "
            f"sustained_100pct={summary['sustained_occlusion_audit']['sustained_100pct_occlusion_verified']}) ===",
            flush=True,
        )
        for m in SUSTAINED_6_METHODS:
            md = ov.get(m, {})
            print(
                f"  {m:16s}: SR={md.get('success_rate_pct')}% ({md.get('wins')}/{md.get('total')}) "
                f"CI={md.get('wilson_ci_95_pct')} slots={md.get('num_slots')} ({md.get('mem_slots_mb')} MiB)",
                flush=True,
            )

        focused = summary.get("focused_spnw_v51_kin_vs_all5_baselines", {})
        if focused:
            print("=== spnw_v51_kin vs All 5 Baselines (McNemar Holm + B=10,000 Cluster Boot + Exact 2^28 Sign-Flip) ===", flush=True)
            for k, vd in focused.items():
                d_val = vd.get("delta_sr_pct")
                d_str = f"{d_val:+6.2f}" if isinstance(d_val, (int, float)) else "   N/A"
                print(
                    f"  {k:32s}: delta={d_str} pp | "
                    f"McNemar_p_holm={vd.get('mcnemar_holm_5way_p')} bc={vd.get('mcnemar_bc_counts')} | "
                    f"Boot_CI={vd.get('cluster_bootstrap_diff_ci_95_pct')} | "
                    f"SignFlip_2^28_holm={vd.get('exact_2pow28_signflip_holm_5way_p')} "
                    f"W/L/T={vd.get('task_cluster_win_loss_tie')}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
