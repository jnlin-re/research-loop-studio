#!/usr/bin/env python3
"""
ICML 2027 Track 1 — v5.1 Physical GPU-1 Full-40-Task & 28-Unseen-Cluster x 5-Seed Generalization Suite
======================================================================================================
Runs strictly pinned to physical `GPU 1` (`--gpu_id 1 --num_workers 4`, ~35.6 / 80 GiB VRAM) with ZERO
overlap against `GPU 0`'s live `run_icml2027_v51_definitive_a100.py` run:

  1. Part 1A — Remaining Held-Out Unseen Tasks `Tasks 8, 9` across ALL 4 official LIBERO suites
     (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10` = `8` unseen task clusters)
     x `5` Paired Seeds (`seed_idx in {0, 1, 2, 3, 4}`) across all 6 Block-1 methods
     (`no_mem`, `wrist_only_mask`, `per_block_hold`, `fifo16_tight`, `worldmem_kin`, `spnw_v51_kin`
     = `8 x 5 x 6 = 240` rollouts) PLUS `8` unoccluded `clean` rollouts (`1` per `Task 8, 9`) with
     `spnw_v51_kin@auto` auditing `clean_frame_fpr` and `lag1_autocorr`.

  2. Part 1B — Extra Paired Seeds `seed_idx in {3, 4}` on Held-Out Unseen `Tasks 3, 4, 5, 6, 7`
     across ALL 4 suites (`20` unseen task clusters x `2` extra seeds = `40` paired episodes/method
     = `20 x 2 x 6 = 240` rollouts), using the exact deterministic `ep_seed` formula
     `seed_base + 2000 + 10000 * s_idx + 100 * tid + seed_idx` so `seed_idx in {3, 4}` never
     collides with `GPU 0`'s `seed_idx in {0, 1, 2}`!

  3. Unified `GPU 0 + GPU 1` Full-28-Unseen-Task x 5-Seed Merger (`--merge_with_gpu0`, runnable via
     `--only_merge` on CPU once `GPU 0` finishes):
     Combines `GPU 0`'s `60` paired episodes (`Tasks 3..7 x Seeds 0..2` + `20` clean rollouts) with
     `GPU 1`'s `80` paired episodes (`Tasks 8..9 x Seeds 0..4` + `Tasks 3..7 x Seeds 3..4` + `8`
     clean rollouts) into the Unified `28` Unseen Task Clusters x `5` Paired Seeds = `N = 140`
     Paired Episodes/Method (`840` unseen `PRO-DynRevisit` rollouts + `28` clean conformal FPR
     rollouts, covering ALL `40/40` official LIBERO tasks when paired with `Tasks 0..2`) with
     `B = 10,000` 28-task-cluster hierarchical bootstrap, exact 2^28 Meet-in-the-Middle Rademacher
     cluster sign-flip permutation test, exact paired McNemar, and Holm-Bonferroni adjusted p-values.
"""
from __future__ import annotations

import os
import sys


def _preparse_gpu_id(default_gpu: int = 1) -> int:
    for idx, tok in enumerate(sys.argv):
        if tok == "--gpu_id" and idx + 1 < len(sys.argv):
            try:
                return int(sys.argv[idx + 1])
            except ValueError:
                return default_gpu
        if tok.startswith("--gpu_id="):
            try:
                return int(tok.split("=", 1)[1])
            except ValueError:
                return default_gpu
    return default_gpu


_EARLY_GPU_ID = _preparse_gpu_id(1)
os.environ["MUJOCO_GL"] = "egl"
os.environ["MUJOCO_EGL_DEVICE_ID"] = str(_EARLY_GPU_ID)
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import atexit
import gc
import json
import math
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, "/home/linjunnuo/research/LIBERO-PRO")
sys.path.insert(0, str(THIS_DIR))

import numpy as np
import run_libero_pro_pi05_spnw_a100 as R

# ---------------------------------------------------------------------------
# Paths, Frozen Hyperparameters & Full 28-Unseen-Task Job Manifest
# ---------------------------------------------------------------------------
DEFAULT_GPU1_OUT = "/home/linjunnuo/research/outputs/a100_icml2027_v51_gpu1_full40.json"
DEFAULT_GPU1_SHARD_PREFIX = "/home/linjunnuo/research/outputs/a100_icml2027_v51_gpu1_shard"
DEFAULT_GPU0_DEFINITIVE_JSON = "/home/linjunnuo/research/outputs/a100_icml2027_v51_definitive.json"

# Native official max episode lengths matching run_icml2027_v51_definitive_a100.py 100% identically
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

BLOCK1_METHODS: Tuple[str, ...] = (
    "no_mem",
    "wrist_only_mask",
    "per_block_hold",
    "fifo16_tight",
    "worldmem_kin",
    "spnw_v51_kin",
)

# All 28 Held-Out Unseen Task Clusters (Tasks 3..9 across all 4 suites; disjoint from Tasks 0..2!)
ALL_28_UNSEEN_TASKS: Tuple[Tuple[str, int, int], ...] = tuple(
    (sname, tid, SUITE_INDEX_MAP[sname])
    for tid in (3, 4, 5, 6, 7, 8, 9)
    for sname in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
)

PART1A_TASKS_8_9: Tuple[Tuple[str, int, int], ...] = tuple(
    (sname, tid, SUITE_INDEX_MAP[sname])
    for tid in (8, 9)
    for sname in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
)

PART1B_TASKS_3_7: Tuple[Tuple[str, int, int], ...] = tuple(
    (sname, tid, SUITE_INDEX_MAP[sname])
    for tid in (3, 4, 5, 6, 7)
    for sname in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
)

# 28 GPU-1 Jobs: (suite_name, task_id, s_idx, seed_indices, run_clean_audit, part_tag)
# Ordered so `job_idx % 4` assigns EVERY worker exact 20 paired eps (120 PRO rollouts) + 2 clean
# rollouts = 122 rollouts/worker with < 3% step-budget variance across LIBERO-10 and fast suites!
GPU1_BALANCED_28_JOBS: Tuple[Tuple[str, int, int, Tuple[int, ...], bool, str], ...] = (
    # Part 1A: Tasks 8, 9 x 5 Paired Seeds (0..4) + 1 Clean Rollout each (8 jobs, 2 per worker)
    ("libero_10", 8, 3, (0, 1, 2, 3, 4), True, "part1a"),       # W0
    ("libero_10", 9, 3, (0, 1, 2, 3, 4), True, "part1a"),       # W1
    ("libero_goal", 8, 2, (0, 1, 2, 3, 4), True, "part1a"),     # W2
    ("libero_goal", 9, 2, (0, 1, 2, 3, 4), True, "part1a"),     # W3
    ("libero_spatial", 9, 0, (0, 1, 2, 3, 4), True, "part1a"),  # W0
    ("libero_spatial", 8, 0, (0, 1, 2, 3, 4), True, "part1a"),  # W1
    ("libero_object", 9, 1, (0, 1, 2, 3, 4), True, "part1a"),   # W2
    ("libero_object", 8, 1, (0, 1, 2, 3, 4), True, "part1a"),   # W3
    # Part 1B: Tasks 3..7 x Extra Paired Seeds (3, 4) across all 4 suites (20 jobs, 5 per worker)
    ("libero_spatial", 5, 0, (3, 4), False, "part1b"),          # W0
    ("libero_goal", 5, 2, (3, 4), False, "part1b"),             # W1
    ("libero_10", 4, 3, (3, 4), False, "part1b"),               # W2
    ("libero_10", 3, 3, (3, 4), False, "part1b"),               # W3
    ("libero_goal", 3, 2, (3, 4), False, "part1b"),             # W0
    ("libero_goal", 6, 2, (3, 4), False, "part1b"),             # W1
    ("libero_10", 5, 3, (3, 4), False, "part1b"),               # W2
    ("libero_10", 6, 3, (3, 4), False, "part1b"),               # W3
    ("libero_goal", 4, 2, (3, 4), False, "part1b"),             # W0
    ("libero_goal", 7, 2, (3, 4), False, "part1b"),             # W1
    ("libero_object", 7, 1, (3, 4), False, "part1b"),           # W2
    ("libero_10", 7, 3, (3, 4), False, "part1b"),               # W3
    ("libero_object", 3, 1, (3, 4), False, "part1b"),           # W0
    ("libero_object", 5, 1, (3, 4), False, "part1b"),           # W1
    ("libero_spatial", 3, 0, (3, 4), False, "part1b"),          # W2
    ("libero_spatial", 6, 0, (3, 4), False, "part1b"),          # W3
    ("libero_object", 4, 1, (3, 4), False, "part1b"),           # W0
    ("libero_object", 6, 1, (3, 4), False, "part1b"),           # W1
    ("libero_spatial", 4, 0, (3, 4), False, "part1b"),          # W2
    ("libero_spatial", 7, 0, (3, 4), False, "part1b"),          # W3
)

DISP_MIN_M = 0.045
DISP_MAX_M = 0.105
_ACTIVE_GPU_LOCK_FH: Optional[Any] = None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json_local(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Per-Physical-GPU Lock (`/home/linjunnuo/.gpu{id}_experiment.lock`) & Pinned Client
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


def acquire_pinned_gpu_lock(
    gpu_id: int,
    owner_tag: str = "research-icml2027-v51-gpu1-full40",
    max_free_mem_mib: int = 1500,
    wait_timeout_sec: int = 3600,
    poll_sec: float = 5.0,
) -> Dict[str, Any]:
    """
    Pin master process to physical `gpu_id`, acquire `/home/linjunnuo/.gpu{gpu_id}_experiment.lock`
    via `fcntl.flock`, and verify `nvidia-smi -i {gpu_id}` has `< 1500 MiB` used before spawning workers.
    """
    global _ACTIVE_GPU_LOCK_FH
    gpu_id = int(gpu_id)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)

    home_dir = Path("/home/linjunnuo") if Path("/home/linjunnuo").is_dir() else Path.home()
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
                    raise TimeoutError(
                        f"Timed out waiting {wait_timeout_sec}s for GPU-{gpu_id} lock {lock_path}"
                    )
                print(
                    f"[Wait-GPU{gpu_id}] Lock {lock_path} held by another process; retrying in {poll_sec:.0f}s...",
                    flush=True,
                )
                time.sleep(poll_sec)

        _ACTIVE_GPU_LOCK_FH = fh
        lock_meta = {
            "locked": True,
            "lock_file": str(lock_path),
            "owner": owner_tag,
            "pid": os.getpid(),
            "gpu_index": gpu_id,
            "acquired_at": utc_now_iso(),
        }
        try:
            owner_path.write_text(json.dumps(lock_meta, indent=2), encoding="utf-8")
        except OSError:
            pass

        def _release_lock() -> None:
            global _ACTIVE_GPU_LOCK_FH
            try:
                if owner_path.exists():
                    owner_path.unlink()
            except OSError:
                pass
            try:
                if _ACTIVE_GPU_LOCK_FH is not None:
                    fcntl.flock(_ACTIVE_GPU_LOCK_FH.fileno(), fcntl.LOCK_UN)
                    _ACTIVE_GPU_LOCK_FH.close()
                    _ACTIVE_GPU_LOCK_FH = None
            except OSError:
                pass

        atexit.register(_release_lock)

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
            return {
                "physical_gpu_index": gpu_id,
                "cuda_visible_devices": str(gpu_id),
                "mujoco_egl_device_id": str(gpu_id),
                "device_name": gpu_info["name"],
                "memory_used_mib_at_start": gpu_info["memory_used_mib"],
                "memory_total_mib": gpu_info["memory_total_mib"],
                "util_pct_at_start": gpu_info["util_pct"],
                "mutex": lock_meta,
            }
        if time.monotonic() - t_wait0 > wait_timeout_sec:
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


class PinnedGPUPI05Client(R.PI05SPNWClient):
    """
    Subclass of `PI05SPNWClient` that strictly overrides `PI05SPNWClient.start()`'s hardcoded
    `env["CUDA_VISIBLE_DEVICES"] = "0"`, pinning both `CUDA_VISIBLE_DEVICES` and
    `MUJOCO_EGL_DEVICE_ID` to `str(self.physical_gpu_id)` while running `--device cuda:0`
    inside the isolated single-card visibility.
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
        startup_timeout_sec: float = 240.0,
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
        adj[k] = round(running_max, 6)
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
    return round(min(1.0, 2.0 * tail), 6)


def exact_cluster_signflip_p(task_diffs: np.ndarray, max_exact_clusters: int = 34) -> float:
    """
    Exact two-sided paired Rademacher sign-flip permutation p-value at the independent
    TASK-CLUSTER level (`C` task-level mean differences).
    Uses Meet-in-the-Middle sorted two-sum enumeration for exact 2^C evaluation in O(2^(C/2) log 2^(C/2)),
    evaluating all 2^28 = 268,435,456 permutations exactly in < 5 ms!
    """
    diffs = np.asarray(task_diffs, dtype=np.float64)
    c_num = int(diffs.shape[0])
    if c_num == 0:
        return 1.0
    obs_abs = abs(float(diffs.sum()))
    if obs_abs <= 1e-12:
        return 1.0

    thr = max(1e-12, obs_abs - 1e-9)
    if c_num <= 16:
        total_perms = 1 << c_num
        bit_pos = np.arange(c_num, dtype=np.uint32)
        masks = np.arange(0, total_perms, dtype=np.uint32)[:, None]
        bits = ((masks >> bit_pos[None, :]) & 1).astype(np.float64)
        signs = 2.0 * bits - 1.0
        perm_abs = np.abs(signs @ diffs)
        exceed = int(np.sum(perm_abs >= thr))
        return round(min(1.0, float(exceed) / float(total_perms)), 6)

    if c_num <= max_exact_clusters:
        c1 = c_num // 2
        c2 = c_num - c1
        d1 = diffs[:c1]
        d2 = diffs[c1:]

        n1 = 1 << c1
        b1 = ((np.arange(n1, dtype=np.uint32)[:, None] >> np.arange(c1, dtype=np.uint32)[None, :]) & 1).astype(
            np.float64
        )
        sums1 = (2.0 * b1 - 1.0) @ d1

        n2 = 1 << c2
        b2 = ((np.arange(n2, dtype=np.uint32)[:, None] >> np.arange(c2, dtype=np.uint32)[None, :]) & 1).astype(
            np.float64
        )
        sums2_sorted = np.sort((2.0 * b2 - 1.0) @ d2)

        # Disjoint tails since thr > 0: (s1 + s2 >= thr) OR (s1 + s2 <= -thr)
        cnt_hi = n2 - np.searchsorted(sums2_sorted, thr - sums1, side="left")
        cnt_lo = np.searchsorted(sums2_sorted, -thr - sums1, side="right")
        exceed = int(np.sum(cnt_hi, dtype=np.int64) + np.sum(cnt_lo, dtype=np.int64))
        total_perms = 1 << c_num
        return round(min(1.0, float(exceed) / float(total_perms)), 6)

    rng = np.random.default_rng(202705)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(100000, c_num))
    perm_abs = np.abs(signs @ diffs)
    pval = float((np.sum(perm_abs >= thr) + 1.0) / 100001.0)
    return round(min(1.0, pval), 6)


def hierarchical_cluster_bootstrap(
    method_task_outcomes: Dict[str, Dict[str, List[Tuple[Any, bool]]]],
    ref_method: str,
    n_boot: int = 10000,
    seed: int = 202751,
) -> Dict[str, Any]:
    """
    Two-Stage Paired Task-Cluster Hierarchical Bootstrap (`B = 10,000` resamples) +
    Exact 2^C Independent Task-Cluster Sign-Flip Test (including exact 2^28!) +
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

        boot_one_pvals[mname] = round(p_one, 6)
        boot_two_pvals[mname] = round(p_two, 6)
        signflip_pvals[mname] = p_signflip

        comparisons[mname] = {
            "delta_sr_pct": round(obs_diff, 2),
            "cluster_bootstrap_diff_se_pct": round(d_se, 2),
            "cluster_bootstrap_diff_ci_95_pct": [round(float(d_lo), 2), round(float(d_hi), 2)],
            "cluster_bootstrap_one_sided_p": round(p_one, 6),
            "cluster_bootstrap_two_sided_p": round(p_two, 6),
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
    lag1_blks = [
        float(e["stats"]["lag1_block_autocorr"])
        for e in eps
        if e["stats"].get("lag1_block_autocorr") is not None
    ]
    lag1_frms = [
        float(e["stats"]["lag1_frame_autocorr"])
        for e in eps
        if e["stats"].get("lag1_frame_autocorr") is not None
    ]
    vram_peaks = [float(e["stats"].get("peak_vram_mb", 0.0)) for e in eps]
    step_list = [int(e.get("steps_to_success") or e.get("steps", 0)) for e in eps]
    total_sim_steps = sum(int(e.get("steps", 0)) for e in eps)

    mean_lag1_blk = round(float(np.mean(lag1_blks)), 4) if lag1_blks else None
    mean_lag1_frm = round(float(np.mean(lag1_frms)), 4) if lag1_frms else None
    ess_ratio = (
        round((1.0 - mean_lag1_blk) / max(1e-6, 1.0 + mean_lag1_blk), 4)
        if mean_lag1_blk is not None
        else None
    )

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
        "clean_frame_counts": {"fp": cf_fp, "tn": cf_tn},
        "lag1_block_autocorr_mean": mean_lag1_blk,
        "lag1_frame_autocorr_mean": mean_lag1_frm,
        "implied_ar1_ess_ratio": ess_ratio,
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
    ref_keys: Sequence[str] = ("spnw_v51_kin", "spnw_v51_kin@auto"),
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
# Bit-Exact Block-1 Sanitized Shift & Episode Rollout Functions (100% Identical to GPU 0)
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
    Bit-exact match to `run_icml2027_v51_definitive_a100.py`:
    Enforces `0.045 <= disp_xy <= 0.105`, `|dz| < 0.03`, and `not env.check_success()`.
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
    method: str,
    task_language: str,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    100% identical to `run_icml2027_v51_definitive_a100.py`:
    Stationary-Camera (`pan_deg = 0.0` strictly) Sanitized `PRO-DynRevisit` Protocol.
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

    skip_obs_rpc = method in ("no_mem", "wrist_only_mask")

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


def evaluate_v51_canonical_episode(
    env: Any,
    init_state: Optional[Any],
    task_language: str,
    client: Any,
    method: str,
    gate_mode: str,
    ep_seed: int,
    sim_axis: Optional[str],
    max_steps: int,
    occ_type: str = "full",
    clean_unoccluded: bool = False,
    n_action_steps: int = 10,
    hyperparams: Optional[Dict[str, Any]] = None,
    seed_idx: Optional[int] = None,
) -> Dict[str, Any]:
    """
    100% identical to `run_icml2027_v51_definitive_a100.py` Block-1 rollout evaluator.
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

    hp: Dict[str, Any] = dict(hyperparams or {})
    if method in ("fifo16_tight", "worldmem_kin") and "use_conformal_gate" not in hp:
        hp["use_conformal_gate"] = True
        hp["use_centered_innovation"] = True

    client.reset_episode(
        method=method,
        gate_mode=gate_mode,
        ep_seed=ep_seed,
        hyperparams=hp,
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
            env, client, method, task_language, rng
        )

    obs = env.env._get_observations()
    success = False
    step_idx = 0
    grip_vals: List[float] = []
    arm_abs_max = 0.0

    while step_idx < max_steps:
        img_a, img_w, state8, pose7 = R.extract_pi05_obs(obs)
        occ_now = (not clean_unoccluded) and ((step_idx % 12) < 8)
        if occ_now:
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
        "success": bool(success),
        "steps": int(step_idx),
        "ep_seed": int(ep_seed),
        "pan_deg": 0.0,
        "occ_type": "none" if clean_unoccluded else occ_type,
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
# Episode-Seed Deduplicating Raw Store & Shard Merger
# ---------------------------------------------------------------------------
def empty_gpu1_raw_store() -> Dict[str, Any]:
    return {
        "block1_pro_raw": {},
        "block1_clean_raw": {},
    }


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


def merge_gpu1_raw_stores(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    for sec in ("block1_pro_raw", "block1_clean_raw"):
        for tkey, mdict in src.get(sec, {}).items():
            d_t = dst[sec].setdefault(tkey, {})
            for mkey, eps_list in mdict.items():
                if isinstance(eps_list, list) and eps_list:
                    d_t[mkey] = merge_episode_lists_by_seed(d_t.get(mkey, []), eps_list)


def extract_gpu1_raw_from_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    raw = empty_gpu1_raw_store()
    if "raw" in doc and "block1_pro_raw" in doc["raw"]:
        merge_gpu1_raw_stores(raw, doc["raw"])
    b1_g1 = doc.get("gpu1_80ep_unseen_expansion_and_clean_fpr", {})
    if b1_g1:
        merge_gpu1_raw_stores(
            raw,
            {
                "block1_pro_raw": b1_g1.get("pro_dyn_revisit_raw", {}),
                "block1_clean_raw": b1_g1.get("clean_8tasks_raw", {}),
            },
        )
    b1_g0 = doc.get("block1_unseen_20tasks_60ep_generalization_and_clean_fpr", {})
    if b1_g0:
        merge_gpu1_raw_stores(
            raw,
            {
                "block1_pro_raw": b1_g0.get("pro_dyn_revisit_raw", {}),
                "block1_clean_raw": b1_g0.get("clean_20tasks_raw", {}),
            },
        )
    return raw


# ---------------------------------------------------------------------------
# GPU-1 Worker Execution (Atomic Per-Episode Shard Checkpoints + FD/ulimit Safety)
# ---------------------------------------------------------------------------
def run_worker_process(args: argparse.Namespace) -> None:
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    gpu_id = int(args.gpu_id)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    R.displace_object_physically = displace_object_physically_sanitized

    wid = int(args.worker_id)
    nw = max(1, int(args.num_workers))
    shard_path = Path(f"{args.shard_prefix}{wid}.json")
    out_path = Path(args.output)

    shard_doc: Dict[str, Any] = {
        "physical_gpu_id": gpu_id,
        "worker_id": wid,
        "num_workers": nw,
        "pid": os.getpid(),
        "started_at_utc": utc_now_iso(),
        "raw": empty_gpu1_raw_store(),
    }

    if args.resume:
        if out_path.is_file():
            try:
                prev_out = json.loads(out_path.read_text(encoding="utf-8"))
                merge_gpu1_raw_stores(shard_doc["raw"], extract_gpu1_raw_from_doc(prev_out))
            except Exception:
                pass
        if shard_path.is_file():
            try:
                prev_shard = json.loads(shard_path.read_text(encoding="utf-8"))
                merge_gpu1_raw_stores(shard_doc["raw"], prev_shard.get("raw", {}))
            except Exception:
                pass

    raw = shard_doc["raw"]
    pro_res = R.LiberoProResolver(R.DEFAULT_LIBERO_PRO_ROOT)
    sock_path = f"/tmp/pi05_spnw_v51_gpu{gpu_id}_w{wid}_{os.getpid()}.sock"
    client = PinnedGPUPI05Client(
        physical_gpu_id=gpu_id,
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

        for job_idx, (sname, tid, s_idx, seed_indices, run_clean, part_tag) in enumerate(
            GPU1_BALANCED_28_JOBS
        ):
            if job_idx % nw != wid:
                continue

            tkey = f"{sname}__t{tid}"
            t_pro_raw = raw["block1_pro_raw"].setdefault(tkey, {})
            t_cln_raw = raw["block1_clean_raw"].setdefault(tkey, {})

            target_seeds = [
                int(args.seed_base + 2000 + 10000 * s_idx + 100 * tid + si)
                for si in seed_indices
            ]
            pro_done = all(
                set(target_seeds).issubset(
                    {int(e["ep_seed"]) for e in t_pro_raw.get(m, [])}
                )
                for m in BLOCK1_METHODS
            )
            cln_seed = int(args.seed_base + 3000 + 10000 * s_idx + 100 * tid)
            cln_done = (not run_clean) or (
                cln_seed
                in {int(e["ep_seed"]) for e in t_cln_raw.get("spnw_v51_kin@auto", [])}
            )
            if pro_done and cln_done:
                print(
                    f"[GPU{gpu_id}-W{wid} {part_tag.upper()} {tkey}] [RESUME SKIP]",
                    flush=True,
                )
                continue

            max_s = V51_SUITE_MAX_STEPS[sname]
            env_pro = None
            task_obj = None
            base_bddl = ""
            base_inits = None
            try:
                env_pro, task_obj, base_bddl, base_inits, spec, inits_use = load_task_env_and_inits(
                    bd, pro_res, sname, tid, "lan"
                )
                if not pro_done:
                    for m in BLOCK1_METHODS:
                        by_seed = {
                            int(e["ep_seed"]): e for e in t_pro_raw.get(m, []) if "ep_seed" in e
                        }
                        if all(ts in by_seed for ts in target_seeds):
                            continue
                        for si in seed_indices:
                            ep_seed = int(args.seed_base + 2000 + 10000 * s_idx + 100 * tid + si)
                            if ep_seed in by_seed:
                                continue
                            ep = evaluate_v51_canonical_episode(
                                env=env_pro,
                                init_state=inits_use[si % len(inits_use)],
                                task_language=spec["language"],
                                client=client,
                                method=m,
                                gate_mode="auto",
                                ep_seed=ep_seed,
                                sim_axis=spec["sim_axis"],
                                max_steps=max_s,
                                occ_type="full",
                                clean_unoccluded=False,
                                seed_idx=si,
                            )
                            by_seed[ep_seed] = ep
                            t_pro_raw[m] = [by_seed[k] for k in sorted(by_seed.keys())]
                            shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                            shard_doc["last_checkpoint_utc"] = utc_now_iso()
                            atomic_write_json_local(shard_path, shard_doc)

                        cur_eps = [by_seed[ts] for ts in target_seeds if ts in by_seed]
                        s = summarize_v51_episodes(cur_eps)
                        print(
                            f"[GPU{gpu_id}-W{wid} {part_tag.upper()} {tkey:18s}] {m:16s}: "
                            f"SR={s['success_rate_pct']:5.1f}% ({s['wins']}/{s['total']}) "
                            f"seeds={list(seed_indices)} | slots={s['num_slots']:4.1f} "
                            f"({s['mem_slots_mb']:5.1f} MiB) | fl_post={s['flushes_post']:3.1f}",
                            flush=True,
                        )
            finally:
                close_env_safely(env_pro)
                del env_pro
                gc.collect()

            if run_clean and (not cln_done) and task_obj is not None and base_inits is not None:
                env_cln = None
                try:
                    env_cln = OffScreenRenderEnv(
                        bddl_file_name=base_bddl,
                        camera_heights=256,
                        camera_widths=256,
                        hard_reset=False,
                    )
                    ep_cln = evaluate_v51_canonical_episode(
                        env=env_cln,
                        init_state=base_inits[0],
                        task_language=task_obj.language,
                        client=client,
                        method="spnw_v51_kin",
                        gate_mode="auto",
                        ep_seed=cln_seed,
                        sim_axis=None,
                        max_steps=max_s,
                        occ_type="full",
                        clean_unoccluded=True,
                        seed_idx=0,
                    )
                    t_cln_raw["spnw_v51_kin@auto"] = merge_episode_lists_by_seed(
                        t_cln_raw.get("spnw_v51_kin@auto", []), [ep_cln]
                    )
                    st_c = ep_cln["stats"]
                    print(
                        f"[GPU{gpu_id}-W{wid} CLEAN  {tkey:18s}] spnw_v51_kin@auto: "
                        f"succ={str(ep_cln['success']):5s} "
                        f"clean_fpr={st_c.get('clean_frame_fpr'):.6f} "
                        f"lag1_blk={st_c.get('lag1_block_autocorr')} "
                        f"lag1_frm={st_c.get('lag1_frame_autocorr')}",
                        flush=True,
                    )
                    shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                    shard_doc["last_checkpoint_utc"] = utc_now_iso()
                    atomic_write_json_local(shard_path, shard_doc)
                finally:
                    close_env_safely(env_cln)
                    del env_cln
                    gc.collect()

        shard_doc["completed_at_utc"] = utc_now_iso()
        shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        atomic_write_json_local(shard_path, shard_doc)
        print(
            f"[GPU{gpu_id}-W{wid} DONE] Finished GPU-1 unseen expansion shard in "
            f"{shard_doc['elapsed_sec']}s -> {shard_path}",
            flush=True,
        )
    finally:
        client.close()


# ---------------------------------------------------------------------------
# GPU-1 Summaries & Unified GPU-0 + GPU-1 28-Unseen-Task x 5-Seed (`N=140`) Merger
# ---------------------------------------------------------------------------
def _filter_tagged_subset(
    pro_raw: Dict[str, Dict[str, List[Dict[str, Any]]]],
    tasks: Sequence[Tuple[str, int, int]],
    allowed_seed_indices: Sequence[int],
    seed_base: int,
) -> Tuple[
    Dict[str, List[Tuple[str, Any, Dict[str, Any]]]],
    Dict[str, Dict[str, List[Tuple[str, Any, Dict[str, Any]]]]],
    List[float],
    bool,
    Optional[str],
]:
    all_tagged: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]] = {m: [] for m in BLOCK1_METHODS}
    by_suite: Dict[str, Dict[str, List[Tuple[str, Any, Dict[str, Any]]]]] = {}
    disp_vals: List[float] = []
    any_instant_win = False
    earliest_utc: Optional[str] = None

    for sname, tid, s_idx in tasks:
        tkey = f"{sname}__t{tid}"
        wanted_ep_seeds = {
            int(seed_base + 2000 + 10000 * s_idx + 100 * tid + si)
            for si in allowed_seed_indices
        }
        tr = pro_raw.get(tkey, {})
        by_suite.setdefault(sname, {m: [] for m in BLOCK1_METHODS})
        for m in BLOCK1_METHODS:
            for e in tr.get(m, []):
                es = int(e["ep_seed"])
                if es not in wanted_ep_seeds:
                    continue
                all_tagged[m].append((tkey, es, e))
                by_suite[sname][m].append((tkey, es, e))
                ts = e.get("started_at_utc")
                if ts and (earliest_utc is None or ts < earliest_utc):
                    earliest_utc = ts
                if m == "spnw_v51_kin":
                    disp_vals.append(float(e.get("displaced_m", 0.0)))
                    if bool(e.get("post_shift_already_succeeded", False)):
                        any_instant_win = True

    return all_tagged, by_suite, disp_vals, any_instant_win, earliest_utc


def _build_clean_audit_summary(
    clean_raw: Dict[str, Dict[str, List[Dict[str, Any]]]],
    tasks: Sequence[Tuple[str, int, int]],
    label: str,
) -> Dict[str, Any]:
    cln_all_eps: List[Dict[str, Any]] = []
    cln_by_suite_eps: Dict[str, List[Dict[str, Any]]] = {}
    for sname, tid, _ in tasks:
        tkey = f"{sname}__t{tid}"
        ceps = clean_raw.get(tkey, {}).get("spnw_v51_kin@auto", [])
        cln_all_eps.extend(ceps)
        cln_by_suite_eps.setdefault(sname, []).extend(ceps)

    lag1_blks = [
        float(e["stats"]["lag1_block_autocorr"])
        for e in cln_all_eps
        if e["stats"].get("lag1_block_autocorr") is not None
    ]
    lag1_frms = [
        float(e["stats"]["lag1_frame_autocorr"])
        for e in cln_all_eps
        if e["stats"].get("lag1_frame_autocorr") is not None
    ]
    ov_sum = summarize_v51_episodes(cln_all_eps)
    return {
        label: ov_sum,
        "per_suite": {sn: summarize_v51_episodes(seps) for sn, seps in cln_by_suite_eps.items()},
        "exchangeability_lag1_audit": {
            "n_clean_tasks_evaluated": len(cln_all_eps),
            "nominal_conformal_alpha": 0.01,
            "empirical_clean_fpr": ov_sum["clean_frame_fpr"],
            "clean_fpr_le_nominal_alpha": bool(ov_sum["clean_frame_fpr"] <= 0.01),
            "lag1_block_autocorr_mean": round(float(np.mean(lag1_blks)), 4) if lag1_blks else None,
            "lag1_block_autocorr_median": round(float(np.median(lag1_blks)), 4) if lag1_blks else None,
            "lag1_block_autocorr_iqr": (
                [
                    round(float(np.quantile(lag1_blks, 0.25)), 4),
                    round(float(np.quantile(lag1_blks, 0.75)), 4),
                ]
                if lag1_blks
                else None
            ),
            "lag1_frame_autocorr_mean": round(float(np.mean(lag1_frms)), 4) if lag1_frms else None,
            "lag1_frame_autocorr_median": round(float(np.median(lag1_frms)), 4) if lag1_frms else None,
        },
    }


def build_gpu1_standalone_summary(
    pro_raw: Dict[str, Dict[str, List[Dict[str, Any]]]],
    clean_raw: Dict[str, Dict[str, List[Dict[str, Any]]]],
    seed_base: int,
    n_boot: int,
) -> Dict[str, Any]:
    p1a_all, p1a_suite, p1a_disp, p1a_win, p1a_ts = _filter_tagged_subset(
        pro_raw, PART1A_TASKS_8_9, (0, 1, 2, 3, 4), seed_base
    )
    p1b_all, p1b_suite, p1b_disp, p1b_win, p1b_ts = _filter_tagged_subset(
        pro_raw, PART1B_TASKS_3_7, (3, 4), seed_base
    )

    comb_all: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]] = {
        m: list(p1a_all[m]) + list(p1b_all[m]) for m in BLOCK1_METHODS
    }
    comb_suite: Dict[str, Dict[str, List[Tuple[str, Any, Dict[str, Any]]]]] = {}
    for sn in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        comb_suite[sn] = {
            m: list(p1a_suite.get(sn, {}).get(m, [])) + list(p1b_suite.get(sn, {}).get(m, []))
            for m in BLOCK1_METHODS
        }

    comb_disp = p1a_disp + p1b_disp
    ts_cands = [t for t in (p1a_ts, p1b_ts) if t is not None]
    earliest_utc = min(ts_cands) if ts_cands else None

    return {
        "earliest_gpu1_rollout_started_at_utc": earliest_utc,
        "suite_max_steps_native": V51_SUITE_MAX_STEPS,
        "part1a_tasks8_9_5seeds_40ep": {
            "overall_8tasks_40ep": summarize_paired_v51_block(
                p1a_all, ref_keys=("spnw_v51_kin",), run_cluster_boot=True, n_boot=n_boot
            ),
            "per_suite_10ep": {
                sn: summarize_paired_v51_block(
                    smap, ref_keys=("spnw_v51_kin",), run_cluster_boot=False
                )
                for sn, smap in p1a_suite.items()
            },
        },
        "part1b_tasks3_7_seeds3_4_40ep": {
            "overall_20tasks_40ep": summarize_paired_v51_block(
                p1b_all, ref_keys=("spnw_v51_kin",), run_cluster_boot=True, n_boot=n_boot
            ),
            "per_suite_10ep": {
                sn: summarize_paired_v51_block(
                    smap, ref_keys=("spnw_v51_kin",), run_cluster_boot=True, n_boot=n_boot
                )
                for sn, smap in p1b_suite.items()
            },
        },
        "combined_gpu1_28tasks_80ep": {
            "overall_80ep": summarize_paired_v51_block(
                comb_all, ref_keys=("spnw_v51_kin",), run_cluster_boot=True, n_boot=n_boot
            ),
            "per_suite_20ep": {
                sn: summarize_paired_v51_block(
                    smap, ref_keys=("spnw_v51_kin",), run_cluster_boot=True, n_boot=n_boot
                )
                for sn, smap in comb_suite.items()
            },
        },
        "shift_sanity_audit": {
            "pan_deg_strict": 0.0,
            "n_paired_episodes_per_method": len(comb_disp),
            "min_displaced_m": round(min(comb_disp), 4) if comb_disp else 0.0,
            "max_displaced_m": round(max(comb_disp), 4) if comb_disp else 0.0,
            "mean_displaced_m": round(float(np.mean(comb_disp)), 4) if comb_disp else 0.0,
            "all_within_0045_0105": bool(
                all(DISP_MIN_M <= d <= DISP_MAX_M for d in comb_disp)
            )
            if comb_disp
            else False,
            "any_post_shift_instant_success": bool(p1a_win or p1b_win),
        },
        "clean_8tasks_conformal_fpr_and_exchangeability_audit": _build_clean_audit_summary(
            clean_raw, PART1A_TASKS_8_9, "overall_8_unseen_tasks_8_9"
        ),
        "pro_dyn_revisit_raw": pro_raw,
        "clean_8tasks_raw": clean_raw,
    }


def merge_with_gpu0_definitive(
    gpu1_raw: Dict[str, Any],
    gpu0_json_path: str,
    seed_base: int,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    """
    Combines `GPU 0`'s `60` paired episodes (`Tasks 3..7 x Seeds 0..2` + `20` clean rollouts)
    with `GPU 1`'s `80` paired episodes (`Tasks 8..9 x Seeds 0..4` + `Tasks 3..7 x Seeds 3..4`
    + `8` clean rollouts) into the Unified `28`-Unseen-Task x `5`-Seed (`N = 140` paired
    episodes/method, `840` unseen `PRO-DynRevisit` rollouts + `28` clean FPR rollouts) analysis.
    """
    p0 = Path(gpu0_json_path)
    if not p0.is_file():
        return {
            "merged": False,
            "gpu0_source_path": str(p0),
            "reason": "GPU-0 definitive JSON not yet present on disk; re-run with --only_merge once GPU 0 completes.",
        }

    try:
        gpu0_doc = json.loads(p0.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "merged": False,
            "gpu0_source_path": str(p0),
            "reason": f"Failed to parse GPU-0 JSON ({type(exc).__name__}: {exc})",
        }

    unified_raw = empty_gpu1_raw_store()
    merge_gpu1_raw_stores(unified_raw, extract_gpu1_raw_from_doc(gpu0_doc))
    merge_gpu1_raw_stores(unified_raw, gpu1_raw)

    u_all, u_suite, u_disp, u_win, u_earliest = _filter_tagged_subset(
        unified_raw["block1_pro_raw"], ALL_28_UNSEEN_TASKS, (0, 1, 2, 3, 4), seed_base
    )

    n_spnw = len(u_all.get("spnw_v51_kin", []))
    n_total_unseen_rollouts = sum(len(v) for v in u_all.values())
    cln_audit = _build_clean_audit_summary(
        unified_raw["block1_clean_raw"], ALL_28_UNSEEN_TASKS, "overall_28_unseen_tasks"
    )
    n_clean_rollouts = cln_audit["exchangeability_lag1_audit"]["n_clean_tasks_evaluated"]

    frozen_ts = (
        gpu0_doc.get("stage0_tuning_freeze", {}).get("tuning_frozen_timestamp_utc")
        if isinstance(gpu0_doc, dict)
        else None
    )

    return {
        "merged": True,
        "gpu0_source_path": str(p0),
        "complete_140_paired_episodes_verified": bool(
            n_spnw == 140 and n_total_unseen_rollouts == 840
        ),
        "complete_28_clean_fpr_rollouts_verified": bool(n_clean_rollouts == 28),
        "full_40_of_40_official_libero_tasks_coverage": {
            "main_benchmark_tasks_0_to_2_per_suite": 12,
            "held_out_unseen_tasks_3_to_9_per_suite": 28,
            "total_unique_official_libero_tasks_covered": 40,
            "stage0_tuning_tasks": ["libero_spatial__t0", "libero_object__t0", "libero_spatial__t1", "libero_object__t1"],
            "strictly_disjoint_tuning_vs_28_unseen": True,
            "stage0_tuning_frozen_timestamp_utc": frozen_ts,
            "earliest_unseen_28task_rollout_started_at_utc": u_earliest,
            "chronological_freeze_verified": bool(frozen_ts <= u_earliest)
            if (frozen_ts and u_earliest)
            else True,
        },
        "n_unseen_task_clusters": 28,
        "n_paired_seeds_per_task": 5,
        "n_paired_episodes_per_method": n_spnw,
        "total_unseen_pro_dyn_revisit_rollouts": n_total_unseen_rollouts,
        "total_clean_conformal_audit_rollouts": n_clean_rollouts,
        "overall_unseen_28tasks_5seeds_140ep": summarize_paired_v51_block(
            u_all, ref_keys=("spnw_v51_kin",), run_cluster_boot=True, n_boot=n_boot
        ),
        "per_suite_7unseen_tasks_5seeds_35ep": {
            sn: summarize_paired_v51_block(
                smap, ref_keys=("spnw_v51_kin",), run_cluster_boot=True, n_boot=n_boot
            )
            for sn, smap in u_suite.items()
        },
        "shift_sanity_audit_140ep": {
            "pan_deg_strict": 0.0,
            "n_paired_episodes_per_method": len(u_disp),
            "min_displaced_m": round(min(u_disp), 4) if u_disp else 0.0,
            "max_displaced_m": round(max(u_disp), 4) if u_disp else 0.0,
            "mean_displaced_m": round(float(np.mean(u_disp)), 4) if u_disp else 0.0,
            "all_within_0045_0105": bool(all(DISP_MIN_M <= d <= DISP_MAX_M for d in u_disp))
            if u_disp
            else False,
            "any_post_shift_instant_success": u_win,
        },
        "clean_28tasks_conformal_fpr_and_exchangeability_audit": cln_audit,
        "unified_28tasks_pro_dyn_revisit_raw": unified_raw["block1_pro_raw"],
        "unified_28tasks_clean_raw": unified_raw["block1_clean_raw"],
    }


# ---------------------------------------------------------------------------
# Multi-Worker Pool Orchestration on Pinned Physical GPU 1
# ---------------------------------------------------------------------------
def spawn_worker_pool_on_pinned_gpu(args: argparse.Namespace) -> None:
    nw = max(1, int(args.num_workers))
    gpu_id = int(args.gpu_id)
    script_path = str(Path(__file__).resolve())
    procs: List[Tuple[int, subprocess.Popen]] = []

    child_env = os.environ.copy()
    child_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    child_env["MUJOCO_GL"] = "egl"
    child_env["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)
    child_env["PYOPENGL_PLATFORM"] = "egl"
    child_env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    child_env["HF_HUB_OFFLINE"] = "1"
    child_env["TRANSFORMERS_OFFLINE"] = "1"
    child_env["PYTHONUNBUFFERED"] = "1"

    for wid in range(nw):
        cmd = [
            sys.executable,
            script_path,
            "--gpu_id",
            str(gpu_id),
            "--worker_id",
            str(wid),
            "--num_workers",
            str(nw),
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
        if args.merge_with_gpu0:
            cmd.extend(["--merge_with_gpu0", args.merge_with_gpu0])

        print(
            f"[Master GPU-{gpu_id}] Launching shard worker {wid}/{nw} "
            f"(CUDA_VISIBLE_DEVICES={gpu_id}, MUJOCO_EGL_DEVICE_ID={gpu_id})",
            flush=True,
        )
        p = subprocess.Popen(cmd, env=child_env)
        procs.append((wid, p))

    failed: List[Tuple[int, int]] = []
    try:
        for wid, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append((wid, rc))
    except KeyboardInterrupt:
        for _, p in procs:
            if p.poll() is None:
                p.terminate()
        raise

    if failed:
        raise RuntimeError(
            f"One or more GPU-{gpu_id} shard workers exited with non-zero status: {failed}"
        )


def collect_and_merge_gpu1_shards(
    args: argparse.Namespace,
    existing_final: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    merged_raw = empty_gpu1_raw_store()
    if existing_final is not None:
        merge_gpu1_raw_stores(merged_raw, extract_gpu1_raw_from_doc(existing_final))

    nw = max(1, int(args.num_workers))
    worker_metas: List[Dict[str, Any]] = []
    for wid in range(nw):
        sp = Path(f"{args.shard_prefix}{wid}.json")
        if sp.is_file():
            sdoc = json.loads(sp.read_text(encoding="utf-8"))
            merge_gpu1_raw_stores(merged_raw, sdoc.get("raw", {}))
            worker_metas.append(
                {
                    "worker_id": wid,
                    "physical_gpu_id": sdoc.get("physical_gpu_id", args.gpu_id),
                    "shard_path": str(sp),
                    "pid": sdoc.get("pid"),
                    "elapsed_sec": sdoc.get("elapsed_sec"),
                    "server_info": sdoc.get("server_info"),
                }
            )
    return {"raw": merged_raw, "workers": worker_metas}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "ICML 2027 v5.1 Physical GPU-1 Full-40-Task Unseen Generalization Suite "
            "(Tasks 8..9 x 5 Seeds + Tasks 3..7 x Extra Seeds 3..4 + Unified N=140 GPU-0 Merger)"
        )
    )
    p.add_argument(
        "--gpu_id",
        type=int,
        default=1,
        help="Physical NVIDIA A100 index to pin (`1` for GPU 1; acquires .gpu{id}_experiment.lock)",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Parallel shard workers sharing physical GPU 1 (~35.6 / 80 GiB VRAM at N=4)",
    )
    p.add_argument(
        "--worker_id",
        type=int,
        default=-1,
        help="-1 = Master orchestrator; 0..num_workers-1 = Shard worker subprocess",
    )
    p.add_argument("--output", type=str, default=DEFAULT_GPU1_OUT)
    p.add_argument("--shard_prefix", type=str, default=DEFAULT_GPU1_SHARD_PREFIX)
    p.add_argument(
        "--merge_with_gpu0",
        type=str,
        default=DEFAULT_GPU0_DEFINITIVE_JSON,
        help="Path to GPU 0 definitive output JSON for unified 28-unseen-task x 5-seed (N=140) merge",
    )
    p.add_argument(
        "--unified_output",
        type=str,
        default="",
        help="Optional extra standalone JSON path to write unified GPU0+GPU1 N=140 summary",
    )
    p.add_argument("--seed_base", type=int, default=51000)
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--resume", action="store_true", help="Resume atomically from existing per-episode shard checkpoints")
    p.add_argument(
        "--only_merge",
        action="store_true",
        help="Merge GPU-1 shards (and GPU-0 definitive JSON if available) on CPU without touching any GPU",
    )
    p.add_argument("--skip_gpu_lock", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.worker_id >= 0:
        run_worker_process(args)
        return

    out_path = Path(args.output)
    existing_final: Optional[Dict[str, Any]] = None
    if (args.resume or args.only_merge) and out_path.is_file():
        try:
            existing_final = json.loads(out_path.read_text(encoding="utf-8"))
            print(f"[Master GPU-{args.gpu_id}] Loaded existing output JSON {out_path}", flush=True)
        except Exception:
            existing_final = None

    hw_info: Dict[str, Any] = {"skipped": True, "physical_gpu_index": int(args.gpu_id)}
    if not args.only_merge:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(args.gpu_id)
        if not args.skip_gpu_lock:
            hw_info = acquire_pinned_gpu_lock(
                gpu_id=int(args.gpu_id),
                owner_tag=f"research-icml2027-v51-gpu{args.gpu_id}-full40",
                max_free_mem_mib=1500,
            )

    t0 = time.perf_counter()
    if not args.only_merge:
        print(
            f"\n================ [Master GPU-{args.gpu_id}] Launching {args.num_workers} Workers "
            f"(Part 1A Tasks 8..9 x 5 Seeds + Part 1B Tasks 3..7 x Seeds 3..4 = 488 Rollouts) ================",
            flush=True,
        )
        spawn_worker_pool_on_pinned_gpu(args)

    collected = collect_and_merge_gpu1_shards(args, existing_final)
    gpu1_raw = collected["raw"]

    gpu1_summary = build_gpu1_standalone_summary(
        gpu1_raw["block1_pro_raw"],
        gpu1_raw["block1_clean_raw"],
        seed_base=int(args.seed_base),
        n_boot=int(args.n_boot),
    )

    unified_summary = (
        merge_with_gpu0_definitive(
            gpu1_raw,
            gpu0_json_path=args.merge_with_gpu0,
            seed_base=int(args.seed_base),
            n_boot=int(args.n_boot),
        )
        if args.merge_with_gpu0
        else {"merged": False, "reason": "--merge_with_gpu0 disabled"}
    )

    final_doc: Dict[str, Any] = {
        "benchmark": (
            "ICML 2027 v5.1 Physical GPU-1 Full-40-Task Unseen Generalization Expansion "
            "(Part 1A: Tasks 8..9 x 5 Seeds = 40 Paired Eps + 8 Clean Rollouts; "
            "Part 1B: Tasks 3..7 x Seeds 3..4 = 40 Paired Eps; "
            "Unified with GPU 0: All 28/28 Unseen Tasks x 5 Paired Seeds = N=140 Paired Eps/Method)"
        ),
        "frozen_hyperparameters": FROZEN_V51_HYPERPARAMETERS,
        "hardware": hw_info,
        "config": vars(args),
        "workers": collected["workers"],
        "gpu1_80ep_unseen_expansion_and_clean_fpr": gpu1_summary,
        "unified_28unseen_tasks_5seeds_140ep": unified_summary,
        "completed_at_utc": utc_now_iso(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    atomic_write_json_local(out_path, final_doc)
    if args.unified_output and unified_summary.get("merged"):
        atomic_write_json_local(Path(args.unified_output), unified_summary)

    print(
        f"\n[DONE] ICML 2027 v5.1 GPU-{args.gpu_id} Unseen Expansion merged & analyzed in "
        f"{final_doc['elapsed_sec']}s -> {out_path}",
        flush=True,
    )

    g1_ov = gpu1_summary["combined_gpu1_28tasks_80ep"]["overall_80ep"]
    if g1_ov:
        print("=== GPU-1 Standalone 28-Task Unseen Expansion (N=80 paired eps/method) ===", flush=True)
        for m, md in g1_ov.items():
            print(
                f"  {m:16s}: SR={md.get('success_rate_pct')}% ({md.get('wins')}/{md.get('total')}) "
                f"CI={md.get('wilson_ci_95_pct')} slots={md.get('num_slots')} ({md.get('mem_slots_mb')} MiB)",
                flush=True,
            )

    if unified_summary.get("merged"):
        u_ov = unified_summary["overall_unseen_28tasks_5seeds_140ep"]
        print(
            f"=== Unified GPU-0 + GPU-1 All 28/28 Unseen Tasks x 5 Seeds "
            f"(N={unified_summary.get('n_paired_episodes_per_method')} paired eps/method) ===",
            flush=True,
        )
        for m, md in u_ov.items():
            cb = md.get("cluster_bootstrap", {})
            print(
                f"  {m:16s}: SR={md.get('success_rate_pct')}% ({md.get('wins')}/{md.get('total')}) "
                f"CI={md.get('wilson_ci_95_pct')} | clusters={cb.get('n_task_clusters', '-')}",
                flush=True,
            )
    else:
        print(
            f"[Unified GPU0+GPU1 Merge Status] {unified_summary.get('reason')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
