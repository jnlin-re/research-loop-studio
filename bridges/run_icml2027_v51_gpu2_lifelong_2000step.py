#!/usr/bin/env python3
"""
ICML 2027 Track 1 — v5.1 Physical GPU-2 Continuous 10-Round Lifelong Deployment (`T >= 2,200` Steps)
====================================================================================================
Directly answers Senior AC Round-1 Fixes #3 & #4 and Round-2 K-Sweep + Same-Key kNN Critique,
pinned strictly to physical `GPU 2` (`--gpu_id 2 --num_workers 4`) with ZERO overlap against `GPU 0`
or `GPU 1`:

  - Continuous 10-Round Workspace-Revisit Lifelong Deployment (`T = 2,500..3,600+` Cumulative
    MuJoCo Simulation Steps per Deployment; `2,300..3,200` Active Execution Steps >= 2,000):
      * 8 Held-Out Unseen Task Deployments across ALL 4 official LIBERO suites (`2` per suite,
        sharded `2` deployments/worker across `--num_workers 4` on `GPU 2`):
          - `libero_spatial`: T3 & T6 (`230` steps/round x 10 rounds)
          - `libero_object`:  T3 & T6 (`230` steps/round x 10 rounds)
          - `libero_goal`:    T3 & T5 (`230` steps/round x 10 rounds)
          - `libero_10`:      T4 & T6 (`320` steps/round x 10 rounds)
      * Persistent episodic memory across all 10 rounds (`keep_memory=False` on `r=0`,
        `keep_memory=True` on `r=1..9`).
      * Physically realistic tabletop object relocation on every Round `r >= 1`
        (`0.055 <= displaced_m <= 0.105`, `>= 0.055 m` separation from Round `r-1`,
        `|dz| < 0.03 m`, and `not env.check_success()`).
      * Start of every Round `r >= 1`: `8` real unoccluded MuJoCo workspace-observation steps
        sweeping through `2` collision-free free-air waypoints toward the prior round's approach
        neighborhood `(x^{(r-1)}_xy, home_z - 0.04)` and back to `home_eef` BEFORE `75%` duty-cycle
        `(step % 12) < 9` `agentview` burst blackouts begin:
          - `spnw_v51_kin` (K=16, 32 MiB): Revisiting the neighborhood of `x^{(r-1)}` with an
            unoccluded camera observes that the target object is gone from `x^{(r-1)}` and relocated
            to `x^{(r)}`, triggering Operator 2 (patch-selective local surprise flushing) while
            maintaining bounded K=16 diversity coverage.
          - `worldmem_kin` (K=inf, top_k=3) & `same_key_1nn` (Learned-Free Same-Key 1-NN Retrieval:
            `method="worldmem_kin", hyperparams={"top_k": 1}`): Accumulate 200..450+ stale visual
            anchors (400..900+ MiB) across `T -> 2,500+` steps without surprise flushing or bounded
            eviction, recalling ghost images of old object positions whenever the arm passes within
            `r_sup = 0.125 m` of historical trajectories from Rounds `0..r-1`.
          - `spnw_v51_k4` (K=4, 8 MiB): Under-covers multi-waypoint trajectories via aggressive eviction.
          - `no_mem` (0 MiB): Blind during `75%` `agentview` blackouts.

  - Evaluates 8 Methods Head-to-Head (`8` deployments x `10` rounds = `N = 80` total rounds/method,
    `N = 72` post-shift rounds `r=1..9`, `N = 48` late-horizon `T >= 1,000..2,200+` rounds `r=4..9`,
    `640` total manipulation rounds):
      1. `no_mem`
      2. `same_key_1nn` (`method="worldmem_kin", hyperparams={"top_k": 1}`)
      3. `spnw_v51_k4`  (K=4, 8 MiB)
      4. `spnw_v51_k8`  (K=8, 16 MiB)
      5. `spnw_v51_kin` (K=16, 32 MiB — Ours)
      6. `spnw_v51_k32` (K=32, 64 MiB)
      7. `spnw_v51_k64` (K=64, 128 MiB)
      8. `worldmem_kin` (K=inf, top_k=3)
"""
from __future__ import annotations

import os
import sys


def _preparse_gpu_id(default_gpu: int = 2) -> int:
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


_EARLY_GPU_ID = _preparse_gpu_id(2)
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, "/home/linjunnuo/research/LIBERO-PRO")
sys.path.insert(0, str(THIS_DIR))

import numpy as np
import run_libero_pro_pi05_spnw_a100 as R

# ---------------------------------------------------------------------------
# Paths, Constants, 8 Held-Out Unseen Lifelong Tasks & 8 Methods
# ---------------------------------------------------------------------------
DEFAULT_GPU2_OUT = "/home/linjunnuo/research/outputs/a100_icml2027_v51_gpu2_lifelong2000.json"
DEFAULT_GPU2_SHARD_PREFIX = "/home/linjunnuo/research/outputs/a100_icml2027_v51_gpu2_shard"

LIFELONG_ROUND_STEPS_BY_SUITE: Dict[str, int] = {
    "libero_spatial": 230,
    "libero_object": 230,
    "libero_goal": 230,
    "libero_10": 320,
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

# 8 Held-Out Unseen Task Deployments across ALL 4 suites (2 per suite).
# Ordered so `idx % 4` assigns Worker 0 & Worker 1 exact (1 LIBERO-10 + 1 Spatial) and
# Worker 2 & Worker 3 exact (1 Goal + 1 Object) -> balanced 2 deployments per worker!
LIFELONG_8_UNSEEN_DEPLOYMENTS: Tuple[Tuple[str, int, int], ...] = (
    ("libero_10", 4, 3),       # W0 (320 steps/round x 10 = 3,200 exec steps)
    ("libero_10", 6, 3),       # W1 (320 steps/round x 10 = 3,200 exec steps)
    ("libero_goal", 3, 2),     # W2 (230 steps/round x 10 = 2,300 exec steps)
    ("libero_goal", 5, 2),     # W3 (230 steps/round x 10 = 2,300 exec steps)
    ("libero_spatial", 3, 0),  # W0 (230 steps/round x 10 = 2,300 exec steps)
    ("libero_spatial", 6, 0),  # W1 (230 steps/round x 10 = 2,300 exec steps)
    ("libero_object", 3, 1),   # W2 (230 steps/round x 10 = 2,300 exec steps)
    ("libero_object", 6, 1),   # W3 (230 steps/round x 10 = 2,300 exec steps)
)

LIFELONG_8_METHODS: Tuple[str, ...] = (
    "no_mem",
    "same_key_1nn",
    "spnw_v51_k4",
    "spnw_v51_k8",
    "spnw_v51_kin",
    "spnw_v51_k32",
    "spnw_v51_k64",
    "worldmem_kin",
)

KEY_COMPARISON_BASELINES: Tuple[str, ...] = (
    "no_mem",
    "same_key_1nn",
    "spnw_v51_k4",
    "worldmem_kin",
)

LIFELONG_DISP_MIN_M = 0.055
LIFELONG_DISP_MAX_M = 0.105
LIFELONG_PREV_SEP_MIN_M = 0.055
_ACTIVE_GPU_LOCK_FH: Optional[Any] = None


def resolve_server_method_and_hyperparams(method_label: str) -> Tuple[str, Dict[str, Any]]:
    """
    Maps each of the 8 evaluated lifelong methods to its exact `pi05_spnw_server.py`
    `(method, hyperparams)` configuration without modifying `pi05_spnw_server.py`.
    """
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
    return method_label, {}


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
    owner_tag: str = "research-icml2027-v51-gpu2-lifelong2000",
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
    inside the isolated single-card visibility, and exposing `keep_memory` on `reset_episode`.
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
    ) -> Dict[str, Any]:
        return self._rpc(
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
# Statistical Suite (B = 10,000 Cluster Bootstrap + Exact 2^C Sign-Flip + McNemar + Holm)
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


def exact_cluster_signflip_p(task_diffs: np.ndarray, max_exact_clusters: int = 24) -> float:
    diffs = np.asarray(task_diffs, dtype=np.float64)
    c_num = int(diffs.shape[0])
    if c_num == 0:
        return 1.0
    obs_abs = abs(float(diffs.sum()))
    if obs_abs <= 1e-12:
        return 1.0
    thr = max(1e-12, obs_abs - 1e-9)
    if c_num <= max_exact_clusters:
        total_perms = 1 << c_num
        bit_pos = np.arange(c_num, dtype=np.uint32)
        exceed = 0
        chunk_sz = 65536
        for start in range(0, total_perms, chunk_sz):
            end = min(total_perms, start + chunk_sz)
            masks = np.arange(start, end, dtype=np.uint32)[:, None]
            bits = ((masks >> bit_pos[None, :]) & 1).astype(np.float64)
            signs = 2.0 * bits - 1.0
            perm_abs = np.abs(signs @ diffs)
            exceed += int(np.sum(perm_abs >= thr))
        return round(min(1.0, float(exceed) / float(total_perms)), 6)
    rng = np.random.default_rng(202705)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(50000, c_num))
    perm_abs = np.abs(signs @ diffs)
    pval = float((np.sum(perm_abs >= thr) + 1.0) / 50001.0)
    return round(min(1.0, pval), 6)


def hierarchical_cluster_bootstrap(
    method_task_outcomes: Dict[str, Dict[str, List[Tuple[Any, bool]]]],
    ref_method: str,
    n_boot: int = 10000,
    seed: int = 202752,
) -> Dict[str, Any]:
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
        return {"error": "No aligned paired rounds found within task clusters"}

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
        boot_samples = data[:, c_exp, seed_idx]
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

    # Focused 4-baseline family Holm adjustment (`no_mem`, `same_key_1nn`, `spnw_v51_k4`, `worldmem_kin`)
    key_two = {k: boot_two_pvals[k] for k in KEY_COMPARISON_BASELINES if k in boot_two_pvals}
    key_one = {k: boot_one_pvals[k] for k in KEY_COMPARISON_BASELINES if k in boot_one_pvals}
    key_sf = {k: signflip_pvals[k] for k in KEY_COMPARISON_BASELINES if k in signflip_pvals}
    holm_key_two = holm_bonferroni_dict(key_two)
    holm_key_one = holm_bonferroni_dict(key_one)
    holm_key_sf = holm_bonferroni_dict(key_sf)
    for k in key_two:
        comparisons[k]["key4_cluster_bootstrap_two_sided_holm_p"] = holm_key_two[k]
        comparisons[k]["key4_cluster_bootstrap_one_sided_holm_p"] = holm_key_one[k]
        comparisons[k]["key4_exact_cluster_signflip_holm_p"] = holm_key_sf[k]

    return {
        "reference_method": ref_method,
        "n_task_clusters": c_num,
        "n_paired_rounds_per_method": n_total_paired,
        "n_bootstrap_resamples": n_boot,
        "task_clusters": valid_tasks,
        "per_method": per_method_report,
        "vs_reference": comparisons,
    }


def summarize_v51_rounds(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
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
    cum_steps_list = [int(e.get("cumulative_sim_steps", 0)) for e in eps]

    return {
        "wins": wins,
        "total": total,
        "success_rate_pct": sr,
        "wilson_ci_95_pct": ci,
        "mean_steps_to_finish_or_cap": round(float(np.mean(step_list)), 1) if step_list else 0.0,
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
        "mean_cumulative_sim_steps": round(float(np.mean(cum_steps_list)), 1) if cum_steps_list else 0.0,
        "num_slots": round(float(np.mean([e["stats"].get("num_slots", 0) for e in eps])), 2) if eps else 0.0,
        "max_num_slots": int(max([int(e["stats"].get("num_slots", 0)) for e in eps])) if eps else 0,
        "mem_slots_mb": round(float(np.mean([e["stats"].get("mem_slots_mb", 0.0) for e in eps])), 3) if eps else 0.0,
        "max_mem_slots_mb": round(float(max([float(e["stats"].get("mem_slots_mb", 0.0)) for e in eps])), 3) if eps else 0.0,
        "mean_sigma_eff_m": round(float(np.mean(sigma_effs)), 5) if sigma_effs else 0.05,
        "flushes_post_revisit": round(float(np.mean([e["stats"].get("flushes_post_shift", 0) for e in eps])), 2) if eps else 0.0,
        "flushes_exec": round(float(np.mean([e["stats"].get("flushes_exec", 0) for e in eps])), 2) if eps else 0.0,
        "substitutions": round(float(np.mean([e["stats"].get("substitutions", 0) for e in eps])), 2) if eps else 0.0,
        "approach_substitutions": round(float(np.mean([e["stats"].get("approach_substitutions", 0) for e in eps])), 2) if eps else 0.0,
        "transport_substitutions": round(float(np.mean([e["stats"].get("transport_substitutions", 0) for e in eps])), 2) if eps else 0.0,
        "phase_abstentions": round(float(np.mean([e["stats"].get("phase_abstentions", 0) for e in eps])), 2) if eps else 0.0,
        "corrupt_writes_total": corrupt_writes_total,
        "clean_frame_fpr": clean_fpr,
        "autogate_f1": f1,
        "mean_retrieve_ms": round(float(np.mean(ret_ms)), 3) if ret_ms else 0.0,
        "mean_p95_retrieve_ms": round(float(np.mean(p95_ret_ms)), 3) if p95_ret_ms else 0.0,
        "mean_chunk_ms": round(float(np.mean(act_ms)), 2) if act_ms else 0.0,
        "peak_vram_mb": round(max(vram_peaks), 1) if vram_peaks else 0.0,
    }


def summarize_paired_lifelong_window(
    cell_eps: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]],
    ref_key: str = "spnw_v51_kin",
    run_cluster_boot: bool = True,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    cluster_input: Dict[str, Dict[str, List[Tuple[Any, bool]]]] = {}

    for mkey, tagged in cell_eps.items():
        eps = [e for _, _, e in tagged]
        summ = summarize_v51_rounds(eps)
        per_task_sr: Dict[str, List[int]] = {}
        for tk, rk, e in tagged:
            per_task_sr.setdefault(tk, []).append(int(bool(e["success"])))
            cluster_input.setdefault(mkey, {}).setdefault(tk, []).append((rk, bool(e["success"])))
        if per_task_sr:
            tsrs = [100.0 * float(np.mean(v)) for v in per_task_sr.values()]
            summ["n_deployments"] = len(tsrs)
            summ["deployment_mean_sr_pct"] = round(float(np.mean(tsrs)), 2)
            summ["deployment_se_sr_pct"] = round(
                float(np.std(tsrs, ddof=1) / math.sqrt(len(tsrs))) if len(tsrs) > 1 else 0.0,
                2,
            )
        out[mkey] = summ

    if ref_key in cell_eps:
        ref_map = {(tk, rk): bool(e["success"]) for tk, rk, e in cell_eps[ref_key]}
        pvals_all: Dict[str, float] = {}
        bc_all: Dict[str, List[int]] = {}
        for ok, otagged in cell_eps.items():
            if ok == ref_key:
                continue
            omap = {(tk, rk): bool(e["success"]) for tk, rk, e in otagged}
            common = sorted(set(ref_map.keys()) & set(omap.keys()))
            if common:
                rseq = [ref_map[k] for k in common]
                oseq = [omap[k] for k in common]
                b = sum(1 for a, bb in zip(rseq, oseq) if a and not bb)
                c = sum(1 for a, bb in zip(rseq, oseq) if (not a) and bb)
                pvals_all[ok] = mcnemar_exact_p_local(rseq, oseq)
                bc_all[ok] = [b, c]

        key4_pvals = {k: pvals_all[k] for k in KEY_COMPARISON_BASELINES if k in pvals_all}
        out[ref_key]["mcnemar_exact_p_vs_all7"] = pvals_all
        out[ref_key]["mcnemar_holm_p_vs_all7"] = holm_bonferroni_dict(pvals_all)
        out[ref_key]["mcnemar_holm_p_vs_key4"] = holm_bonferroni_dict(key4_pvals)
        out[ref_key]["mcnemar_bc_counts"] = bc_all
        if run_cluster_boot and len(cluster_input) > 1:
            out[ref_key]["cluster_bootstrap"] = hierarchical_cluster_bootstrap(
                cluster_input, ref_method=ref_key, n_boot=n_boot
            )
    return out


# ---------------------------------------------------------------------------
# Sanitized 10-Round Tabletop Object Relocation (`0.055 <= displaced_m <= 0.105`)
# ---------------------------------------------------------------------------
def displace_object_10round_lifelong_sanitized(
    env: Any,
    jname: str,
    qaddr: int,
    rng: np.random.Generator,
    prior_xys: List[np.ndarray],
) -> Dict[str, Any]:
    """
    Deterministic sanitized tabletop relocation for Round `r >= 1` across 10 consecutive rounds:
      - Enforces `0.055 <= displaced_m <= 0.105` (and `>= 0.055 m` separation from immediately
        preceding Round `r-1` coordinate `prev_xy = prior_xys[-1]` so the object is genuinely
        missing from `prev_xy` during Round `r`'s approach-neighborhood revisit!).
      - Enforces vertical tabletop contact stability (`|dz| < 0.03 m`) and `not env.check_success()`.
      - Maximizes spatial diversity across all historical rounds `prior_xys` via tiered separation.
    """
    sim = env.env.sim
    saved_state = sim.get_state()
    base_xyz = sim.data.qpos[qaddr : qaddr + 3].copy()
    center_xy = np.asarray(prior_xys[0], dtype=np.float64)
    prev_xy = np.asarray(prior_xys[-1], dtype=np.float64)
    recent_priors = [np.asarray(p, dtype=np.float64) for p in prior_xys[-3:]]

    other_xys = []
    for oname, oaddr in R.list_free_object_joints(env):
        if oname != jname:
            other_xys.append(sim.data.qpos[oaddr : oaddr + 2].copy())

    x_lo, x_hi = -0.27, 0.25
    y_lo, y_hi = -0.29, 0.29

    cand_xys: List[np.ndarray] = []
    for _ in range(96):
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        mag = float(rng.uniform(0.058, 0.098))
        cand_xys.append(
            np.array([center_xy[0] + mag * math.cos(ang), center_xy[1] + mag * math.sin(ang)], dtype=np.float64)
        )
    ring_offset = float(rng.uniform(0.0, 2.0 * math.pi))
    for m_try in (0.076, 0.088, 0.064, 0.096, 0.059):
        for k_ang in range(72):
            ang = ring_offset + (2.0 * math.pi * k_ang) / 72.0
            cand_xys.append(
                np.array([center_xy[0] + m_try * math.cos(ang), center_xy[1] + m_try * math.sin(ang)], dtype=np.float64)
            )
    # Additional candidates anchored around `prev_xy` in case `center_xy` sits near a workspace corner
    for m_try in (0.074, 0.088, 0.062):
        for k_ang in range(48):
            ang = ring_offset + (2.0 * math.pi * k_ang) / 48.0
            cand_xys.append(
                np.array([prev_xy[0] + m_try * math.cos(ang), prev_xy[1] + m_try * math.sin(ang)], dtype=np.float64)
            )

    # Tiered search: (obstacle_clearance, min_sep_all_priors, min_sep_recent3, measure_mode)
    tiers = (
        (0.078, 0.042, 0.050, "center"),
        (0.058, 0.036, 0.048, "center"),
        (0.045, 0.000, 0.045, "center"),
        (0.042, 0.000, 0.000, "either"),
    )

    for obs_clear, req_all_sep, req_rec_sep, mode in tiers:
        for cand_xy in cand_xys:
            if not (x_lo <= cand_xy[0] <= x_hi and y_lo <= cand_xy[1] <= y_hi):
                continue
            if float(np.linalg.norm(cand_xy - prev_xy)) < (LIFELONG_PREV_SEP_MIN_M - 0.003):
                continue
            if req_all_sep > 0.0 and any(
                float(np.linalg.norm(cand_xy - pxy)) < req_all_sep for pxy in prior_xys
            ):
                continue
            if req_rec_sep > 0.0 and any(
                float(np.linalg.norm(cand_xy - pxy)) < req_rec_sep for pxy in recent_priors
            ):
                continue
            if any(float(np.linalg.norm(cand_xy - oxy)) < obs_clear for oxy in other_xys):
                continue

            sim.set_state(saved_state)
            sim.data.qpos[qaddr : qaddr + 2] = cand_xy
            sim.data.qvel[:] = 0.0
            sim.forward()
            for _ in range(6):
                env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

            already_won = bool(env.check_success())
            new_xyz = sim.data.qpos[qaddr : qaddr + 3].copy()
            dz = abs(float(new_xyz[2] - base_xyz[2]))
            if already_won or dz >= 0.03:
                continue

            disp_center = float(np.linalg.norm(new_xyz[:2] - center_xy))
            disp_prev = float(np.linalg.norm(new_xyz[:2] - prev_xy))
            min_sep_all = min(float(np.linalg.norm(new_xyz[:2] - pxy)) for pxy in prior_xys)

            center_ok = (LIFELONG_DISP_MIN_M <= disp_center <= LIFELONG_DISP_MAX_M) and (
                disp_prev >= LIFELONG_PREV_SEP_MIN_M
            )
            prev_ok = (mode == "either") and (
                LIFELONG_DISP_MIN_M <= disp_prev <= LIFELONG_DISP_MAX_M
            ) and (disp_center >= 0.045)

            if center_ok or prev_ok:
                reported_disp = disp_center if center_ok else disp_prev
                return {
                    "joint": jname,
                    "center_xy": [round(float(center_xy[0]), 4), round(float(center_xy[1]), 4)],
                    "prev_round_xy": [round(float(prev_xy[0]), 4), round(float(prev_xy[1]), 4)],
                    "new_xy": [round(float(new_xyz[0]), 4), round(float(new_xyz[1]), 4)],
                    "displaced_m": round(reported_disp, 4),
                    "disp_from_center_m": round(disp_center, 4),
                    "disp_from_prev_round_m": round(disp_prev, 4),
                    "min_prior_sep_m": round(min_sep_all, 4),
                    "dz_m": round(dz, 4),
                    "post_shift_already_succeeded": False,
                    "bounds_valid": True,
                    "stable": True,
                }

    sim.set_state(saved_state)
    sim.forward()
    return {
        "joint": jname,
        "center_xy": [round(float(center_xy[0]), 4), round(float(center_xy[1]), 4)],
        "prev_round_xy": [round(float(prev_xy[0]), 4), round(float(prev_xy[1]), 4)],
        "new_xy": [round(float(base_xyz[0]), 4), round(float(base_xyz[1]), 4)],
        "displaced_m": 0.0,
        "disp_from_center_m": 0.0,
        "disp_from_prev_round_m": 0.0,
        "min_prior_sep_m": 0.0,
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


# ---------------------------------------------------------------------------
# Continuous 10-Round Workspace-Revisit Lifelong Deployment Evaluator (`T >= 2,200+` Steps)
# ---------------------------------------------------------------------------
def _compute_safe_approach_waypoints(
    home_eef: np.ndarray,
    obj_xy: np.ndarray,
    max_xy_reach: float = 0.16,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes 2 collision-free free-air waypoints (`wp_mid`, `wp_prev_approach`) sweeping from
    `home_eef` toward `(obj_xy, home_z - 0.04)` at safe elevation (`16..22 cm` above tabletop).
    """
    vec_xy = np.asarray(obj_xy, dtype=np.float64)[:2] - home_eef[:2]
    dist_xy = float(np.linalg.norm(vec_xy))
    if dist_xy > max_xy_reach and dist_xy > 1e-8:
        vec_xy = vec_xy * (max_xy_reach / dist_xy)
    tgt_x = float(np.clip(home_eef[0] + vec_xy[0], -0.24, 0.22))
    tgt_y = float(np.clip(home_eef[1] + vec_xy[1], -0.25, 0.25))
    wp_prev_approach = np.array([tgt_x, tgt_y, float(home_eef[2] - 0.040)], dtype=np.float64)
    wp_mid = np.array(
        [
            float(0.5 * (home_eef[0] + tgt_x)),
            float(0.5 * (home_eef[1] + tgt_y)),
            float(home_eef[2] - 0.025),
        ],
        dtype=np.float64,
    )
    return wp_mid, wp_prev_approach


def evaluate_10round_lifelong_deployment(
    env: Any,
    init_state: Optional[Any],
    task_language: str,
    client: PinnedGPUPI05Client,
    method_label: str,
    base_ep_seed: int,
    sim_axis: Optional[str],
    n_rounds: int,
    max_round_steps: int,
    n_action_steps: int = 10,
    on_round_complete: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Executes a continuous 10-round workspace-revisit lifelong deployment (`T = 2,500..3,600+`
    cumulative MuJoCo steps, `2,300..3,200` active execution steps) WITHOUT clearing episodic
    memory between rounds (`keep_memory=False` on `r=0`, `keep_memory=True` on `r=1..9`):
      - Round `r = 0`: Base scene `x^{(0)}` + initial workspace, approach-corridor & peripheral
        calibration -> full `max_round_steps` execution/standby cycle.
      - Rounds `r = 1..9`: Reset MuJoCo scene -> apply sanitized shift to `x^{(r)}`
        (`0.055 <= displaced_m <= 0.105`, `>= 0.055 m` from `x^{(r-1)}`, `not env.check_success()`)
        -> `8` unoccluded workspace-observation steps passing through `2` collision-free waypoints
        toward `(x^{(r-1)}_xy, home_z - 0.04)` (`2` + `3` = `5` obs) and back to `home_eef` (`3` obs)
        -> full `max_round_steps` cycle under `75%` duty-cycle `(step % 12) < 9` `agentview` blackouts!
    """
    started_utc = utc_now_iso()
    server_method, hp = resolve_server_method_and_hyperparams(method_label)
    skip_obs_rpc = server_method in ("no_mem", "wrist_only_mask")

    prior_xys: List[np.ndarray] = []
    rounds_out: List[Dict[str, Any]] = []
    cum_sim_steps = 0
    cum_exec_steps = 0

    for round_idx in range(n_rounds):
        round_ep_seed = int(base_ep_seed + round_idx * 17)
        occ_rng = np.random.default_rng(round_ep_seed + 99991)

        # 1. Reset MuJoCo environment identically across all 8 methods
        env.seed(base_ep_seed)
        env.reset()
        R._snapshot_or_restore_model_visuals(env)
        if init_state is not None:
            try:
                env.set_init_state(init_state)
            except Exception:
                pass
        for _ in range(10):
            env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
            cum_sim_steps += 1
        if sim_axis is not None:
            sim_rng = np.random.default_rng(base_ep_seed + 111)
            R.apply_sim_libero_pro_perturbation(env, sim_axis, task_language, sim_rng)

        jname, qaddr, is_rel = R.resolve_target_object_joint(env, task_language)
        sim = env.env.sim
        if round_idx == 0:
            xy0 = sim.data.qpos[qaddr : qaddr + 2].copy()
            prior_xys.append(xy0)
            shift_info: Dict[str, Any] = {
                "joint": jname,
                "center_xy": [round(float(xy0[0]), 4), round(float(xy0[1]), 4)],
                "prev_round_xy": [round(float(xy0[0]), 4), round(float(xy0[1]), 4)],
                "new_xy": [round(float(xy0[0]), 4), round(float(xy0[1]), 4)],
                "displaced_m": 0.0,
                "disp_from_center_m": 0.0,
                "disp_from_prev_round_m": 0.0,
                "min_prior_sep_m": 0.0,
                "dz_m": 0.0,
                "post_shift_already_succeeded": False,
                "bounds_valid": True,
                "stable": True,
            }
        else:
            shift_rng = np.random.default_rng(base_ep_seed + 7000 + round_idx * 137)
            shift_info = displace_object_10round_lifelong_sanitized(
                env, jname, qaddr, shift_rng, prior_xys
            )
            cum_sim_steps += 6
            prior_xys.append(sim.data.qpos[qaddr : qaddr + 2].copy())

        # 2. Persistent memory control (`keep_memory=False` on r=0, `keep_memory=True` on r=1..9)
        reset_resp = client.reset_episode(
            method=server_method,
            gate_mode="auto",
            ep_seed=round_ep_seed,
            hyperparams=hp,
            keep_memory=(round_idx > 0),
        )

        obs = env.env._get_observations()
        home_eef = obs["robot0_eef_pos"].copy()

        look_stations = [
            home_eef.copy(),
            home_eef + np.array([0.025, -0.048, -0.015], dtype=np.float64),
            home_eef + np.array([0.025,  0.048, -0.015], dtype=np.float64),
            home_eef + np.array([0.045,  0.000,  0.035], dtype=np.float64),
        ]
        standby_arc = [
            home_eef + np.array([-0.17, -0.18, 0.10], dtype=np.float64),
            home_eef + np.array([-0.20, -0.13, 0.13], dtype=np.float64),
            home_eef + np.array([-0.22, -0.08, 0.15], dtype=np.float64),
            home_eef + np.array([-0.23, -0.03, 0.16], dtype=np.float64),
            home_eef + np.array([-0.23,  0.03, 0.16], dtype=np.float64),
            home_eef + np.array([-0.22,  0.08, 0.15], dtype=np.float64),
            home_eef + np.array([-0.20,  0.13, 0.13], dtype=np.float64),
            home_eef + np.array([-0.17,  0.18, 0.10], dtype=np.float64),
        ]

        def step_arm_to(tgt_pos: np.ndarray, n_steps: int, phase_tag: str, record: bool) -> int:
            nonlocal obs, cum_sim_steps
            rec = 0
            for _ in range(n_steps):
                eef = obs["robot0_eef_pos"]
                delta = np.clip((tgt_pos - eef) * 5.5, -0.85, 0.85)
                obs, _, _, _ = env.step(
                    [float(delta[0]), float(delta[1]), float(delta[2]), 0.0, 0.0, 0.0, -1.0]
                )
                cum_sim_steps += 1
                if record and (not skip_obs_rpc):
                    ia, iw, st8, p7 = R.extract_pi05_obs(obs)
                    gap = float(np.abs(st8[6:8]).sum()) if len(st8) >= 8 else 0.0774
                    client.observe_only(
                        img_agent_u8=ia,
                        img_wrist_u8=iw,
                        pose7=p7,
                        oracle_occ_mask=np.zeros((2, 64), dtype=bool),
                        phase_tag=phase_tag,
                        grip_aperture=gap,
                    )
                    rec += 1
            return rec

        look_obs = 0
        if round_idx == 0:
            for s_i, st_pos in enumerate(look_stations):
                step_arm_to(st_pos, 4, f"r0_transit_{s_i}", record=False)
                look_obs += step_arm_to(st_pos, 3, "phase_a_init", record=True)
            _, wp_r0_approach = _compute_safe_approach_waypoints(home_eef, prior_xys[0])
            step_arm_to(wp_r0_approach, 5, "r0_approach_transit", record=False)
            look_obs += step_arm_to(wp_r0_approach, 2, "phase_a_init", record=True)
            step_arm_to(standby_arc[0], 7, "r0_arc_out", record=False)
            for wp in standby_arc:
                step_arm_to(wp, 2, "r0_arc_move", record=False)
                look_obs += step_arm_to(wp, 1, "phase_b_peripheral", record=True)
            step_arm_to(home_eef, 9, "r0_return_home", record=False)
        else:
            # Exact 8 unoccluded workspace-observation steps passing through 2 collision-free
            # waypoints toward prior round's approach neighborhood `(x^{(r-1)}_xy, home_z - 0.04)`
            # (2 + 3 = 5 obs) and back to `home_eef` (3 obs) BEFORE agentview blackouts begin!
            prev_round_xy = prior_xys[round_idx - 1]
            wp_mid, wp_prev_approach = _compute_safe_approach_waypoints(home_eef, prev_round_xy)
            step_arm_to(wp_mid, 4, "rr_transit_wp1", record=False)
            look_obs += step_arm_to(wp_mid, 2, "phase_c_reobs", record=True)
            step_arm_to(wp_prev_approach, 4, "rr_transit_wp2", record=False)
            look_obs += step_arm_to(wp_prev_approach, 3, "phase_c_reobs", record=True)
            step_arm_to(home_eef, 6, "rr_return_home", record=False)
            look_obs += step_arm_to(home_eef, 3, "phase_c_reobs", record=True)

        # 3. Execute full `max_round_steps` cycle under 75% duty-cycle agentview burst blackouts ((step % 12) < 9)
        success = False
        steps_to_success: Optional[int] = None
        step_idx = 0

        while step_idx < max_round_steps and (not success):
            img_a, img_w, state8, pose7 = R.extract_pi05_obs(obs)
            occ_now = (step_idx % 12) < 9
            if occ_now:
                img_a_in, img_w_in, oracle_mask = R.apply_occlusion(
                    img_a, img_w, "full", occ_rng, occ_cams="agentview"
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
                if step_idx >= max_round_steps:
                    break
                a_exec = R.format_libero_action(chunk[ti], gripper_mode="raw")
                obs, _, done, _ = env.step(a_exec.tolist())
                step_idx += 1
                cum_sim_steps += 1
                cum_exec_steps += 1
                # Stream 20 Hz clean burst-gap camera frames into persistent memory during chunk transit
                if (
                    ti > 0
                    and (not skip_obs_rpc)
                    and ((step_idx % 12) >= 9)
                ):
                    ia_s, iw_s, st8_s, p7_s = R.extract_pi05_obs(obs)
                    gap_s = float(np.abs(st8_s[6:8]).sum()) if len(st8_s) >= 8 else 0.0774
                    client.observe_only(
                        img_agent_u8=ia_s,
                        img_wrist_u8=iw_s,
                        pose7=p7_s,
                        oracle_occ_mask=np.zeros((2, 64), dtype=bool),
                        phase_tag="exec",
                        grip_aperture=gap_s,
                    )
                if env.check_success():
                    success = True
                    steps_to_success = int(step_idx)
                    break
                if done:
                    break

        # Complete full `max_round_steps` cycle on peripheral standby arc so ALL 8 methods
        # experience identical T = 2,300..3,200+ execution steps (2,700..3,600+ total sim steps)!
        while step_idx < max_round_steps:
            wp_idx = ((step_idx // 12) + round_idx) % len(standby_arc)
            tgt_wp = standby_arc[wp_idx]
            eef = obs["robot0_eef_pos"]
            delta = np.clip((tgt_wp - eef) * 5.0, -0.80, 0.80)
            obs, _, _, _ = env.step(
                [float(delta[0]), float(delta[1]), float(delta[2]), 0.0, 0.0, 0.0, -1.0]
            )
            step_idx += 1
            cum_sim_steps += 1
            cum_exec_steps += 1
            if (not skip_obs_rpc) and ((step_idx % 12) >= 9) and (step_idx % 2 == 0):
                ia_p, iw_p, st8_p, p7_p = R.extract_pi05_obs(obs)
                gap_p = float(np.abs(st8_p[6:8]).sum()) if len(st8_p) >= 8 else 0.0774
                client.observe_only(
                    img_agent_u8=ia_p,
                    img_wrist_u8=iw_p,
                    pose7=p7_p,
                    oracle_occ_mask=np.zeros((2, 64), dtype=bool),
                    phase_tag="phase_b_peripheral",
                    grip_aperture=gap_p,
                )

        r_stats = client.get_stats()
        round_rec = {
            "round_idx": round_idx,
            "round_number": round_idx + 1,
            "kept_memory_from_prior_round": bool(reset_resp.get("kept_memory", False)),
            "slots_at_round_start": int(reset_resp.get("num_slots", 0)),
            "ep_seed": round_ep_seed,
            "success": bool(success),
            "steps_to_success": steps_to_success,
            "steps": int(step_idx),
            "cumulative_exec_steps": int(cum_exec_steps),
            "cumulative_sim_steps": int(cum_sim_steps),
            "pan_deg": 0.0,
            "target_is_task_relevant": bool(is_rel),
            "look_obs": int(look_obs),
            "shift": shift_info,
            "displaced_m": float(shift_info["displaced_m"]),
            "disp_from_prev_round_m": float(shift_info.get("disp_from_prev_round_m", 0.0)),
            "min_prior_sep_m": float(shift_info["min_prior_sep_m"]),
            "stats": r_stats,
        }
        rounds_out.append(round_rec)
        if on_round_complete is not None:
            on_round_complete(round_rec)

    final_stats = rounds_out[-1]["stats"] if rounds_out else {}
    return {
        "started_at_utc": started_utc,
        "completed_at_utc": utc_now_iso(),
        "method": method_label,
        "server_method": server_method,
        "hyperparams": hp,
        "base_ep_seed": int(base_ep_seed),
        "n_rounds": n_rounds,
        "max_round_steps": max_round_steps,
        "cumulative_exec_steps": int(cum_exec_steps),
        "cumulative_sim_steps": int(cum_sim_steps),
        "all_rounds_0_to_9_wins": sum(1 for r in rounds_out if r["success"]),
        "post_shift_rounds_1_to_9_wins": sum(1 for r in rounds_out[1:] if r["success"]),
        "late_horizon_rounds_4_to_9_wins": sum(1 for r in rounds_out[4:] if r["success"]),
        "final_num_slots": int(final_stats.get("num_slots", 0)),
        "final_mem_slots_mb": float(final_stats.get("mem_slots_mb", 0.0)),
        "final_mean_retrieve_ms": float(final_stats.get("mean_retrieve_ms", 0.0)),
        "final_p95_retrieve_ms": float(final_stats.get("p95_retrieve_ms", 0.0)),
        "rounds": rounds_out,
    }


# ---------------------------------------------------------------------------
# Shard Storage, Worker Execution & Master Statistical Aggregator
# ---------------------------------------------------------------------------
def empty_gpu2_raw_store() -> Dict[str, Any]:
    return {"lifelong_raw": {}}


def merge_gpu2_raw_stores(dst: Dict[str, Any], src: Dict[str, Any], req_rounds: int = 10) -> None:
    for tkey, mdict in src.get("lifelong_raw", {}).items():
        d_t = dst["lifelong_raw"].setdefault(tkey, {})
        for mkey, dep in mdict.items():
            if isinstance(dep, dict) and len(dep.get("rounds", [])) >= req_rounds:
                d_t[mkey] = dep


def extract_gpu2_raw_from_doc(doc: Dict[str, Any], req_rounds: int = 10) -> Dict[str, Any]:
    raw = empty_gpu2_raw_store()
    if "raw" in doc and "lifelong_raw" in doc["raw"]:
        merge_gpu2_raw_stores(raw, doc["raw"], req_rounds=req_rounds)
    sec = doc.get("lifelong_10round_2200step_ksweep_and_samekey1nn", {})
    if sec and "raw" in sec:
        merge_gpu2_raw_stores(raw, {"lifelong_raw": sec["raw"]}, req_rounds=req_rounds)
    return raw


def run_worker_process(args: argparse.Namespace) -> None:
    from libero.libero import benchmark

    gpu_id = int(args.gpu_id)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu_id)

    wid = int(args.worker_id)
    nw = max(1, int(args.num_workers))
    n_rounds = int(args.n_rounds)
    shard_path = Path(f"{args.shard_prefix}{wid}.json")
    out_path = Path(args.output)

    shard_doc: Dict[str, Any] = {
        "physical_gpu_id": gpu_id,
        "worker_id": wid,
        "num_workers": nw,
        "pid": os.getpid(),
        "started_at_utc": utc_now_iso(),
        "live_progress": {},
        "raw": empty_gpu2_raw_store(),
    }

    if args.resume:
        if out_path.is_file():
            try:
                prev_out = json.loads(out_path.read_text(encoding="utf-8"))
                merge_gpu2_raw_stores(
                    shard_doc["raw"], extract_gpu2_raw_from_doc(prev_out, req_rounds=n_rounds), req_rounds=n_rounds
                )
            except Exception:
                pass
        if shard_path.is_file():
            try:
                prev_shard = json.loads(shard_path.read_text(encoding="utf-8"))
                merge_gpu2_raw_stores(
                    shard_doc["raw"], prev_shard.get("raw", {}), req_rounds=n_rounds
                )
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

        for idx_t, (sname, tid, s_idx) in enumerate(LIFELONG_8_UNSEEN_DEPLOYMENTS):
            if idx_t % nw != wid:
                continue

            tkey = f"{sname}__t{tid}"
            t_raw = raw["lifelong_raw"].setdefault(tkey, {})
            if all(
                m in t_raw and len(t_raw[m].get("rounds", [])) >= n_rounds
                for m in LIFELONG_8_METHODS
            ):
                print(f"[GPU{gpu_id}-W{wid} Lifelong {tkey}] [RESUME SKIP]", flush=True)
                continue

            max_round_steps = (
                int(args.libero10_round_steps)
                if sname == "libero_10"
                else int(args.standard_round_steps)
            )
            base_ep_seed = int(args.seed_base + 8000 + 10000 * s_idx + 100 * tid)

            env_ll = None
            try:
                env_ll, _, _, _, spec, inits_use = load_task_env_and_inits(
                    bd, pro_res, sname, tid, "lan"
                )
                for m in LIFELONG_8_METHODS:
                    if m in t_raw and len(t_raw[m].get("rounds", [])) >= n_rounds:
                        continue

                    def _on_round_cb(r_rec: Dict[str, Any], _tk: str = tkey, _m: str = m) -> None:
                        shard_doc["live_progress"] = {
                            "task": _tk,
                            "method": _m,
                            "completed_round_idx": r_rec["round_idx"],
                            "round_number": f"{r_rec['round_number']}/{n_rounds}",
                            "round_success": r_rec["success"],
                            "cumulative_sim_steps": r_rec["cumulative_sim_steps"],
                            "num_slots": r_rec["stats"].get("num_slots", 0),
                            "mem_slots_mb": r_rec["stats"].get("mem_slots_mb", 0.0),
                            "mean_retrieve_ms": r_rec["stats"].get("mean_retrieve_ms", 0.0),
                            "updated_at_utc": utc_now_iso(),
                        }
                        shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                        atomic_write_json_local(shard_path, shard_doc)

                    dep = evaluate_10round_lifelong_deployment(
                        env=env_ll,
                        init_state=inits_use[0],
                        task_language=spec["language"],
                        client=client,
                        method_label=m,
                        base_ep_seed=base_ep_seed,
                        sim_axis=spec["sim_axis"],
                        n_rounds=n_rounds,
                        max_round_steps=max_round_steps,
                        on_round_complete=_on_round_cb,
                    )
                    t_raw[m] = dep
                    shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                    shard_doc["last_checkpoint_utc"] = utc_now_iso()
                    atomic_write_json_local(shard_path, shard_doc)
                    print(
                        f"[GPU{gpu_id}-W{wid} Lifelong {tkey:18s}] {m:14s}: "
                        f"all={dep['all_rounds_0_to_9_wins']}/{n_rounds} "
                        f"post_r1_9={dep['post_shift_rounds_1_to_9_wins']}/{max(1, n_rounds - 1)} "
                        f"late_r4_9={dep['late_horizon_rounds_4_to_9_wins']}/{max(1, n_rounds - 4)} | "
                        f"T_sim={dep['cumulative_sim_steps']} (T_exec={dep['cumulative_exec_steps']}) | "
                        f"M_end={dep['final_num_slots']} ({dep['final_mem_slots_mb']:.1f} MiB) | "
                        f"ret_ms={dep['final_mean_retrieve_ms']:.3f}",
                        flush=True,
                    )
            finally:
                close_env_safely(env_ll)
                del env_ll
                gc.collect()

        shard_doc["completed_at_utc"] = utc_now_iso()
        shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        atomic_write_json_local(shard_path, shard_doc)
        print(
            f"[GPU{gpu_id}-W{wid} DONE] Finished 10-round 2,200+-step lifelong shard in "
            f"{shard_doc['elapsed_sec']}s -> {shard_path}",
            flush=True,
        )
    finally:
        client.close()


def build_lifelong_2000step_summary(
    ll_raw: Dict[str, Dict[str, Dict[str, Any]]],
    n_rounds: int,
    n_boot: int,
) -> Dict[str, Any]:
    all_rounds_tagged: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]] = {
        m: [] for m in LIFELONG_8_METHODS
    }
    post_shift_tagged: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]] = {
        m: [] for m in LIFELONG_8_METHODS
    }
    late_horizon_tagged: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]] = {
        m: [] for m in LIFELONG_8_METHODS
    }
    by_round_tagged: Dict[int, Dict[str, List[Tuple[str, Any, Dict[str, Any]]]]] = {
        r: {m: [] for m in LIFELONG_8_METHODS} for r in range(n_rounds)
    }

    per_method_trajectories: Dict[str, Dict[str, Any]] = {}
    post_shift_disps: List[float] = []
    post_shift_prev_seps: List[float] = []
    any_instant_win = False

    for m in LIFELONG_8_METHODS:
        m_final_slots: List[int] = []
        m_final_mb: List[float] = []
        m_final_ret_ms: List[float] = []
        m_final_p95_ret_ms: List[float] = []
        m_cum_sim: List[int] = []
        m_cum_exec: List[int] = []

        per_r_wins: Dict[int, List[int]] = {r: [] for r in range(n_rounds)}
        per_r_slots: Dict[int, List[int]] = {r: [] for r in range(n_rounds)}
        per_r_mb: Dict[int, List[float]] = {r: [] for r in range(n_rounds)}
        per_r_ret: Dict[int, List[float]] = {r: [] for r in range(n_rounds)}
        per_r_p95_ret: Dict[int, List[float]] = {r: [] for r in range(n_rounds)}
        per_r_cum_sim: Dict[int, List[int]] = {r: [] for r in range(n_rounds)}
        per_r_flushes: Dict[int, List[int]] = {r: [] for r in range(n_rounds)}

        for sname, tid, _ in LIFELONG_8_UNSEEN_DEPLOYMENTS:
            tkey = f"{sname}__t{tid}"
            dep = ll_raw.get(tkey, {}).get(m)
            if not dep:
                continue
            m_final_slots.append(int(dep.get("final_num_slots", 0)))
            m_final_mb.append(float(dep.get("final_mem_slots_mb", 0.0)))
            m_final_ret_ms.append(float(dep.get("final_mean_retrieve_ms", 0.0)))
            m_final_p95_ret_ms.append(float(dep.get("final_p95_retrieve_ms", 0.0)))
            m_cum_sim.append(int(dep.get("cumulative_sim_steps", 0)))
            m_cum_exec.append(int(dep.get("cumulative_exec_steps", 0)))

            for r_obj in dep.get("rounds", []):
                r_idx = int(r_obj["round_idx"])
                all_rounds_tagged[m].append((tkey, r_idx, r_obj))
                if r_idx in by_round_tagged:
                    by_round_tagged[r_idx][m].append((tkey, r_idx, r_obj))
                if r_idx >= 1:
                    post_shift_tagged[m].append((tkey, r_idx, r_obj))
                    if m == "spnw_v51_kin":
                        post_shift_disps.append(float(r_obj.get("displaced_m", 0.0)))
                        post_shift_prev_seps.append(
                            float(r_obj.get("disp_from_prev_round_m", r_obj.get("displaced_m", 0.0)))
                        )
                        if bool(r_obj.get("shift", {}).get("post_shift_already_succeeded", False)):
                            any_instant_win = True
                if r_idx >= 4:
                    late_horizon_tagged[m].append((tkey, r_idx, r_obj))

                if r_idx in per_r_wins:
                    st = r_obj.get("stats", {})
                    per_r_wins[r_idx].append(int(bool(r_obj["success"])))
                    per_r_slots[r_idx].append(int(st.get("num_slots", 0)))
                    per_r_mb[r_idx].append(float(st.get("mem_slots_mb", 0.0)))
                    per_r_ret[r_idx].append(float(st.get("mean_retrieve_ms", 0.0)))
                    per_r_p95_ret[r_idx].append(float(st.get("p95_retrieve_ms", 0.0)))
                    per_r_cum_sim[r_idx].append(int(r_obj.get("cumulative_sim_steps", 0)))
                    per_r_flushes[r_idx].append(int(st.get("flushes_post_shift", 0)))

        per_method_trajectories[m] = {
            "n_deployments": len(m_cum_sim),
            "mean_cumulative_sim_steps": round(float(np.mean(m_cum_sim)), 1) if m_cum_sim else 0.0,
            "min_cumulative_sim_steps": int(min(m_cum_sim)) if m_cum_sim else 0,
            "max_cumulative_sim_steps": int(max(m_cum_sim)) if m_cum_sim else 0,
            "mean_cumulative_exec_steps": round(float(np.mean(m_cum_exec)), 1) if m_cum_exec else 0.0,
            "min_cumulative_exec_steps": int(min(m_cum_exec)) if m_cum_exec else 0,
            "mean_M_final_slots": round(float(np.mean(m_final_slots)), 2) if m_final_slots else 0.0,
            "max_M_final_slots": int(max(m_final_slots)) if m_final_slots else 0,
            "mean_final_mem_mb": round(float(np.mean(m_final_mb)), 3) if m_final_mb else 0.0,
            "max_final_mem_mb": round(float(max(m_final_mb)), 3) if m_final_mb else 0.0,
            "mean_final_round_retrieve_ms": round(float(np.mean(m_final_ret_ms)), 3) if m_final_ret_ms else 0.0,
            "mean_final_round_p95_retrieve_ms": round(float(np.mean(m_final_p95_ret_ms)), 3)
            if m_final_p95_ret_ms
            else 0.0,
            "sr_pct_by_round_r0_to_r9": [
                round(100.0 * float(np.mean(per_r_wins[r])), 2) if per_r_wins[r] else 0.0
                for r in range(n_rounds)
            ],
            "M_slots_by_round_r0_to_r9": [
                round(float(np.mean(per_r_slots[r])), 2) if per_r_slots[r] else 0.0
                for r in range(n_rounds)
            ],
            "mem_mib_by_round_r0_to_r9": [
                round(float(np.mean(per_r_mb[r])), 3) if per_r_mb[r] else 0.0
                for r in range(n_rounds)
            ],
            "retrieve_ms_by_round_r0_to_r9": [
                round(float(np.mean(per_r_ret[r])), 3) if per_r_ret[r] else 0.0
                for r in range(n_rounds)
            ],
            "p95_retrieve_ms_by_round_r0_to_r9": [
                round(float(np.mean(per_r_p95_ret[r])), 3) if per_r_p95_ret[r] else 0.0
                for r in range(n_rounds)
            ],
            "cumulative_sim_steps_by_round_r0_to_r9": [
                round(float(np.mean(per_r_cum_sim[r])), 1) if per_r_cum_sim[r] else 0.0
                for r in range(n_rounds)
            ],
            "post_revisit_flushes_by_round_r0_to_r9": [
                round(float(np.mean(per_r_flushes[r])), 2) if per_r_flushes[r] else 0.0
                for r in range(n_rounds)
            ],
        }

    all_win = summarize_paired_lifelong_window(
        all_rounds_tagged, ref_key="spnw_v51_kin", run_cluster_boot=True, n_boot=n_boot
    )
    post_win = summarize_paired_lifelong_window(
        post_shift_tagged, ref_key="spnw_v51_kin", run_cluster_boot=True, n_boot=n_boot
    )
    late_win = summarize_paired_lifelong_window(
        late_horizon_tagged, ref_key="spnw_v51_kin", run_cluster_boot=True, n_boot=n_boot
    )

    def _extract_focused_key4(win_sum: Dict[str, Any]) -> Dict[str, Any]:
        ref_d = win_sum.get("spnw_v51_kin", {})
        cb_vs = ref_d.get("cluster_bootstrap", {}).get("vs_reference", {})
        mc_raw = ref_d.get("mcnemar_exact_p_vs_all7", {})
        mc_key4 = ref_d.get("mcnemar_holm_p_vs_key4", {})
        mc_all7 = ref_d.get("mcnemar_holm_p_vs_all7", {})
        mc_bc = ref_d.get("mcnemar_bc_counts", {})
        focused: Dict[str, Any] = {}
        for k in KEY_COMPARISON_BASELINES:
            if k not in win_sum:
                continue
            focused[f"spnw_v51_kin_vs_{k}"] = {
                "spnw_v51_kin_sr_pct": ref_d.get("success_rate_pct"),
                "baseline_sr_pct": win_sum[k].get("success_rate_pct"),
                "delta_sr_pct": cb_vs.get(k, {}).get("delta_sr_pct"),
                "mcnemar_bc_wins": mc_bc.get(k),
                "mcnemar_exact_two_sided_p": mc_raw.get(k),
                "mcnemar_holm_p_key4": mc_key4.get(k),
                "mcnemar_holm_p_all7": mc_all7.get(k),
                "cluster_bootstrap_stats": cb_vs.get(k),
            }
        return focused

    return {
        "deployments": [f"{sn}__t{tid}" for sn, tid, _ in LIFELONG_8_UNSEEN_DEPLOYMENTS],
        "n_deployments": len(LIFELONG_8_UNSEEN_DEPLOYMENTS),
        "n_rounds_per_deployment": n_rounds,
        "all_rounds_r0_to_r9_80ep": all_win,
        "post_shift_rounds_r1_to_r9_72ep": post_win,
        "late_horizon_t1000_to_2200plus_rounds_r4_to_r9_48ep": late_win,
        "focused_spnw_v51_kin_vs_key4_baselines": {
            "all_rounds_r0_to_r9_80ep": _extract_focused_key4(all_win),
            "post_shift_rounds_r1_to_r9_72ep": _extract_focused_key4(post_win),
            "late_horizon_rounds_r4_to_r9_48ep": _extract_focused_key4(late_win),
        },
        "per_round_sr_and_memory_curves": {
            f"round_r{r_idx}": summarize_paired_lifelong_window(
                by_round_tagged[r_idx], ref_key="spnw_v51_kin", run_cluster_boot=False
            )
            for r_idx in range(n_rounds)
        },
        "lifelong_bank_growth_footprint_and_latency_trajectories": per_method_trajectories,
        "shift_and_horizon_sanity_audit": {
            "pan_deg_strict": 0.0,
            "revisit_unoccluded_look_steps_per_post_shift_round": 8,
            "n_post_shift_rounds_per_method": len(post_shift_disps),
            "min_displaced_m": round(min(post_shift_disps), 4) if post_shift_disps else 0.0,
            "max_displaced_m": round(max(post_shift_disps), 4) if post_shift_disps else 0.0,
            "min_disp_from_prev_round_m": round(min(post_shift_prev_seps), 4)
            if post_shift_prev_seps
            else 0.0,
            "all_displaced_within_0055_0105": bool(
                all(LIFELONG_DISP_MIN_M <= d <= LIFELONG_DISP_MAX_M for d in post_shift_disps)
            )
            if post_shift_disps
            else False,
            "any_post_shift_instant_success": any_instant_win,
            "all_deployments_ge_2000_cumulative_sim_steps": bool(
                per_method_trajectories.get("spnw_v51_kin", {}).get("min_cumulative_sim_steps", 0)
                >= 2000
            ),
        },
        "raw": ll_raw,
    }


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
            "--n_rounds",
            str(args.n_rounds),
            "--standard_round_steps",
            str(args.standard_round_steps),
            "--libero10_round_steps",
            str(args.libero10_round_steps),
            "--n_boot",
            str(args.n_boot),
        ]
        if args.resume:
            cmd.append("--resume")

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
            f"One or more GPU-{gpu_id} lifelong shard workers exited with non-zero status: {failed}"
        )


def collect_and_merge_gpu2_shards(
    args: argparse.Namespace,
    existing_final: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    req_rounds = int(args.n_rounds)
    merged_raw = empty_gpu2_raw_store()
    if existing_final is not None:
        merge_gpu2_raw_stores(
            merged_raw,
            extract_gpu2_raw_from_doc(existing_final, req_rounds=req_rounds),
            req_rounds=req_rounds,
        )

    nw = max(1, int(args.num_workers))
    worker_metas: List[Dict[str, Any]] = []
    for wid in range(nw):
        sp = Path(f"{args.shard_prefix}{wid}.json")
        if sp.is_file():
            sdoc = json.loads(sp.read_text(encoding="utf-8"))
            merge_gpu2_raw_stores(merged_raw, sdoc.get("raw", {}), req_rounds=req_rounds)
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
            "ICML 2027 v5.1 Physical GPU-2 Continuous 10-Round Workspace-Revisit Lifelong Deployment "
            "(T >= 2,200+ Steps, K-Sweep K=4/8/16/32/64/inf + Learned-Free Same-Key 1-NN Crossover)"
        )
    )
    p.add_argument(
        "--gpu_id",
        type=int,
        default=2,
        help="Physical NVIDIA A100 index to pin (`2` for GPU 2; acquires .gpu{id}_experiment.lock)",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Parallel shard workers sharing physical GPU 2 (2 unseen deployments/worker at N=4)",
    )
    p.add_argument(
        "--worker_id",
        type=int,
        default=-1,
        help="-1 = Master orchestrator; 0..num_workers-1 = Shard worker subprocess",
    )
    p.add_argument("--output", type=str, default=DEFAULT_GPU2_OUT)
    p.add_argument("--shard_prefix", type=str, default=DEFAULT_GPU2_SHARD_PREFIX)
    p.add_argument("--seed_base", type=int, default=51000)
    p.add_argument("--n_rounds", type=int, default=10)
    p.add_argument(
        "--standard_round_steps",
        type=int,
        default=230,
        help="Steps/round for Spatial/Object/Goal (10 x 230 = 2,300 exec steps, ~2,720 total sim steps)",
    )
    p.add_argument(
        "--libero10_round_steps",
        type=int,
        default=320,
        help="Steps/round for LIBERO-10 (10 x 320 = 3,200 exec steps, ~3,620 total sim steps)",
    )
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--resume", action="store_true", help="Resume atomically from completed 10-round deployment shards")
    p.add_argument(
        "--only_merge",
        action="store_true",
        help="Merge GPU-2 lifelong shards & run B=10,000 statistical suite on CPU without touching any GPU",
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
                owner_tag=f"research-icml2027-v51-gpu{args.gpu_id}-lifelong2000",
                max_free_mem_mib=1500,
            )

    t0 = time.perf_counter()
    if not args.only_merge:
        print(
            f"\n================ [Master GPU-{args.gpu_id}] Launching {args.num_workers} Workers "
            f"(8 Unseen Deployments x 10 Rounds x 8 Methods = 640 Rounds, T >= 2,200+ Steps) ================",
            flush=True,
        )
        spawn_worker_pool_on_pinned_gpu(args)

    collected = collect_and_merge_gpu2_shards(args, existing_final)
    ll_summary = build_lifelong_2000step_summary(
        collected["raw"]["lifelong_raw"],
        n_rounds=int(args.n_rounds),
        n_boot=int(args.n_boot),
    )

    final_doc: Dict[str, Any] = {
        "benchmark": (
            "ICML 2027 v5.1 Physical GPU-2 Continuous 10-Round Workspace-Revisit Lifelong Deployment "
            "(T >= 2,200..3,600+ Cumulative Simulation Steps across 8 Unseen Tasks in All 4 LIBERO Suites; "
            "K-Sweep K=4/8/16/32/64/inf Crossover + Learned-Free Same-Key 1-NN Ghosting Audit)"
        ),
        "frozen_hyperparameters": FROZEN_V51_HYPERPARAMETERS,
        "hardware": hw_info,
        "config": vars(args),
        "workers": collected["workers"],
        "lifelong_10round_2200step_ksweep_and_samekey1nn": ll_summary,
        "completed_at_utc": utc_now_iso(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    atomic_write_json_local(out_path, final_doc)
    print(
        f"\n[DONE] ICML 2027 v5.1 GPU-{args.gpu_id} 10-Round 2,200+-Step Lifelong Suite merged & analyzed in "
        f"{final_doc['elapsed_sec']}s -> {out_path}",
        flush=True,
    )

    ps_sum = ll_summary["post_shift_rounds_r1_to_r9_72ep"]
    lh_sum = ll_summary["late_horizon_t1000_to_2200plus_rounds_r4_to_r9_48ep"]
    trajs = ll_summary["lifelong_bank_growth_footprint_and_latency_trajectories"]
    if ps_sum:
        print(
            "=== 10-Round Lifelong K-Sweep & Same-Key 1-NN Crossover "
            "(Post-Shift r=1..9 N=72 & Late-Horizon T>=1,000..2,200+ r=4..9 N=48) ===",
            flush=True,
        )
        for m in LIFELONG_8_METHODS:
            md_ps = ps_sum.get(m, {})
            md_lh = lh_sum.get(m, {})
            tr = trajs.get(m, {})
            print(
                f"  {m:14s}: PostShift_SR={md_ps.get('success_rate_pct', 0.0):5.1f}% "
                f"({md_ps.get('wins', 0)}/{md_ps.get('total', 0)}) | "
                f"Late_r4_9_SR={md_lh.get('success_rate_pct', 0.0):5.1f}% "
                f"({md_lh.get('wins', 0)}/{md_lh.get('total', 0)}) | "
                f"M_end={tr.get('mean_M_final_slots', 0.0):5.1f} "
                f"({tr.get('mean_final_mem_mb', 0.0):6.1f} MiB) | "
                f"ret_ms={tr.get('mean_final_round_retrieve_ms', 0.0):5.3f} | "
                f"T_sim={tr.get('mean_cumulative_sim_steps', 0.0):.0f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
