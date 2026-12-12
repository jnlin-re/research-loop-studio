#!/usr/bin/env python3
"""
ICML 2027 Track 1 — v5.1 Definitive Acceptance-Closure Suite (Single A100 GPU 0, Multi-Worker)
==============================================================================================
Demolishes ALL remaining Round-2 Senior AC objections on Paper 1 (`SP-NW-Kin v5.1-ICML`)
under strict single-A100 `GPU 0` quota locking (`research-icml2027-v51-definitive`, 3 parallel
workers sharing `GPU 0` at ~29.8 / 80 GiB VRAM while `GPUs 1, 2, 3` remain 100% idle at 4 MiB):

  0. Stage 0 — Strict Chronological Tuning-Split Verification & Parameter Freeze:
     Evaluates `spnw_v50_kin` vs `spnw_v51_kin` (zero-new-hyperparameter Mack & Rosenblatt 1979
     k-NN variable bandwidth) on `Tasks 0, 1` of `Spatial` & `Object` (`2` seeds = `8` paired
     episodes, `16` rollouts), stamps `tuning_frozen_timestamp_utc` and commits frozen parameters
     to disk BEFORE any unseen test task (`Tasks 3..7`) is touched!

  1. Block 1 — High-Power Held-Out Unseen Generalization (`20` Unseen Task Clusters: `Tasks 3..7`
     across ALL 4 suites `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` x `3`
     paired seeds = `N = 60` paired episodes/method = `360` rollouts) + `20` Unoccluded Clean
     Conformal FPR & Lag-1 Exchangeability Audit Rollouts (`380` total rollouts):
       - Native official `SUITE_MAX_STEPS` (`220, 280, 300, 460` — zero truncation!)
       - Canonical stationary-camera (`pan_deg = 0.0` strictly) sanitized `PRO-DynRevisit`
         (16 clean pre-shift obs -> 1 sanitized collision-free tabletop shift `0.045 <= d <= 0.105`
         with `not env.check_success()` -> 4 clean post-shift re-obs -> 16-step collision-free
         arm-only peripheral excursion at `pan_deg = 0.0` -> `66.7%` duty-cycle `(step % 12) < 8`
         agentview burst blackouts).
       - 6 methods head-to-head: `no_mem`, `wrist_only_mask`, `per_block_hold`, `fifo16_tight`,
         `worldmem_kin` (K=inf), `spnw_v51_kin` (Ours, K=16, 32 MiB).
       - Plus 20 clean rollouts (`1` per unseen task) auditing empirical per-suite `clean_fpr`
         and lag-1 temporal autocorrelation of clean conformal residuals (`lag1_autocorr`).

  2. Block 2 — Continuous Multi-Round Lifelong Deployment K-Sweep Crossover (`T >= 1,100`
     Cumulative Steps, `6` Unseen Task-Seeds x `5` Consecutive Persistent-Memory Rounds =
     `N = 30` Paired Rounds/Method = `210` Rounds):
       - Persistent episodic memory across Rounds 1..5 (`keep_memory=True`), distinct sanitized
         shifts (`0.050 <= d <= 0.105` from center & `>= 0.045 m` from all prior rounds), `4`
         unoccluded look steps, and `75%` duty-cycle `(step % 12) < 9` blackouts over `230`
         steps/round (`T >= 1,150+` cumulative simulation steps).
       - 7 methods: `no_mem`, `spnw_v51_k4`, `spnw_v51_k8`, `spnw_v51_kin` (K=16),
         `spnw_v51_k32`, `spnw_v51_k64`, `worldmem_kin` (K=inf).

  3. Block 3 — Higher-Power Fixed-Camera 3-Modality Conformal Auto-Gate Audit (`12` Unseen Tasks
     `Tasks 3, 4, 5` across all 4 suites x `3` Modalities `partial`, `textured`, `glare` =
     `N = 36` Paired Episodes/Gate = `108` Rollouts):
       - Compares `spnw_v49_kin@auto`, `spnw_v51_kin@oracle`, and `spnw_v51_kin@auto`.

  4. Block 4 — Re-Confirmed One-at-a-Time Sensitivity Audit (`spnw_v51_kin` across `sigma_loc`,
     `lambda_g`, `top_k`, `conformal_alpha` on `4` Unseen Tasks across all 4 suites x `2` seeds
     = `N = 8` paired episodes/point = `80` Rollouts) + Saved 1,260-Rollout Cluster Bootstrap.
"""
from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, "/home/linjunnuo/research/LIBERO-PRO")
sys.path.insert(0, str(THIS_DIR))

import numpy as np

# ---------------------------------------------------------------------------
# Paths, Frozen Hyperparameters & Canonical Unseen Task Splits
# ---------------------------------------------------------------------------
DEFAULT_DEFINITIVE_OUT = "/home/linjunnuo/research/outputs/a100_icml2027_v51_definitive.json"
DEFAULT_SHARD_PREFIX = "/home/linjunnuo/research/outputs/a100_icml2027_v51_shard"

MAIN_BENCHMARK_CANDIDATES: Tuple[str, ...] = (
    "/home/linjunnuo/research/outputs/a100_libero_pro_pi05_round4b_v47_4suite.json",
    "/home/linjunnuo/research/outputs/a100_libero_pro_pi05_spnw_v46.json",
    str(
        REPO_ROOT
        / "workspaces"
        / "icml2027-streaming-wam-inference"
        / "traces"
        / "a100_libero_pro_pi05_round4b_v47_4suite.json"
    ),
)

# Official native max episode lengths (CRITICAL FIX over v5.0 240-step LIBERO-10 truncation!)
V51_SUITE_MAX_STEPS: Dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 460,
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

# Stage 0: Tuning-Split Tasks (Tasks 0, 1 on Spatial & Object — strictly disjoint from Tasks 3..7!)
STAGE0_TUNING_TASKS: Tuple[Tuple[str, int, int], ...] = (
    ("libero_spatial", 0, 0),
    ("libero_object", 0, 1),
    ("libero_spatial", 1, 0),
    ("libero_object", 1, 1),
)
STAGE0_METHODS: Tuple[str, ...] = ("spnw_v50_kin", "spnw_v51_kin")

# Block 1: 20 Held-Out Unseen Task Clusters (Tasks 3, 4, 5, 6, 7 across ALL 4 suites)
# Interleaved by suite so `idx % 3` balances LIBERO-10 and all suites evenly across 3 workers.
BLOCK1_UNSEEN_20_TASKS: Tuple[Tuple[str, int, int], ...] = (
    ("libero_spatial", 3, 0),
    ("libero_object", 3, 1),
    ("libero_goal", 3, 2),
    ("libero_10", 3, 3),
    ("libero_spatial", 4, 0),
    ("libero_object", 4, 1),
    ("libero_goal", 4, 2),
    ("libero_10", 4, 3),
    ("libero_spatial", 5, 0),
    ("libero_object", 5, 1),
    ("libero_goal", 5, 2),
    ("libero_10", 5, 3),
    ("libero_spatial", 6, 0),
    ("libero_object", 6, 1),
    ("libero_goal", 6, 2),
    ("libero_10", 6, 3),
    ("libero_spatial", 7, 0),
    ("libero_object", 7, 1),
    ("libero_goal", 7, 2),
    ("libero_10", 7, 3),
)
BLOCK1_METHODS: Tuple[str, ...] = (
    "no_mem",
    "wrist_only_mask",
    "per_block_hold",
    "fifo16_tight",
    "worldmem_kin",
    "spnw_v51_kin",
)

# Block 2: 6 Held-Out Unseen Task-Seeds for 5-Round Continuous Lifelong Deployment (T >= 1,150 steps)
# Ordered so `idx % 3` assigns every worker exact 1 Spatial + 1 Object 5-round deployment.
BLOCK2_LIFELONG_6_TASKS: Tuple[Tuple[str, int, int], ...] = (
    ("libero_spatial", 3, 0),
    ("libero_object", 3, 1),
    ("libero_spatial", 4, 0),
    ("libero_object", 4, 1),
    ("libero_spatial", 5, 0),
    ("libero_object", 5, 1),
)
BLOCK2_METHODS: Tuple[str, ...] = (
    "no_mem",
    "spnw_v51_k4",
    "spnw_v51_k8",
    "spnw_v51_kin",
    "spnw_v51_k32",
    "spnw_v51_k64",
    "worldmem_kin",
)

# Block 3: 12 Held-Out Unseen Tasks (Tasks 3, 4, 5 across all 4 suites) x 3 Occlusion Modalities
# Ordered so `idx % 3` gives each of the 3 workers exact 4 tasks (1 Spatial, 1 Object, 1 Goal, 1 LIBERO-10).
BLOCK3_MODALITY_12_TASKS: Tuple[Tuple[str, int, int], ...] = (
    ("libero_spatial", 3, 0),
    ("libero_object", 3, 1),
    ("libero_goal", 3, 2),
    ("libero_10", 3, 3),
    ("libero_10", 4, 3),
    ("libero_10", 5, 3),
    ("libero_spatial", 4, 0),
    ("libero_object", 4, 1),
    ("libero_goal", 4, 2),
    ("libero_goal", 5, 2),
    ("libero_spatial", 5, 0),
    ("libero_object", 5, 1),
)
BLOCK3_MODALITIES: Tuple[str, ...] = ("partial", "textured", "glare")
BLOCK3_VARIANTS: Tuple[Tuple[str, str, str], ...] = (
    ("spnw_v49_kin@auto", "spnw_v49_kin", "auto"),
    ("spnw_v51_kin@oracle", "spnw_v51_kin", "oracle"),
    ("spnw_v51_kin@auto", "spnw_v51_kin", "auto"),
)

# Block 4: 4 Held-Out Unseen Tasks (T3 across all 4 suites) for One-at-a-Time Sensitivity Audit
# Sharded via `(idx + 2) % num_workers` so Worker 2 gets 2 tasks (balancing Block 1's 7/7/6 split -> 14/14/14!).
BLOCK4_SENSITIVITY_4_TASKS: Tuple[Tuple[str, int, int], ...] = (
    ("libero_goal", 3, 2),
    ("libero_object", 3, 1),
    ("libero_spatial", 3, 0),
    ("libero_10", 3, 3),
)

BLOCK4_UNIQUE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "default_s0.05_lg4.0_k3_a0.01": {
        "sigma_loc": 0.05,
        "lambda_g": 4.0,
        "top_k": 3,
        "conformal_alpha": 0.01,
    },
    "sigma_loc_0.03": {"sigma_loc": 0.03, "lambda_g": 4.0, "top_k": 3, "conformal_alpha": 0.01},
    "sigma_loc_0.08": {"sigma_loc": 0.08, "lambda_g": 4.0, "top_k": 3, "conformal_alpha": 0.01},
    "lambda_g_0.0": {"sigma_loc": 0.05, "lambda_g": 0.0, "top_k": 3, "conformal_alpha": 0.01},
    "lambda_g_2.0": {"sigma_loc": 0.05, "lambda_g": 2.0, "top_k": 3, "conformal_alpha": 0.01},
    "lambda_g_6.0": {"sigma_loc": 0.05, "lambda_g": 6.0, "top_k": 3, "conformal_alpha": 0.01},
    "top_k_1": {"sigma_loc": 0.05, "lambda_g": 4.0, "top_k": 1, "conformal_alpha": 0.01},
    "top_k_5": {"sigma_loc": 0.05, "lambda_g": 4.0, "top_k": 5, "conformal_alpha": 0.01},
    "conformal_alpha_0.005": {
        "sigma_loc": 0.05,
        "lambda_g": 4.0,
        "top_k": 3,
        "conformal_alpha": 0.005,
    },
    "conformal_alpha_0.05": {
        "sigma_loc": 0.05,
        "lambda_g": 4.0,
        "top_k": 3,
        "conformal_alpha": 0.05,
    },
}

DISP_MIN_M = 0.045
DISP_MAX_M = 0.105
LIFELONG_DISP_MIN_M = 0.050
LIFELONG_PRIOR_SEP_M = 0.045


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json_local(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Pure-Python Statistical Suite (B = 10,000 Cluster Bootstrap + Exact 2^20 Sign-Flip)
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


def exact_cluster_signflip_p(task_diffs: np.ndarray, max_exact_clusters: int = 20) -> float:
    """
    Exact two-sided paired Rademacher sign-flip permutation p-value at the independent
    TASK-CLUSTER level (`C` task-level mean differences, exact 2^C up to C=20 = 1,048,576!).
    """
    diffs = np.asarray(task_diffs, dtype=np.float64)
    c_num = int(diffs.shape[0])
    if c_num == 0:
        return 1.0
    obs_abs = abs(float(diffs.sum()))
    if obs_abs <= 1e-12:
        return 1.0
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
            exceed += int(np.sum(perm_abs >= (obs_abs - 1e-12)))
        return round(min(1.0, float(exceed) / float(total_perms)), 6)
    rng = np.random.default_rng(202705)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(50000, c_num))
    perm_abs = np.abs(signs @ diffs)
    pval = float((np.sum(perm_abs >= (obs_abs - 1e-12)) + 1.0) / 50001.0)
    return round(min(1.0, pval), 6)


def hierarchical_cluster_bootstrap(
    method_task_outcomes: Dict[str, Dict[str, List[Tuple[Any, bool]]]],
    ref_method: str,
    n_boot: int = 10000,
    seed: int = 202751,
) -> Dict[str, Any]:
    """
    Two-Stage Paired Task-Cluster Hierarchical Bootstrap (`B = 10,000` resamples) +
    Exact 2^C Independent Task-Cluster Sign-Flip Test + Holm-Bonferroni corrections.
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
        "task_clusters": valid_tasks,
        "per_method": per_method_report,
        "vs_reference": comparisons,
    }


def reanalyze_saved_1260_main_benchmark(
    candidate_paths: Sequence[str] = MAIN_BENCHMARK_CANDIDATES,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    chosen_path: Optional[Path] = None
    data: Optional[Dict[str, Any]] = None
    for cp in candidate_paths:
        p = Path(cp)
        if p.is_file():
            try:
                cand = json.loads(p.read_text(encoding="utf-8"))
                tdict = cand.get("tasks", {})
                n_ep = sum(
                    len(md.get("episodes", []))
                    for td in tdict.values()
                    for rd in td.get("regimes", {}).values()
                    for md in rd.values()
                )
                if n_ep >= 1000:
                    chosen_path = p
                    data = cand
                    break
            except Exception:
                continue

    if chosen_path is None or data is None:
        return {"found": False, "searched_paths": list(candidate_paths)}

    tasks_dict = data.get("tasks", {})
    regimes = ("clean", "pro_clean", "pro_occ", "pro_dyn_occ", "pro_dyn_revisit")
    occluded_regimes = ("pro_occ", "pro_dyn_occ", "pro_dyn_revisit")

    by_regime_outcomes: Dict[str, Dict[str, Dict[str, List[Tuple[Any, bool]]]]] = {
        r: {} for r in regimes
    }
    pooled_occ_outcomes: Dict[str, Dict[str, List[Tuple[Any, bool]]]] = {}
    total_rollouts = 0

    for tkey in sorted(tasks_dict.keys()):
        rdict = tasks_dict[tkey].get("regimes", {})
        for reg in regimes:
            if reg not in rdict:
                continue
            for mname, mdata in rdict[reg].items():
                eps = mdata.get("episodes", [])
                total_rollouts += len(eps)
                by_regime_outcomes[reg].setdefault(mname, {}).setdefault(tkey, [])
                for idx_e, e in enumerate(eps):
                    sk = int(e.get("ep_seed", idx_e))
                    succ = bool(e.get("success", False))
                    by_regime_outcomes[reg][mname][tkey].append((sk, succ))
                    if reg in occluded_regimes:
                        pooled_occ_outcomes.setdefault(mname, {}).setdefault(tkey, []).append(
                            (f"{reg}:{sk}", succ)
                        )

    sample_methods = list(pooled_occ_outcomes.keys())
    ref_m = "spnw_v47_kin" if "spnw_v47_kin" in sample_methods else sample_methods[-1]

    regime_reports: Dict[str, Any] = {}
    for reg in regimes:
        if by_regime_outcomes[reg]:
            regime_reports[reg] = hierarchical_cluster_bootstrap(
                by_regime_outcomes[reg],
                ref_method=ref_m,
                n_boot=n_boot,
                seed=202751 + regimes.index(reg),
            )

    pooled_occ_report = hierarchical_cluster_bootstrap(
        pooled_occ_outcomes,
        ref_method=ref_m,
        n_boot=n_boot,
        seed=202799,
    )

    return {
        "found": True,
        "source_path": str(chosen_path),
        "total_rollouts_verified": total_rollouts,
        "reference_method": ref_m,
        "per_regime_cluster_bootstrap": regime_reports,
        "pooled_occluded_3regimes_108ep_cluster_bootstrap": pooled_occ_report,
    }


# ---------------------------------------------------------------------------
# Episode & Paired Block Aggregators (with Variable-kNN BW, Retrieval ms, Lag-1 Autocorr)
# ---------------------------------------------------------------------------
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
# Sanitized Physical MuJoCo Object Displacements (Single-Shift & Multi-Round Lifelong)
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
    Sanitized single-step MuJoCo object displacement enforcing BOTH lower and upper post-settle
    displacement bounds (`0.045 <= disp_xy <= 0.105`), vertical contact stability (`|dz| < 0.03`),
    AND `not env.check_success()` immediately after settling.
    """
    import run_libero_pro_pi05_spnw_a100 as R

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


def displace_object_lifelong_round(
    env: Any,
    jname: str,
    qaddr: int,
    rng: np.random.Generator,
    prior_xys: List[np.ndarray],
    mag_range: Tuple[float, float] = (0.055, 0.095),
    min_prior_sep: float = LIFELONG_PRIOR_SEP_M,
) -> Dict[str, Any]:
    """
    Deterministic sanitized tabletop shift for Round `r >= 1` of Block 2 lifelong deployment:
      - `0.050 <= displaced_m <= 0.105` from base center `center_xy = prior_xys[0]`
      - `>= 0.045 m` Euclidean XY separation from ALL prior rounds' positions `prior_xys`
      - `|dz| < 0.03 m` and `not env.check_success()` post-settle!
    """
    import run_libero_pro_pi05_spnw_a100 as R

    sim = env.env.sim
    saved_state = sim.get_state()
    old_xyz = sim.data.qpos[qaddr : qaddr + 3].copy()
    center_xy = np.asarray(prior_xys[0], dtype=np.float64)

    other_xys = []
    for oname, oaddr in R.list_free_object_joints(env):
        if oname != jname:
            other_xys.append(sim.data.qpos[oaddr : oaddr + 2].copy())

    x_lo, x_hi = -0.27, 0.25
    y_lo, y_hi = -0.29, 0.29

    cand_polar: List[Tuple[float, float]] = []
    for _ in range(72):
        cand_polar.append(
            (float(rng.uniform(0.0, 2.0 * math.pi)), float(rng.uniform(mag_range[0], mag_range[1])))
        )
    ring_offset = float(rng.uniform(0.0, 2.0 * math.pi))
    for m_try in (0.072, 0.084, 0.062, 0.094, 0.055):
        for k_ang in range(72):
            cand_polar.append((ring_offset + (2.0 * math.pi * k_ang) / 72.0, float(m_try)))

    for obs_clear, req_sep in (
        (0.080, min_prior_sep + 0.004),
        (0.058, min_prior_sep),
        (0.042, min_prior_sep),
    ):
        for ang, mag in cand_polar:
            cand_xy = np.array(
                [center_xy[0] + mag * math.cos(ang), center_xy[1] + mag * math.sin(ang)],
                dtype=np.float64,
            )
            if not (x_lo <= cand_xy[0] <= x_hi and y_lo <= cand_xy[1] <= y_hi):
                continue
            if any(float(np.linalg.norm(cand_xy - pxy)) < req_sep for pxy in prior_xys):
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
            disp_center = float(np.linalg.norm(new_xyz[:2] - center_xy))
            dz = abs(float(new_xyz[2] - old_xyz[2]))
            min_sep_settled = min(float(np.linalg.norm(new_xyz[:2] - pxy)) for pxy in prior_xys)
            if (
                (not already_won)
                and (dz < 0.03)
                and (LIFELONG_DISP_MIN_M <= disp_center <= DISP_MAX_M)
                and (min_sep_settled >= LIFELONG_PRIOR_SEP_M)
            ):
                return {
                    "joint": jname,
                    "old_xy": [round(float(center_xy[0]), 4), round(float(center_xy[1]), 4)],
                    "new_xy": [round(float(new_xyz[0]), 4), round(float(new_xyz[1]), 4)],
                    "displaced_m": round(disp_center, 4),
                    "min_prior_sep_m": round(min_sep_settled, 4),
                    "dz_m": round(dz, 4),
                    "post_shift_already_succeeded": False,
                    "bounds_valid": True,
                    "stable": True,
                }

    sim.set_state(saved_state)
    sim.forward()
    fb = displace_object_physically_sanitized(
        env, jname, qaddr, rng, mag_range=(0.055, 0.095), min_clearance=0.045
    )
    new_xy = np.asarray(fb["new_xy"], dtype=np.float64)
    fb["min_prior_sep_m"] = round(
        min(float(np.linalg.norm(new_xy - pxy)) for pxy in prior_xys), 4
    )
    return fb


# ---------------------------------------------------------------------------
# Environment Helpers & Canonical Fixed-Camera (`pan_deg = 0.0`) Protocols
# ---------------------------------------------------------------------------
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
    Canonical Stationary-Camera (`pan_deg = 0.0` strictly) Sanitized `PRO-DynRevisit` Protocol:
      1. 16 clean pre-shift observations across 4 collision-free free-air pre-grasp workspace
         stations around `home_eef` (`4` stations x `4` obs = `16` steps).
      2. 1 sanitized collision-free target-object tabletop shift (`0.045 <= displaced_m <= 0.105`
         with `not env.check_success()`).
      3. 4 clean post-shift re-observations (`1` obs at each of the 4 workspace stations).
      4. 16-step collision-free peripheral arm-only excursion at `pan_deg = 0.0` (`8` outer-arc
         waypoints x `2` obs = `16` steps), then silent return to `home_eef`.
    Executes identical MuJoCo `env.step` physics and RNG draws across all methods!
    """
    import run_libero_pro_pi05_spnw_a100 as R

    obs = env.env._get_observations()
    home_eef = obs["robot0_eef_pos"].copy()

    # 4 compact free-air pre-grasp workspace viewpoints (max Z drop 2.8 cm -> 100% collision-free;
    # pairwise distances 0.037..0.060 m -> m_coh = 4 coherent anchors inside sigma_flush = 0.10 m!)
    corridor_stations = [
        home_eef.copy(),
        home_eef + np.array([0.025, -0.030, -0.015], dtype=np.float64),
        home_eef + np.array([0.025,  0.030, -0.015], dtype=np.float64),
        home_eef + np.array([0.042,  0.000, -0.028], dtype=np.float64),
    ]
    # 8 outer-arc collision-free peripheral arm waypoints (d >= 0.20 m from home_eef, pan_deg = 0.0)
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

    # 1. 16 clean pre-shift observations (4 stations x 4 obs)
    preshift_obs = 0
    for st_idx, st_pos in enumerate(corridor_stations):
        move_and_observe(st_pos, 4, f"transit_pre_{st_idx}", record=False)
        preshift_obs += move_and_observe(st_pos, 4, "phase_a_init", record=True)
    move_and_observe(home_eef, 5, "transit_home_pre", record=False)

    # 2. 1 sanitized collision-free target-object tabletop shift (0.045 <= d <= 0.105, not check_success)
    jname, qaddr, is_rel = R.resolve_target_object_joint(env, task_language)
    disp = displace_object_physically_sanitized(
        env, jname, qaddr, rng, mag_range=(0.055, 0.080), min_clearance=0.085
    )
    obs = env.env._get_observations()

    # 3. 4 clean post-shift re-observations (1 obs per station)
    postshift_obs = 0
    for st_idx, st_pos in enumerate(corridor_stations):
        move_and_observe(st_pos, 4, f"transit_post_{st_idx}", record=False)
        postshift_obs += move_and_observe(st_pos, 1, "phase_c_reobs", record=True)

    # 4. 16-step collision-free peripheral arm-only excursion at pan_deg = 0.0 (8 waypoints x 2 obs)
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
) -> Dict[str, Any]:
    """
    Unified episode evaluator for Stage 0, Block 1 (PRO-DynRevisit & Clean FPR Audit),
    Block 3 (3-Modality Gate Audit), and Block 4 (Sensitivity Audit).
    Uses periodic burst agentview blackouts with `66.7%` duty cycle `(step_idx % 12) < 8`
    when `not clean_unoccluded`.
    """
    import run_libero_pro_pi05_spnw_a100 as R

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
    return {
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


# ---------------------------------------------------------------------------
# Block 2: Continuous 5-Round Lifelong Deployment Evaluator (`T >= 1,150+` Steps)
# ---------------------------------------------------------------------------
def evaluate_block2_lifelong_deployment(
    env: Any,
    init_state: Optional[Any],
    task_language: str,
    client: Any,
    method: str,
    base_ep_seed: int,
    sim_axis: Optional[str],
    n_rounds: int = 5,
    max_round_steps: int = 230,
    n_action_steps: int = 10,
) -> Dict[str, Any]:
    """
    Executes a continuous 5-round lifelong deployment (`T >= 1,150+` cumulative simulation steps)
    WITHOUT clearing episodic memory between rounds (`keep_memory=True` for Rounds 2..5):
      - Round 1 (`r=0`): Base scene + initial workspace & peripheral calibration -> `230`-step cycle.
      - Rounds 2..5 (`r=1..4`): Reset MuJoCo scene -> apply distinct sanitized shift
        (`0.050 <= displaced_m <= 0.105` from center AND `>= 0.045 m` from all prior rounds,
        `not env.check_success()`) -> `4` unoccluded look steps -> `230`-step execution cycle
        under `75%` duty-cycle `(step % 12) < 9` agentview burst blackouts.
    """
    import run_libero_pro_pi05_spnw_a100 as R

    started_utc = utc_now_iso()
    skip_obs_rpc = method in ("no_mem", "wrist_only_mask")
    hp: Dict[str, Any] = {}
    if method == "worldmem_kin":
        hp = {"use_conformal_gate": True, "use_centered_innovation": True}

    prior_xys: List[np.ndarray] = []
    rounds_out: List[Dict[str, Any]] = []
    cum_sim_steps = 0

    for round_idx in range(n_rounds):
        round_ep_seed = int(base_ep_seed + round_idx * 17)
        occ_rng = np.random.default_rng(round_ep_seed + 99991)

        # 1. Reset MuJoCo environment to base state (deterministic across all 7 methods!)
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
                "old_xy": [round(float(xy0[0]), 4), round(float(xy0[1]), 4)],
                "new_xy": [round(float(xy0[0]), 4), round(float(xy0[1]), 4)],
                "displaced_m": 0.0,
                "min_prior_sep_m": 0.0,
                "dz_m": 0.0,
                "post_shift_already_succeeded": False,
                "bounds_valid": True,
                "stable": True,
            }
        else:
            shift_rng = np.random.default_rng(base_ep_seed + 7000 + round_idx * 137)
            shift_info = displace_object_lifelong_round(
                env,
                jname,
                qaddr,
                shift_rng,
                prior_xys,
                mag_range=(0.055, 0.095),
                min_prior_sep=LIFELONG_PRIOR_SEP_M,
            )
            cum_sim_steps += 6
            prior_xys.append(sim.data.qpos[qaddr : qaddr + 2].copy())

        # 2. Reset episode ONCE before Round 1; keep persistent memory bank across Rounds 2..5!
        if round_idx == 0:
            client.reset_episode(
                method=method,
                gate_mode="auto",
                ep_seed=round_ep_seed,
                hyperparams=hp,
            )
        else:
            client._rpc(
                {
                    "cmd": "reset_episode",
                    "method": method,
                    "gate_mode": "auto",
                    "ep_seed": round_ep_seed,
                    "hyperparams": hp,
                    "keep_memory": True,
                }
            )

        obs = env.env._get_observations()
        home_eef = obs["robot0_eef_pos"].copy()

        # 4 free-air workspace stations with pairwise separation >= 0.056 m (> merge_r = 0.05 m)
        # and <= 0.096 m (< sigma_flush = 0.10 m) so K=16 retains all 4 across 1,150+ steps!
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
            step_arm_to(standby_arc[0], 7, "r0_arc_out", record=False)
            for wp in standby_arc:
                step_arm_to(wp, 2, "r0_arc_move", record=False)
                look_obs += step_arm_to(wp, 1, "phase_b_peripheral", record=True)
            step_arm_to(home_eef, 9, "r0_return_home", record=False)
        else:
            # Exact 4 unoccluded look steps observing the newly shifted Round-r scene
            for s_i, st_pos in enumerate(look_stations):
                step_arm_to(st_pos, 4, f"rr_transit_{s_i}", record=False)
                look_obs += step_arm_to(st_pos, 1, "phase_c_reobs", record=True)
            step_arm_to(home_eef, 6, "rr_return_home", record=False)

        # 3. Execute 230-step work cycle under 75% duty-cycle agentview burst blackouts ((step % 12) < 9)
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

        # Complete the full 230-step work cycle on peripheral standby arc so ALL methods
        # experience identical T >= 1,150+ cumulative simulation steps across Rounds 1..5!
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
        rounds_out.append(
            {
                "round_idx": round_idx,
                "round_number": round_idx + 1,
                "ep_seed": round_ep_seed,
                "success": bool(success),
                "steps_to_success": steps_to_success,
                "steps": int(step_idx),
                "cumulative_sim_steps": int(cum_sim_steps),
                "pan_deg": 0.0,
                "target_is_task_relevant": bool(is_rel),
                "look_obs": int(look_obs),
                "shift": shift_info,
                "displaced_m": float(shift_info["displaced_m"]),
                "min_prior_sep_m": float(shift_info["min_prior_sep_m"]),
                "stats": r_stats,
            }
        )

    final_stats = rounds_out[-1]["stats"] if rounds_out else {}
    return {
        "started_at_utc": started_utc,
        "completed_at_utc": utc_now_iso(),
        "method": method,
        "base_ep_seed": int(base_ep_seed),
        "n_rounds": n_rounds,
        "cumulative_sim_steps": int(cum_sim_steps),
        "all_rounds_wins": sum(1 for r in rounds_out if r["success"]),
        "post_shift_rounds_2_to_5_wins": sum(1 for r in rounds_out[1:] if r["success"]),
        "final_num_slots": int(final_stats.get("num_slots", 0)),
        "final_mem_slots_mb": float(final_stats.get("mem_slots_mb", 0.0)),
        "final_mean_retrieve_ms": float(final_stats.get("mean_retrieve_ms", 0.0)),
        "rounds": rounds_out,
    }


# ---------------------------------------------------------------------------
# Shard Skeleton, Resume Seeding & Worker Execution
# ---------------------------------------------------------------------------
def empty_raw_store() -> Dict[str, Any]:
    return {
        "stage0_raw": {},
        "block1_pro_raw": {},
        "block1_clean_raw": {},
        "block2_lifelong_raw": {},
        "block3_modality_raw": {},
        "block4_sensitivity_raw": {},
    }


def merge_raw_stores(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
    for sec in ("stage0_raw", "block1_pro_raw", "block1_clean_raw", "block2_lifelong_raw", "block4_sensitivity_raw"):
        for tkey, mdict in src.get(sec, {}).items():
            d_t = dst[sec].setdefault(tkey, {})
            for mkey, val in mdict.items():
                if val:
                    d_t[mkey] = val

    for occ_t, tmap in src.get("block3_modality_raw", {}).items():
        d_occ = dst["block3_modality_raw"].setdefault(occ_t, {})
        for tkey, vmap in tmap.items():
            d_t = d_occ.setdefault(tkey, {})
            for vkey, val in vmap.items():
                if val:
                    d_t[vkey] = val


def extract_raw_from_final_json(final_doc: Dict[str, Any]) -> Dict[str, Any]:
    raw = empty_raw_store()
    raw["stage0_raw"] = final_doc.get("stage0_tuning_freeze", {}).get("raw", {})
    b1 = final_doc.get("block1_unseen_20tasks_60ep_generalization_and_clean_fpr", {})
    raw["block1_pro_raw"] = b1.get("pro_dyn_revisit_raw", {})
    raw["block1_clean_raw"] = b1.get("clean_20tasks_raw", {})
    raw["block2_lifelong_raw"] = final_doc.get(
        "block2_lifelong_5round_1150step_ksweep_crossover", {}
    ).get("raw", {})
    raw["block3_modality_raw"] = final_doc.get(
        "block3_36ep_fixedcam_3modality_conformal_autogate_audit", {}
    ).get("raw", {})
    raw["block4_sensitivity_raw"] = final_doc.get(
        "block4_sensitivity_audit_v51_knn_plateau", {}
    ).get("raw", {})
    return raw


def run_worker_process(args: argparse.Namespace, blocks_active: Sequence[str]) -> None:
    import run_libero_pro_pi05_spnw_a100 as R
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    R.displace_object_physically = displace_object_physically_sanitized
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    wid = int(args.worker_id)
    nw = max(1, int(args.num_workers))
    shard_path = Path(f"{args.shard_prefix}{wid}.json")
    out_path = Path(args.output)

    shard_doc: Dict[str, Any] = {
        "worker_id": wid,
        "num_workers": nw,
        "pid": os.getpid(),
        "started_at_utc": utc_now_iso(),
        "raw": empty_raw_store(),
    }

    if args.resume:
        if out_path.is_file():
            try:
                prev_final = json.loads(out_path.read_text(encoding="utf-8"))
                merge_raw_stores(shard_doc["raw"], extract_raw_from_final_json(prev_final))
            except Exception:
                pass
        if shard_path.is_file():
            try:
                prev_shard = json.loads(shard_path.read_text(encoding="utf-8"))
                merge_raw_stores(shard_doc["raw"], prev_shard.get("raw", {}))
            except Exception:
                pass

    raw = shard_doc["raw"]
    pro_res = R.LiberoProResolver(R.DEFAULT_LIBERO_PRO_ROOT)
    sock_path = f"/tmp/pi05_spnw_v51_w{wid}_{os.getpid()}.sock"
    client = R.PI05SPNWClient(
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

        # ------------------------------------------------------------------
        # STAGE 0: Tuning-Split Sanity & Parameter Freeze (Tasks 0, 1 on Spatial & Object)
        # ------------------------------------------------------------------
        if "0" in blocks_active:
            for idx_t, (sname, tid, s_idx) in enumerate(STAGE0_TUNING_TASKS):
                if idx_t % nw != wid:
                    continue
                tkey = f"{sname}__t{tid}"
                t_raw = raw["stage0_raw"].setdefault(tkey, {})
                if all(m in t_raw and len(t_raw[m]) >= args.stage0_seeds for m in STAGE0_METHODS):
                    print(f"[W{wid} Stage0 {tkey}] [RESUME SKIP]", flush=True)
                    continue

                env, _, _, _, spec, inits_use = load_task_env_and_inits(bd, pro_res, sname, tid, "lan")
                max_s = V51_SUITE_MAX_STEPS[sname]
                try:
                    for m in STAGE0_METHODS:
                        if m in t_raw and len(t_raw[m]) >= args.stage0_seeds:
                            continue
                        eps = []
                        for ei in range(args.stage0_seeds):
                            ep_seed = args.seed_base + 10000 * s_idx + 100 * tid + ei
                            ep = evaluate_v51_canonical_episode(
                                env=env,
                                init_state=inits_use[ei % len(inits_use)],
                                task_language=spec["language"],
                                client=client,
                                method=m,
                                gate_mode="auto",
                                ep_seed=ep_seed,
                                sim_axis=spec["sim_axis"],
                                max_steps=max_s,
                                occ_type="full",
                                clean_unoccluded=False,
                            )
                            eps.append(ep)
                        t_raw[m] = eps
                        s = summarize_v51_episodes(eps)
                        print(
                            f"[W{wid} Stage0 {tkey:18s}] {m:14s}: SR={s['success_rate_pct']:5.1f}% "
                            f"({s['wins']}/{s['total']}) | sigma_eff={s['mean_sigma_eff_m']:.4f}m",
                            flush=True,
                        )
                        shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                        atomic_write_json_local(shard_path, shard_doc)
                finally:
                    close_env_safely(env)
                    del env
                    gc.collect()

        # ------------------------------------------------------------------
        # BLOCK 1: 20 Unseen Task Clusters x 3 Seeds x 6 Methods (360 rollouts)
        #          + 20 Unoccluded Clean Conformal FPR & Exchangeability Rollouts
        # ------------------------------------------------------------------
        if "1" in blocks_active:
            for idx_t, (sname, tid, s_idx) in enumerate(BLOCK1_UNSEEN_20_TASKS):
                if idx_t % nw != wid:
                    continue
                tkey = f"{sname}__t{tid}"
                t_pro_raw = raw["block1_pro_raw"].setdefault(tkey, {})
                t_cln_raw = raw["block1_clean_raw"].setdefault(tkey, {})

                pro_done = all(
                    m in t_pro_raw and len(t_pro_raw[m]) >= args.block1_seeds for m in BLOCK1_METHODS
                )
                cln_done = (
                    "spnw_v51_kin@auto" in t_cln_raw
                    and len(t_cln_raw["spnw_v51_kin@auto"]) >= 1
                )
                if pro_done and cln_done:
                    print(f"[W{wid} Block1 {tkey}] [RESUME SKIP]", flush=True)
                    continue

                max_s = V51_SUITE_MAX_STEPS[sname]
                env_pro, task_obj, base_bddl, base_inits, spec, inits_use = load_task_env_and_inits(
                    bd, pro_res, sname, tid, "lan"
                )
                try:
                    for m in BLOCK1_METHODS:
                        if m in t_pro_raw and len(t_pro_raw[m]) >= args.block1_seeds:
                            continue
                        eps = []
                        for ei in range(args.block1_seeds):
                            ep_seed = args.seed_base + 2000 + 10000 * s_idx + 100 * tid + ei
                            ep = evaluate_v51_canonical_episode(
                                env=env_pro,
                                init_state=inits_use[ei % len(inits_use)],
                                task_language=spec["language"],
                                client=client,
                                method=m,
                                gate_mode="auto",
                                ep_seed=ep_seed,
                                sim_axis=spec["sim_axis"],
                                max_steps=max_s,
                                occ_type="full",
                                clean_unoccluded=False,
                            )
                            eps.append(ep)
                        t_pro_raw[m] = eps
                        s = summarize_v51_episodes(eps)
                        print(
                            f"[W{wid} Block1-PRO {tkey:18s}] {m:16s}: SR={s['success_rate_pct']:5.1f}% "
                            f"({s['wins']}/{s['total']}) | slots={s['num_slots']:4.1f} "
                            f"({s['mem_slots_mb']:5.1f} MiB) | fl_post={s['flushes_post']:3.1f}",
                            flush=True,
                        )
                        shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                        atomic_write_json_local(shard_path, shard_doc)
                finally:
                    close_env_safely(env_pro)
                    del env_pro
                    gc.collect()

                # Part 1B: 1 Unoccluded Clean Rollout per Unseen Task (`spnw_v51_kin@auto`)
                if not cln_done:
                    env_cln = OffScreenRenderEnv(
                        bddl_file_name=base_bddl,
                        camera_heights=256,
                        camera_widths=256,
                        hard_reset=False,
                    )
                    try:
                        cln_seed = args.seed_base + 3000 + 10000 * s_idx + 100 * tid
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
                        )
                        t_cln_raw["spnw_v51_kin@auto"] = [ep_cln]
                        st_c = ep_cln["stats"]
                        print(
                            f"[W{wid} Block1-CLN {tkey:18s}] spnw_v51_kin@auto: succ={str(ep_cln['success']):5s} "
                            f"clean_fpr={st_c.get('clean_frame_fpr'):.6f} "
                            f"lag1_blk={st_c.get('lag1_block_autocorr')} "
                            f"lag1_frm={st_c.get('lag1_frame_autocorr')}",
                            flush=True,
                        )
                        shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                        atomic_write_json_local(shard_path, shard_doc)
                    finally:
                        close_env_safely(env_cln)
                        del env_cln
                        gc.collect()

        # ------------------------------------------------------------------
        # BLOCK 2: Continuous 5-Round Lifelong Deployment K-Sweep Crossover (T >= 1,150+ steps)
        # ------------------------------------------------------------------
        if "2" in blocks_active:
            for idx_t, (sname, tid, s_idx) in enumerate(BLOCK2_LIFELONG_6_TASKS):
                if idx_t % nw != wid:
                    continue
                tkey = f"{sname}__t{tid}"
                t_b2 = raw["block2_lifelong_raw"].setdefault(tkey, {})
                if all(
                    m in t_b2 and len(t_b2[m].get("rounds", [])) >= args.block2_rounds
                    for m in BLOCK2_METHODS
                ):
                    print(f"[W{wid} Block2 {tkey}] [RESUME SKIP]", flush=True)
                    continue

                env_b2, _, _, _, spec, inits_use = load_task_env_and_inits(
                    bd, pro_res, sname, tid, "lan"
                )
                try:
                    base_ep_seed = args.seed_base + 4000 + 10000 * s_idx + 100 * tid
                    for m in BLOCK2_METHODS:
                        if m in t_b2 and len(t_b2[m].get("rounds", [])) >= args.block2_rounds:
                            continue
                        dep = evaluate_block2_lifelong_deployment(
                            env=env_b2,
                            init_state=inits_use[0],
                            task_language=spec["language"],
                            client=client,
                            method=m,
                            base_ep_seed=base_ep_seed,
                            sim_axis=spec["sim_axis"],
                            n_rounds=args.block2_rounds,
                            max_round_steps=args.block2_round_steps,
                        )
                        t_b2[m] = dep
                        print(
                            f"[W{wid} Block2 {tkey:18s}] {m:14s}: "
                            f"all_wins={dep['all_rounds_wins']}/{args.block2_rounds} "
                            f"post_shift={dep['post_shift_rounds_2_to_5_wins']}/{args.block2_rounds - 1} | "
                            f"T_cum={dep['cumulative_sim_steps']} | "
                            f"M_final={dep['final_num_slots']} ({dep['final_mem_slots_mb']:.1f} MiB) | "
                            f"ret_ms={dep['final_mean_retrieve_ms']:.2f}",
                            flush=True,
                        )
                        shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                        atomic_write_json_local(shard_path, shard_doc)
                finally:
                    close_env_safely(env_b2)
                    del env_b2
                    gc.collect()

        # ------------------------------------------------------------------
        # BLOCK 3: 12 Unseen Tasks x 3 Modalities = 36 Paired Episodes/Gate (108 rollouts)
        # ------------------------------------------------------------------
        if "3" in blocks_active:
            for idx_t, (sname, tid, s_idx) in enumerate(BLOCK3_MODALITY_12_TASKS):
                if idx_t % nw != wid:
                    continue
                tkey = f"{sname}__t{tid}"
                all_done = all(
                    all(
                        vkey in raw["block3_modality_raw"].get(occ_t, {}).get(tkey, {})
                        and len(raw["block3_modality_raw"][occ_t][tkey][vkey]) >= 1
                        for vkey, _, _ in BLOCK3_VARIANTS
                    )
                    for occ_t in BLOCK3_MODALITIES
                )
                if all_done:
                    print(f"[W{wid} Block3 {tkey}] [RESUME SKIP]", flush=True)
                    continue

                env_b3, _, _, _, spec, inits_use = load_task_env_and_inits(
                    bd, pro_res, sname, tid, "lan"
                )
                max_s = V51_SUITE_MAX_STEPS[sname]
                try:
                    for mod_idx, occ_t in enumerate(BLOCK3_MODALITIES):
                        o_raw = raw["block3_modality_raw"].setdefault(occ_t, {})
                        t_raw = o_raw.setdefault(tkey, {})
                        for vkey, mname, gmode in BLOCK3_VARIANTS:
                            if vkey in t_raw and len(t_raw[vkey]) >= 1:
                                continue
                            ep_seed = args.seed_base + 5000 + 10000 * s_idx + 100 * tid + mod_idx * 7
                            ep = evaluate_v51_canonical_episode(
                                env=env_b3,
                                init_state=inits_use[0],
                                task_language=spec["language"],
                                client=client,
                                method=mname,
                                gate_mode=gmode,
                                ep_seed=ep_seed,
                                sim_axis=spec["sim_axis"],
                                max_steps=max_s,
                                occ_type=occ_t,
                                clean_unoccluded=False,
                            )
                            t_raw[vkey] = [ep]
                            st = ep["stats"]
                            print(
                                f"[W{wid} Block3 {occ_t:8s} {tkey:18s}] {vkey:20s}: "
                                f"succ={str(ep['success']):5s} F1={st.get('autogate_f1')} "
                                f"clean_fpr={st.get('clean_frame_fpr')} "
                                f"corrupt_wr={st.get('corrupt_writes', 0)}",
                                flush=True,
                            )
                            shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                            atomic_write_json_local(shard_path, shard_doc)
                finally:
                    close_env_safely(env_b3)
                    del env_b3
                    gc.collect()

        # ------------------------------------------------------------------
        # BLOCK 4: One-at-a-Time Sensitivity Audit on 4 Unseen Tasks x 2 Seeds (80 rollouts)
        # ------------------------------------------------------------------
        if "4" in blocks_active:
            for idx_t, (sname, tid, s_idx) in enumerate(BLOCK4_SENSITIVITY_4_TASKS):
                if ((idx_t + 2) % nw) != wid:
                    continue
                tkey = f"{sname}__t{tid}"
                t_b4 = raw["block4_sensitivity_raw"].setdefault(tkey, {})
                if all(
                    ck in t_b4 and len(t_b4[ck]) >= args.block4_seeds
                    for ck in BLOCK4_UNIQUE_CONFIGS
                ):
                    print(f"[W{wid} Block4 {tkey}] [RESUME SKIP]", flush=True)
                    continue

                env_b4, _, _, _, spec, inits_use = load_task_env_and_inits(
                    bd, pro_res, sname, tid, "lan"
                )
                max_s = V51_SUITE_MAX_STEPS[sname]
                try:
                    for ckey, hp_cfg in BLOCK4_UNIQUE_CONFIGS.items():
                        if ckey in t_b4 and len(t_b4[ckey]) >= args.block4_seeds:
                            continue
                        eps_c = []
                        for ei in range(args.block4_seeds):
                            ep_seed = args.seed_base + 6000 + 10000 * s_idx + 100 * tid + ei
                            ep = evaluate_v51_canonical_episode(
                                env=env_b4,
                                init_state=inits_use[ei % len(inits_use)],
                                task_language=spec["language"],
                                client=client,
                                method="spnw_v51_kin",
                                gate_mode="auto",
                                ep_seed=ep_seed,
                                sim_axis=spec["sim_axis"],
                                max_steps=max_s,
                                occ_type="glare",
                                clean_unoccluded=False,
                                hyperparams=hp_cfg,
                            )
                            eps_c.append(ep)
                        t_b4[ckey] = eps_c
                        sc = summarize_v51_episodes(eps_c)
                        print(
                            f"[W{wid} Block4 {tkey:18s}] {ckey:28s}: SR={sc['success_rate_pct']:5.1f}% "
                            f"({sc['wins']}/{sc['total']}) | sigma_eff={sc['mean_sigma_eff_m']:.4f}m | "
                            f"F1={sc['autogate_f1']}",
                            flush=True,
                        )
                        shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                        atomic_write_json_local(shard_path, shard_doc)
                finally:
                    close_env_safely(env_b4)
                    del env_b4
                    gc.collect()

        shard_doc["completed_at_utc"] = utc_now_iso()
        shard_doc["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        atomic_write_json_local(shard_path, shard_doc)
        print(
            f"[W{wid} DONE] Finished assigned blocks {list(blocks_active)} in "
            f"{shard_doc['elapsed_sec']}s -> {shard_path}",
            flush=True,
        )
    finally:
        client.close()


# ---------------------------------------------------------------------------
# Master Aggregator & Full Statistical Suite Builder
# ---------------------------------------------------------------------------
def build_stage0_summary(
    stage0_raw: Dict[str, Dict[str, List[Dict[str, Any]]]],
    frozen_ts_utc: str,
    n_boot: int,
) -> Dict[str, Any]:
    tagged: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]] = {m: [] for m in STAGE0_METHODS}
    for sname, tid, _ in STAGE0_TUNING_TASKS:
        tkey = f"{sname}__t{tid}"
        tr = stage0_raw.get(tkey, {})
        for m in STAGE0_METHODS:
            for e in tr.get(m, []):
                tagged[m].append((tkey, int(e["ep_seed"]), e))

    paired_sum = summarize_paired_v51_block(
        tagged, ref_keys=("spnw_v51_kin",), run_cluster_boot=True, n_boot=n_boot
    )
    sr_v50 = paired_sum.get("spnw_v50_kin", {}).get("success_rate_pct", 0.0)
    sr_v51 = paired_sum.get("spnw_v51_kin", {}).get("success_rate_pct", 0.0)
    return {
        "tuning_tasks": [f"{sn}__t{tid}" for sn, tid, _ in STAGE0_TUNING_TASKS],
        "disjoint_from_unseen_test_tasks": True,
        "tuning_frozen_timestamp_utc": frozen_ts_utc,
        "frozen_hyperparameters": FROZEN_V51_HYPERPARAMETERS,
        "v51_ge_v50_verified": bool(sr_v51 >= sr_v50),
        "spnw_v50_kin_tuning_sr_pct": sr_v50,
        "spnw_v51_kin_tuning_sr_pct": sr_v51,
        "summary": paired_sum,
        "raw": stage0_raw,
    }


def build_block1_summary(
    pro_raw: Dict[str, Dict[str, List[Dict[str, Any]]]],
    clean_raw: Dict[str, Dict[str, List[Dict[str, Any]]]],
    n_boot: int,
) -> Dict[str, Any]:
    b1_all: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]] = {m: [] for m in BLOCK1_METHODS}
    b1_by_suite: Dict[str, Dict[str, List[Tuple[str, Any, Dict[str, Any]]]]] = {}
    disp_vals: List[float] = []
    any_instant_win = False
    earliest_test_utc: Optional[str] = None

    for sname, tid, _ in BLOCK1_UNSEEN_20_TASKS:
        tkey = f"{sname}__t{tid}"
        tr = pro_raw.get(tkey, {})
        b1_by_suite.setdefault(sname, {m: [] for m in BLOCK1_METHODS})
        for m in BLOCK1_METHODS:
            for e in tr.get(m, []):
                b1_all[m].append((tkey, int(e["ep_seed"]), e))
                b1_by_suite[sname][m].append((tkey, int(e["ep_seed"]), e))
                ts = e.get("started_at_utc")
                if ts and (earliest_test_utc is None or ts < earliest_test_utc):
                    earliest_test_utc = ts
                if m == "spnw_v51_kin":
                    disp_vals.append(float(e.get("displaced_m", 0.0)))
                    if bool(e.get("post_shift_already_succeeded", False)):
                        any_instant_win = True

    # Clean Conformal FPR & Exchangeability (Lag-1 Autocorrelation) Audit across 20 Unseen Tasks
    cln_all_eps: List[Dict[str, Any]] = []
    cln_by_suite_eps: Dict[str, List[Dict[str, Any]]] = {}
    for sname, tid, _ in BLOCK1_UNSEEN_20_TASKS:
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

    clean_audit_summary = {
        "overall_20_unseen_tasks": summarize_v51_episodes(cln_all_eps),
        "per_suite": {
            sn: summarize_v51_episodes(seps) for sn, seps in cln_by_suite_eps.items()
        },
        "exchangeability_lag1_audit": {
            "n_clean_tasks_evaluated": len(cln_all_eps),
            "nominal_conformal_alpha": 0.01,
            "empirical_clean_fpr": summarize_v51_episodes(cln_all_eps)["clean_frame_fpr"],
            "clean_fpr_le_nominal_alpha": bool(
                summarize_v51_episodes(cln_all_eps)["clean_frame_fpr"] <= 0.01
            ),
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

    return {
        "earliest_unseen_rollout_started_at_utc": earliest_test_utc,
        "suite_max_steps_native": V51_SUITE_MAX_STEPS,
        "overall_unseen_20tasks_60ep": summarize_paired_v51_block(
            b1_all, ref_keys=("spnw_v51_kin",), run_cluster_boot=True, n_boot=n_boot
        ),
        "per_suite_15ep": {
            sn: summarize_paired_v51_block(
                smap, ref_keys=("spnw_v51_kin",), run_cluster_boot=True, n_boot=n_boot
            )
            for sn, smap in b1_by_suite.items()
        },
        "shift_sanity_audit": {
            "pan_deg_strict": 0.0,
            "n_paired_episodes_per_method": len(disp_vals),
            "min_displaced_m": round(min(disp_vals), 4) if disp_vals else 0.0,
            "max_displaced_m": round(max(disp_vals), 4) if disp_vals else 0.0,
            "mean_displaced_m": round(float(np.mean(disp_vals)), 4) if disp_vals else 0.0,
            "all_within_0045_0105": bool(
                all(DISP_MIN_M <= d <= DISP_MAX_M for d in disp_vals)
            )
            if disp_vals
            else False,
            "any_post_shift_instant_success": any_instant_win,
        },
        "clean_20tasks_conformal_fpr_and_exchangeability_audit": clean_audit_summary,
        "pro_dyn_revisit_raw": pro_raw,
        "clean_20tasks_raw": clean_raw,
    }


def build_block2_summary(
    b2_raw: Dict[str, Dict[str, Dict[str, Any]]],
    n_boot: int,
) -> Dict[str, Any]:
    all_rounds_tagged: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]] = {
        m: [] for m in BLOCK2_METHODS
    }
    post_shift_tagged: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]] = {
        m: [] for m in BLOCK2_METHODS
    }
    by_round_tagged: Dict[int, Dict[str, List[Tuple[str, Any, Dict[str, Any]]]]] = {
        r: {m: [] for m in BLOCK2_METHODS} for r in range(1, 6)
    }
    final_bank_metrics: Dict[str, Dict[str, Any]] = {}
    post_shift_disps: List[float] = []
    post_shift_seps: List[float] = []
    any_instant_win = False

    for m in BLOCK2_METHODS:
        m_final_slots: List[int] = []
        m_final_mb: List[float] = []
        m_final_ret_ms: List[float] = []
        m_cum_steps: List[int] = []

        for sname, tid, _ in BLOCK2_LIFELONG_6_TASKS:
            tkey = f"{sname}__t{tid}"
            dep = b2_raw.get(tkey, {}).get(m)
            if not dep:
                continue
            m_final_slots.append(int(dep.get("final_num_slots", 0)))
            m_final_mb.append(float(dep.get("final_mem_slots_mb", 0.0)))
            m_final_ret_ms.append(float(dep.get("final_mean_retrieve_ms", 0.0)))
            m_cum_steps.append(int(dep.get("cumulative_sim_steps", 0)))

            for r_obj in dep.get("rounds", []):
                r_num = int(r_obj["round_number"])
                all_rounds_tagged[m].append((tkey, r_num, r_obj))
                if r_num in by_round_tagged:
                    by_round_tagged[r_num][m].append((tkey, r_num, r_obj))
                if r_num >= 2:
                    post_shift_tagged[m].append((tkey, r_num, r_obj))
                    if m == "spnw_v51_kin":
                        post_shift_disps.append(float(r_obj.get("displaced_m", 0.0)))
                        post_shift_seps.append(float(r_obj.get("min_prior_sep_m", 0.0)))
                        if bool(r_obj.get("shift", {}).get("post_shift_already_succeeded", False)):
                            any_instant_win = True

        final_bank_metrics[m] = {
            "n_deployments": len(m_cum_steps),
            "mean_cumulative_sim_steps": round(float(np.mean(m_cum_steps)), 1) if m_cum_steps else 0.0,
            "min_cumulative_sim_steps": int(min(m_cum_steps)) if m_cum_steps else 0,
            "mean_M_final_slots": round(float(np.mean(m_final_slots)), 2) if m_final_slots else 0.0,
            "max_M_final_slots": int(max(m_final_slots)) if m_final_slots else 0,
            "mean_final_mem_mb": round(float(np.mean(m_final_mb)), 3) if m_final_mb else 0.0,
            "max_final_mem_mb": round(float(max(m_final_mb)), 3) if m_final_mb else 0.0,
            "mean_round5_retrieve_ms": round(float(np.mean(m_final_ret_ms)), 3) if m_final_ret_ms else 0.0,
        }

    return {
        "all_rounds_1_to_5_30ep": summarize_paired_v51_block(
            all_rounds_tagged, ref_keys=("spnw_v51_kin",), run_cluster_boot=True, n_boot=n_boot
        ),
        "post_shift_rounds_2_to_5_24ep": summarize_paired_v51_block(
            post_shift_tagged, ref_keys=("spnw_v51_kin",), run_cluster_boot=True, n_boot=n_boot
        ),
        "per_round_sr_curve": {
            f"round_{r_num}": summarize_paired_v51_block(
                by_round_tagged[r_num], ref_keys=("spnw_v51_kin",), run_cluster_boot=False
            )
            for r_num in range(1, 6)
        },
        "final_lifelong_bank_footprint_and_latency": final_bank_metrics,
        "shift_sanity_audit": {
            "pan_deg_strict": 0.0,
            "n_post_shift_rounds_per_method": len(post_shift_disps),
            "min_displaced_from_center_m": round(min(post_shift_disps), 4) if post_shift_disps else 0.0,
            "max_displaced_from_center_m": round(max(post_shift_disps), 4) if post_shift_disps else 0.0,
            "min_sep_from_prior_rounds_m": round(min(post_shift_seps), 4) if post_shift_seps else 0.0,
            "all_center_within_0050_0105": bool(
                all(LIFELONG_DISP_MIN_M <= d <= DISP_MAX_M for d in post_shift_disps)
            )
            if post_shift_disps
            else False,
            "all_prior_sep_ge_0045": bool(
                all(s >= LIFELONG_PRIOR_SEP_M for s in post_shift_seps)
            )
            if post_shift_seps
            else False,
            "any_post_shift_instant_success": any_instant_win,
        },
        "raw": b2_raw,
    }


def build_block3_summary(
    b3_raw: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]],
    n_boot: int,
) -> Dict[str, Any]:
    pooled: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]] = {
        vkey: [] for vkey, _, _ in BLOCK3_VARIANTS
    }
    per_mod_sum: Dict[str, Any] = {}
    for occ_t in BLOCK3_MODALITIES:
        cmap: Dict[str, List[Tuple[str, Any, Dict[str, Any]]]] = {
            vkey: [] for vkey, _, _ in BLOCK3_VARIANTS
        }
        for sname, tid, _ in BLOCK3_MODALITY_12_TASKS:
            tkey = f"{sname}__t{tid}"
            tr = b3_raw.get(occ_t, {}).get(tkey, {})
            for vkey, _, _ in BLOCK3_VARIANTS:
                for e in tr.get(vkey, []):
                    # Cluster by the 12 independent unseen tasks `tkey` with paired subkey `(occ_t, ep_seed)`!
                    cmap[vkey].append((tkey, int(e["ep_seed"]), e))
                    pooled[vkey].append((tkey, f"{occ_t}:{int(e['ep_seed'])}", e))
        per_mod_sum[occ_t] = summarize_paired_v51_block(
            cmap,
            ref_keys=("spnw_v51_kin@auto", "spnw_v51_kin@oracle"),
            run_cluster_boot=True,
            n_boot=n_boot,
        )

    return {
        "pooled_all_3_modalities_36ep": summarize_paired_v51_block(
            pooled,
            ref_keys=("spnw_v51_kin@auto", "spnw_v51_kin@oracle"),
            run_cluster_boot=True,
            n_boot=n_boot,
        ),
        "per_modality_12ep": per_mod_sum,
        "raw": b3_raw,
    }


def build_block4_summary(
    b4_raw: Dict[str, Dict[str, List[Dict[str, Any]]]],
    cand_paths: Sequence[str],
    n_boot: int,
) -> Dict[str, Any]:
    def _agg_cfg(ckey: str, task_subset: Sequence[Tuple[str, int, int]]) -> Dict[str, Any]:
        eps_all = []
        for sname, tid, _ in task_subset:
            tkey = f"{sname}__t{tid}"
            eps_all.extend(b4_raw.get(tkey, {}).get(ckey, []))
        s = summarize_v51_episodes(eps_all)
        s["hyperparams"] = BLOCK4_UNIQUE_CONFIGS[ckey]
        return s

    def _build_sweeps(task_subset: Sequence[Tuple[str, int, int]]) -> Dict[str, Any]:
        def_key = "default_s0.05_lg4.0_k3_a0.01"
        return {
            "sigma_loc_sweep": {
                "0.03": _agg_cfg("sigma_loc_0.03", task_subset),
                "0.05_default": _agg_cfg(def_key, task_subset),
                "0.08": _agg_cfg("sigma_loc_0.08", task_subset),
            },
            "lambda_g_sweep": {
                "0.0": _agg_cfg("lambda_g_0.0", task_subset),
                "2.0": _agg_cfg("lambda_g_2.0", task_subset),
                "4.0_default": _agg_cfg(def_key, task_subset),
                "6.0": _agg_cfg("lambda_g_6.0", task_subset),
            },
            "top_k_sweep": {
                "1": _agg_cfg("top_k_1", task_subset),
                "3_default": _agg_cfg(def_key, task_subset),
                "5": _agg_cfg("top_k_5", task_subset),
            },
            "conformal_alpha_sweep": {
                "0.005": _agg_cfg("conformal_alpha_0.005", task_subset),
                "0.01_default": _agg_cfg(def_key, task_subset),
                "0.05": _agg_cfg("conformal_alpha_0.05", task_subset),
            },
        }

    v50_subslice_tasks = (
        ("libero_spatial", 3, 0),
        ("libero_object", 3, 1),
    )

    return {
        "four_suite_unseen_8ep_per_point": _build_sweeps(BLOCK4_SENSITIVITY_4_TASKS),
        "spatial_t3_object_t3_4ep_v50_comparison_slice": _build_sweeps(v50_subslice_tasks),
        "main_1260_rollout_cluster_bootstrap": reanalyze_saved_1260_main_benchmark(
            cand_paths, n_boot=n_boot
        ),
        "raw": b4_raw,
    }


def spawn_worker_pool_on_gpu0(
    args: argparse.Namespace,
    blocks_csv: str,
) -> None:
    nw = max(1, int(args.num_workers))
    script_path = str(Path(__file__).resolve())
    procs: List[Tuple[int, subprocess.Popen]] = []

    child_env = os.environ.copy()
    child_env["CUDA_VISIBLE_DEVICES"] = "0"
    child_env["MUJOCO_GL"] = "egl"
    child_env["MUJOCO_EGL_DEVICE_ID"] = "0"
    child_env["PYOPENGL_PLATFORM"] = "egl"
    child_env["HF_HUB_OFFLINE"] = "1"
    child_env["TRANSFORMERS_OFFLINE"] = "1"
    child_env["PYTHONUNBUFFERED"] = "1"

    for wid in range(nw):
        cmd = [
            sys.executable,
            script_path,
            "--worker_id",
            str(wid),
            "--num_workers",
            str(nw),
            "--skip_gpu_lock",
            "--blocks",
            blocks_csv,
            "--output",
            args.output,
            "--shard_prefix",
            args.shard_prefix,
            "--seed_base",
            str(args.seed_base),
            "--stage0_seeds",
            str(args.stage0_seeds),
            "--block1_seeds",
            str(args.block1_seeds),
            "--block2_rounds",
            str(args.block2_rounds),
            "--block2_round_steps",
            str(args.block2_round_steps),
            "--block4_seeds",
            str(args.block4_seeds),
            "--n_boot",
            str(args.n_boot),
        ]
        if args.resume:
            cmd.append("--resume")
        if args.main_bench_json:
            cmd.extend(["--main_bench_json", args.main_bench_json])

        print(f"[Master] Launching GPU-0 shard worker {wid}/{nw} (blocks={blocks_csv})", flush=True)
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
            f"One or more GPU-0 shard workers exited with non-zero status (blocks={blocks_csv}): {failed}"
        )


def collect_and_merge_shards(
    args: argparse.Namespace,
    existing_final: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    merged_raw = empty_raw_store()
    if existing_final is not None:
        merge_raw_stores(merged_raw, extract_raw_from_final_json(existing_final))

    nw = max(1, int(args.num_workers))
    worker_metas: List[Dict[str, Any]] = []
    for wid in range(nw):
        sp = Path(f"{args.shard_prefix}{wid}.json")
        if sp.is_file():
            sdoc = json.loads(sp.read_text(encoding="utf-8"))
            merge_raw_stores(merged_raw, sdoc.get("raw", {}))
            worker_metas.append(
                {
                    "worker_id": wid,
                    "shard_path": str(sp),
                    "pid": sdoc.get("pid"),
                    "elapsed_sec": sdoc.get("elapsed_sec"),
                    "server_info": sdoc.get("server_info"),
                }
            )
    return {"raw": merged_raw, "workers": worker_metas}


# ---------------------------------------------------------------------------
# CLI & Master Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ICML 2027 v5.1 Definitive Acceptance-Closure Suite on Single A100 GPU 0"
    )
    p.add_argument("--output", type=str, default=DEFAULT_DEFINITIVE_OUT)
    p.add_argument("--shard_prefix", type=str, default=DEFAULT_SHARD_PREFIX)
    p.add_argument("--main_bench_json", type=str, default="")
    p.add_argument(
        "--worker_id",
        type=int,
        default=-1,
        help="-1 = Master orchestrator (acquires GPU 0 lock, runs Stage 0 freeze, spawns workers, merges); 0..N-1 = Shard worker",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=3,
        help="Number of parallel workers sharing SINGLE physical GPU 0 (~29.8 / 80 GiB VRAM at N=3)",
    )
    p.add_argument("--resume", action="store_true", help="Resume atomically from existing shards / output JSON")
    p.add_argument("--seed_base", type=int, default=51000)
    p.add_argument("--stage0_seeds", type=int, default=2)
    p.add_argument("--block1_seeds", type=int, default=3)
    p.add_argument("--block2_rounds", type=int, default=5)
    p.add_argument("--block2_round_steps", type=int, default=230)
    p.add_argument("--block4_seeds", type=int, default=2)
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument(
        "--blocks",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated stages/blocks to execute ('0,1,2,3,4' runs complete v5.1 definitive suite)",
    )
    p.add_argument(
        "--only_merge",
        action="store_true",
        help="Merge existing shard files & run full B=10,000 statistical suite on CPU without GPU",
    )
    p.add_argument("--skip_gpu_lock", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    blocks_req = [b.strip() for b in args.blocks.split(",") if b.strip()]

    # Child worker path (`--worker_id 0..num_workers-1`)
    if args.worker_id >= 0:
        run_worker_process(args, blocks_req)
        return

    out_path = Path(args.output)
    cand_paths = (
        (args.main_bench_json, *MAIN_BENCHMARK_CANDIDATES)
        if args.main_bench_json
        else MAIN_BENCHMARK_CANDIDATES
    )

    existing_final: Optional[Dict[str, Any]] = None
    if (args.resume or args.only_merge) and out_path.is_file():
        try:
            existing_final = json.loads(out_path.read_text(encoding="utf-8"))
            print(f"[Master] Loaded existing output JSON {out_path}", flush=True)
        except Exception:
            existing_final = None

    quota: Dict[str, Any] = {"skipped": True}
    if (not args.only_merge) and (not args.skip_gpu_lock):
        import run_libero_pro_pi05_spnw_a100 as R

        quota = R.acquire_gpu0_politely(
            owner_tag="research-icml2027-v51-definitive", max_free_mem_mib=1500
        )
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    t0 = time.perf_counter()
    frozen_ts_utc = (
        existing_final.get("stage0_tuning_freeze", {}).get("tuning_frozen_timestamp_utc")
        if existing_final
        else None
    )

    if not args.only_merge:
        # Step A: Chronological Stage 0 Execution & Parameter Freeze BEFORE any Unseen Test Task!
        if "0" in blocks_req:
            print(
                "\n================ [Master Stage 0] Tuning-Split Verification & Parameter Freeze ================",
                flush=True,
            )
            spawn_worker_pool_on_gpu0(args, "0")
            if not frozen_ts_utc:
                frozen_ts_utc = utc_now_iso()
            partial_col = collect_and_merge_shards(args, existing_final)
            stage0_doc = build_stage0_summary(
                partial_col["raw"]["stage0_raw"], frozen_ts_utc, n_boot=args.n_boot
            )
            interim_doc: Dict[str, Any] = existing_final or {}
            interim_doc.update(
                {
                    "benchmark": (
                        "ICML 2027 v5.1 Definitive Acceptance-Closure Suite "
                        "(Zero-New-Hyperparameter Mack-Rosenblatt k-NN Variable Bandwidth + "
                        "20-Unseen-Task N=60 Generalization & Clean Conformal Exchangeability Audit + "
                        "T>=1,150-Step 5-Round Lifelong K-Sweep Crossover + "
                        "N=36 3-Modality Gate Audit + 4-Suite Sensitivity Plateau)"
                    ),
                    "hardware": quota,
                    "config": vars(args),
                    "stage0_tuning_freeze": stage0_doc,
                }
            )
            atomic_write_json_local(out_path, interim_doc)
            existing_final = interim_doc
            print(
                f"[Master Stage 0 FROZEN] tuning_frozen_timestamp_utc={frozen_ts_utc} | "
                f"v50_SR={stage0_doc['spnw_v50_kin_tuning_sr_pct']}% -> "
                f"v51_SR={stage0_doc['spnw_v51_kin_tuning_sr_pct']}% "
                f"(v51 >= v50: {stage0_doc['v51_ge_v50_verified']})",
                flush=True,
            )

        # Step B: Parallel Multi-Worker Execution of Held-Out Unseen Test Blocks (1, 2, 3, 4) on GPU 0
        unseen_blocks = [b for b in blocks_req if b != "0"]
        if unseen_blocks:
            if not frozen_ts_utc:
                frozen_ts_utc = utc_now_iso()
            unseen_csv = ",".join(unseen_blocks)
            print(
                f"\n================ [Master Unseen Test Blocks ({unseen_csv})] "
                f"Launching {args.num_workers} Parallel Workers on SINGLE GPU 0 ================",
                flush=True,
            )
            # Enable resume automatically for Stage-B workers so Stage-0 shard entries are preserved!
            prev_resume = args.resume
            args.resume = True
            try:
                spawn_worker_pool_on_gpu0(args, unseen_csv)
            finally:
                args.resume = prev_resume

    # Step C: Final Shard Merge & B = 10,000 Statistical Suite
    if not frozen_ts_utc:
        frozen_ts_utc = utc_now_iso()
    collected = collect_and_merge_shards(args, existing_final)
    merged_raw = collected["raw"]

    final_doc = {
        "benchmark": (
            "ICML 2027 v5.1 Definitive Acceptance-Closure Suite "
            "(Zero-New-Hyperparameter Mack-Rosenblatt k-NN Variable Bandwidth + "
            "20-Unseen-Task N=60 Generalization & Clean Conformal Exchangeability Audit + "
            "T>=1,150-Step 5-Round Lifelong K-Sweep Crossover + "
            "N=36 3-Modality Gate Audit + 4-Suite Sensitivity Plateau)"
        ),
        "hardware": quota,
        "config": vars(args),
        "workers": collected["workers"],
        "stage0_tuning_freeze": build_stage0_summary(
            merged_raw["stage0_raw"], frozen_ts_utc, n_boot=args.n_boot
        ),
        "block1_unseen_20tasks_60ep_generalization_and_clean_fpr": build_block1_summary(
            merged_raw["block1_pro_raw"], merged_raw["block1_clean_raw"], n_boot=args.n_boot
        ),
        "block2_lifelong_5round_1150step_ksweep_crossover": build_block2_summary(
            merged_raw["block2_lifelong_raw"], n_boot=args.n_boot
        ),
        "block3_36ep_fixedcam_3modality_conformal_autogate_audit": build_block3_summary(
            merged_raw["block3_modality_raw"], n_boot=args.n_boot
        ),
        "block4_sensitivity_audit_v51_knn_plateau": build_block4_summary(
            merged_raw["block4_sensitivity_raw"], cand_paths, n_boot=args.n_boot
        ),
        "completed_at_utc": utc_now_iso(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    earliest_unseen = final_doc["block1_unseen_20tasks_60ep_generalization_and_clean_fpr"].get(
        "earliest_unseen_rollout_started_at_utc"
    )
    final_doc["stage0_tuning_freeze"]["strict_chronological_freeze_before_unseen_verified"] = (
        bool(frozen_ts_utc <= earliest_unseen) if earliest_unseen else True
    )

    atomic_write_json_local(out_path, final_doc)
    print(
        f"\n[DONE] ICML 2027 v5.1 Definitive Suite merged & statistically analyzed in "
        f"{final_doc['elapsed_sec']}s -> {out_path}",
        flush=True,
    )

    b1_ov = final_doc["block1_unseen_20tasks_60ep_generalization_and_clean_fpr"][
        "overall_unseen_20tasks_60ep"
    ]
    if b1_ov:
        print("=== Block 1 Held-Out Unseen 20-Task Generalization (N=60 paired eps/method) ===", flush=True)
        for m, md in b1_ov.items():
            print(
                f"  {m:16s}: SR={md.get('success_rate_pct')}% ({md.get('wins')}/{md.get('total')}) "
                f"CI={md.get('wilson_ci_95_pct')} slots={md.get('num_slots')} ({md.get('mem_slots_mb')} MiB)",
                flush=True,
            )

    b2_ps = final_doc["block2_lifelong_5round_1150step_ksweep_crossover"][
        "post_shift_rounds_2_to_5_24ep"
    ]
    if b2_ps:
        print("=== Block 2 Lifelong Post-Shift Rounds 2..5 K-Sweep Crossover (N=24 rounds/method) ===", flush=True)
        for m, md in b2_ps.items():
            fb = final_doc["block2_lifelong_5round_1150step_ksweep_crossover"][
                "final_lifelong_bank_footprint_and_latency"
            ].get(m, {})
            print(
                f"  {m:16s}: PostShift_SR={md.get('success_rate_pct')}% ({md.get('wins')}/{md.get('total')}) | "
                f"M_final={fb.get('mean_M_final_slots')} ({fb.get('mean_final_mem_mb')} MiB) | "
                f"ret_ms={fb.get('mean_round5_retrieve_ms')} | T_cum={fb.get('mean_cumulative_sim_steps')}",
                flush=True,
            )


if __name__ == "__main__":
    main()
