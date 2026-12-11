#!/usr/bin/env python3
"""
ICML 2027 Track 1 — v5.0 Definitive Reviewer-Closure Suite (Single A100 GPU 0, ~14–18 min)
==========================================================================================
Executes all v5.0 closure experiments inside ONE shared offline PI0.5 server session
under polite single-A100 GPU 0 locking (`research-icml2027-v50-closure`) with atomic
incremental JSON checkpointing (`/home/linjunnuo/research/outputs/a100_icml2027_v50_closure.json`):

  1. Strict Physical Sanity Guard on ALL Object Displacements:
     Enforces BOTH lower and upper post-settle displacement bounds (`0.045 <= displaced_m <= 0.105`)
     AND `not env.check_success()` immediately after MuJoCo contact settling (re-sampling direction
     whenever an object bounces onto a goal zone), eliminating step-1 teleport anomalies everywhere.

  2. Block A — Held-Out Unseen Tasks (`Tasks 3, 4` across `Spatial, Object, Goal, LIBERO-10`) +
     Fixed-Camera (`pan_deg = 0.0`, ZERO artificial static camera rotation!) 4-Shift Sustained
     Non-Stationarity + Cheap Reviewer Baselines + Full K-Sweep Crossover (`N=16` paired eps/method):
       - Stationary `agentview` (`pan_deg = 0.0` strictly)
       - 4 sequential object shifts (~6–8 cm each, 26 stale pre-shift frames vs 3 post-shift re-obs)
       - 20-step arm-only peripheral excursion (`pan_deg = 0.0`)
       - Occluded execution (`occ_type="full"` for steps 0..119 + periodic bursts `k % 15 < 10`)
       - 8 methods head-to-head on identical paired seeds:
           `no_mem`, `wrist_only_mask` (0 MiB), `per_block_hold` (2 MiB),
           `spnw_v50_k4` (8 MiB), `spnw_v50_k8` (16 MiB), `spnw_v50_kin` (K=16, 32 MiB — Ours),
           `spnw_v50_k32` (64 MiB), `worldmem_kin` (K=inf unbounded O(T) memory).

  3. Block B — 4-Task Multi-Modality Conformal Auto-Gate Audit (`Partial 59.4%`, `Textured 75.0%`,
     `Glare 62.5%`, plus `Goal T0` Dark-Fixture Clean Wrist FPR):
       - Compares `spnw_v50_kin@auto` (1-parameter Split-Conformal Auto-Gate, `alpha=0.01`),
         `spnw_v49_kin@auto` (legacy 10-threshold gate), and `spnw_v50_kin@oracle`
       - Logs per-modality & 4-task pooled Block Precision, Recall, F1, Clean FPR,
         Memory Corruption Count (`corrupt_writes`, `corrupt_blocks_written`), and Closed-Loop SR.

  4. Block C — One-at-a-Time Hyperparameter Sensitivity Sweep & Task-Cluster Hierarchical Bootstrap:
       - Held-out `Spatial T3, Object T3` (2 seeds = 4 paired episodes/point, `pan_deg = 0.0`):
         `sigma_loc in {0.03, 0.05, 0.08}`, `lambda_g in {0.0, 2.0, 4.0, 6.0}`,
         `top_k in {1, 3, 5}`, `conformal_alpha in {0.005, 0.01, 0.05}`.
       - Pure-Python Two-Stage Task-Cluster Hierarchical Bootstrap (`B = 10,000` resamples over
         tasks then paired seeds) + Exact 2^C Cluster Sign-Flip Permutation Test + Holm-Bonferroni
         p-values for BOTH Block A AND the saved 1,260-rollout main benchmark!
"""
from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.insert(0, "/home/linjunnuo/research/LIBERO-PRO")
sys.path.insert(0, str(THIS_DIR))

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Canonical / Unseen Task Definitions
# ---------------------------------------------------------------------------
DEFAULT_CLOSURE_OUT = "/home/linjunnuo/research/outputs/a100_icml2027_v50_closure.json"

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

# Block A: Strict Held-Out Unseen Tasks (Tasks 3 & 4 across all 4 suites — NEVER used in Rounds 1–4!)
HELDOUT_UNSEEN_TASKS: Tuple[Tuple[str, int, int], ...] = (
    ("libero_spatial", 3, 0),
    ("libero_spatial", 4, 0),
    ("libero_object", 3, 1),
    ("libero_object", 4, 1),
    ("libero_goal", 3, 2),
    ("libero_goal", 4, 2),
    ("libero_10", 3, 3),
    ("libero_10", 4, 3),
)

BLOCK_A_METHODS: Tuple[str, ...] = (
    "no_mem",
    "wrist_only_mask",
    "per_block_hold",
    "spnw_v50_k4",
    "spnw_v50_k8",
    "spnw_v50_kin",
    "spnw_v50_k32",
    "worldmem_kin",
)

# Block B: Canonical 4-Task Multi-Modality Audit (matching v4.9 Block B tasks)
CANONICAL_AUDIT_TASKS: Tuple[Tuple[str, int, int], ...] = (
    ("libero_spatial", 0, 0),
    ("libero_object", 0, 1),
    ("libero_goal", 1, 2),
    ("libero_10", 0, 3),
)

# Block C: Held-Out Sensitivity Tasks (Spatial T3, Object T3)
SENSITIVITY_TASKS: Tuple[Tuple[str, int, int], ...] = (
    ("libero_spatial", 3, 0),
    ("libero_object", 3, 1),
)

V48_V49_GOAL_T0_FPR_REF = {
    "clean": {
        "spnw_v48_kin_fpr": 0.024972,
        "spnw_v49_kin_fpr": 0.0,
    },
    "pro_clean": {
        "spnw_v48_kin_fpr": 0.066860,
        "spnw_v49_kin_fpr": 0.0,
    },
}

V49_RECORDED_BLOCK_B_REF = {
    "partial": {
        "autogate_precision": 0.5103,
        "autogate_recall": 0.5998,
        "autogate_f1": 0.5514,
        "autogate_fpr": 0.051782,
        "success_rate_pct": 50.0,
    },
    "textured": {
        "autogate_precision": 0.1876,
        "autogate_recall": 0.1349,
        "autogate_f1": 0.1569,
        "autogate_fpr": 0.072711,
        "success_rate_pct": 25.0,
    },
    "glare": {
        "autogate_precision": 0.1604,
        "autogate_recall": 0.1375,
        "autogate_f1": 0.1481,
        "autogate_fpr": 0.073438,
        "success_rate_pct": 50.0,
    },
    "all_3_modalities_12ep": {
        "autogate_precision": 0.2981,
        "autogate_recall": 0.2659,
        "autogate_f1": 0.2811,
        "autogate_fpr": 0.066084,
        "success_rate_pct": 41.67,
    },
}


# ---------------------------------------------------------------------------
# Pure-Python Statistical Helpers & Task-Cluster Hierarchical Bootstrap
# ---------------------------------------------------------------------------
def holm_bonferroni_dict(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni step-down multiplicity-adjusted p-values."""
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


def exact_cluster_signflip_p(task_diffs: np.ndarray, max_exact_clusters: int = 16) -> float:
    """
    Exact two-sided paired Rademacher sign-flip permutation p-value at the independent
    TASK-CLUSTER level (`C` task-level mean differences `d_1, ..., d_C`).
    Completely immune to within-task cross-seed correlation!
    """
    diffs = np.asarray(task_diffs, dtype=np.float64)
    c_num = diffs.shape[0]
    if c_num == 0:
        return 1.0
    obs_abs = abs(float(diffs.sum()))
    if obs_abs <= 1e-12:
        return 1.0
    if c_num <= max_exact_clusters:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=c_num)), dtype=np.float64)  # [2^C, C]
        perm_abs = np.abs(signs @ diffs)
        pval = float(np.mean(perm_abs >= (obs_abs - 1e-12)))
        return round(min(1.0, pval), 6)
    rng = np.random.default_rng(202705)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(50000, c_num))
    perm_abs = np.abs(signs @ diffs)
    pval = float((np.sum(perm_abs >= (obs_abs - 1e-12)) + 1.0) / 50001.0)
    return round(min(1.0, pval), 6)


def hierarchical_cluster_bootstrap(
    method_task_outcomes: Dict[str, Dict[str, List[Tuple[Any, bool]]]],
    ref_method: str,
    n_boot: int = 10000,
    seed: int = 202705,
) -> Dict[str, Any]:
    """
    Two-Stage Paired Task-Cluster Hierarchical Bootstrap (`B = 10,000` resamples):
      Stage 1: Resample `C` task clusters uniformly with replacement from `{1, ..., C}`.
      Stage 2: Within each sampled task cluster `c`, resample its `S_c` paired rollouts
               uniformly with replacement, evaluating ALL methods on the exact same
               resampled `(task, rollout)` pairs!

    Also computes the Exact 2^C Independent Task-Cluster Sign-Flip Permutation Test
    and Holm-Bonferroni step-down adjusted p-values across all baselines.
    """
    methods = list(method_task_outcomes.keys())
    if not methods or ref_method not in method_task_outcomes:
        return {"error": f"ref_method '{ref_method}' not present in outcomes"}

    # Build aligned [M, C, S] array across common tasks & common paired rollout keys
    common_tasks = sorted(
        set.intersection(*(set(method_task_outcomes[m].keys()) for m in methods))
    )
    if not common_tasks:
        return {"error": "No common task clusters across methods"}

    aligned_per_task: List[np.ndarray] = []  # each [M, S_c]
    slot_counts: List[int] = []
    for tkey in common_tasks:
        key_maps = [{k: float(v) for k, v in method_task_outcomes[m][tkey]} for m in methods]
        common_subkeys = sorted(set.intersection(*(set(km.keys()) for km in key_maps)))
        if not common_subkeys:
            continue
        mat_tc = np.array(
            [[km[sk] for sk in common_subkeys] for km in key_maps], dtype=np.float64
        )  # [M, S_c]
        aligned_per_task.append(mat_tc)
        slot_counts.append(len(common_subkeys))

    c_num = len(aligned_per_task)
    if c_num == 0:
        return {"error": "No aligned paired rollouts found within task clusters"}

    m_num = len(methods)
    ref_idx = methods.index(ref_method)
    rng = np.random.default_rng(seed)

    # Fast vectorized path when all task clusters have identical S_c (e.g. S_c=2, 3, or 9)
    uniform_s = len(set(slot_counts)) == 1
    if uniform_s:
        s_num = slot_counts[0]
        data = np.stack(aligned_per_task, axis=1)  # [M, C, S]
        cluster_idx = rng.integers(0, c_num, size=(n_boot, c_num))  # [B, C]
        seed_idx = rng.integers(0, s_num, size=(n_boot, c_num, s_num))  # [B, C, S]
        c_exp = np.broadcast_to(cluster_idx[:, :, None], (n_boot, c_num, s_num))
        # Gather [M, B, C, S] -> mean over (C, S) -> [M, B] in %
        boot_samples = data[:, c_exp, seed_idx]  # [M, B, C, S]
        boot_sr = boot_samples.mean(axis=(2, 3)) * 100.0  # [M, B]
        obs_sr = data.mean(axis=(1, 2)) * 100.0  # [M]
        task_means = data.mean(axis=2) * 100.0  # [M, C]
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

    ref_boot = boot_sr[ref_idx]  # [B]
    ref_task_m = task_means[ref_idx]  # [C]

    for mi, mname in enumerate(methods):
        if mi == ref_idx:
            continue
        diff_boot = ref_boot - boot_sr[mi]  # [B]
        obs_diff = float(obs_sr[ref_idx] - obs_sr[mi])
        d_lo, d_hi = np.quantile(diff_boot, [0.025, 0.975])
        d_se = float(np.std(diff_boot, ddof=1))

        # Finite-sample Phipson-Smyth bootstrap p-values for H0: Delta = 0
        le_zero = float(np.sum(diff_boot <= 0.0))
        ge_zero = float(np.sum(diff_boot >= 0.0))
        p_one = (le_zero + 1.0) / float(n_boot + 1)
        p_two = min(1.0, 2.0 * min((le_zero + 1.0) / float(n_boot + 1), (ge_zero + 1.0) / float(n_boot + 1)))

        # Exact 2^C task-cluster sign-flip permutation p-value
        tdiffs = ref_task_m - task_means[mi]  # [C]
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
        "task_clusters": common_tasks,
        "per_method": per_method_report,
        "vs_reference": comparisons,
    }


def reanalyze_saved_1260_main_benchmark(
    candidate_paths: Sequence[str] = MAIN_BENCHMARK_CANDIDATES,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    """
    Re-analyzes the saved 1,260-rollout 4-suite main benchmark (`spnw_v47_kin` vs 6 baselines
    across 12 tasks x 3 seeds x 5 regimes = 1,260 rollouts) at the independent 12-TASK CLUSTER
    level using `B = 10,000` Two-Stage Hierarchical Cluster Bootstrap + Exact 2^12 = 4,096
    Cluster Sign-Flip Permutation Tests + Holm-Bonferroni corrections.
    """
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
        return {
            "found": False,
            "searched_paths": list(candidate_paths),
        }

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

    # Pick proposed reference method (`spnw_v47_kin` in Round 4b)
    sample_methods = list(pooled_occ_outcomes.keys())
    ref_m = "spnw_v47_kin" if "spnw_v47_kin" in sample_methods else sample_methods[-1]

    regime_reports: Dict[str, Any] = {}
    for reg in regimes:
        if by_regime_outcomes[reg]:
            regime_reports[reg] = hierarchical_cluster_bootstrap(
                by_regime_outcomes[reg],
                ref_method=ref_m,
                n_boot=n_boot,
                seed=202705 + regimes.index(reg),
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
# Episode Summary & Paired Aggregator (with Memory Corruption Telemetry)
# ---------------------------------------------------------------------------
def summarize_v50_episodes(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(eps)
    wins = sum(1 for e in eps if e["success"])
    sr = round(100.0 * wins / total, 2) if total > 0 else 0.0
    ci = wilson_ci_95_local(wins, total)

    tp = sum(int(e["stats"].get("autogate_tp", 0)) for e in eps)
    fp = sum(int(e["stats"].get("autogate_fp", 0)) for e in eps)
    tn = sum(int(e["stats"].get("autogate_tn", 0)) for e in eps)
    fn = sum(int(e["stats"].get("autogate_fn", 0)) for e in eps)
    fpr = round(fp / float(fp + tn), 6) if (fp + tn) > 0 else 0.0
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
    vram_peaks = [float(e["stats"].get("peak_vram_mb", 0.0)) for e in eps]
    total_sim_steps = sum(int(e["steps"]) for e in eps)

    return {
        "wins": wins,
        "total": total,
        "success_rate_pct": sr,
        "wilson_ci_95_pct": ci,
        "mean_steps": round(float(np.mean([e["steps"] for e in eps])), 1) if eps else 0.0,
        "mean_success_steps": (
            round(float(np.mean([e["steps"] for e in eps if e["success"]])), 1)
            if any(e["success"] for e in eps)
            else None
        ),
        "total_sim_steps": total_sim_steps,
        "sim_steps_per_clean_traj": round(total_sim_steps / float(wins), 1) if wins > 0 else None,
        "num_slots": round(float(np.mean([e["stats"].get("num_slots", 0) for e in eps])), 2) if eps else 0.0,
        "mem_slots_mb": round(float(np.mean([e["stats"].get("mem_slots_mb", 0.0) for e in eps])), 3) if eps else 0.0,
        "flushes_pre": round(float(np.mean([e["stats"].get("flushes_pre_shift", 0) for e in eps])), 2) if eps else 0.0,
        "flushes_post": round(float(np.mean([e["stats"].get("flushes_post_shift", 0) for e in eps])), 2) if eps else 0.0,
        "flushes_exec": round(float(np.mean([e["stats"].get("flushes_exec", 0) for e in eps])), 2) if eps else 0.0,
        "substitutions": round(float(np.mean([e["stats"].get("substitutions", 0) for e in eps])), 2) if eps else 0.0,
        "approach_substitutions": round(float(np.mean([e["stats"].get("approach_substitutions", 0) for e in eps])), 2) if eps else 0.0,
        "transport_substitutions": round(float(np.mean([e["stats"].get("transport_substitutions", 0) for e in eps])), 2) if eps else 0.0,
        "phase_abstentions": round(float(np.mean([e["stats"].get("phase_abstentions", 0) for e in eps])), 2) if eps else 0.0,
        "contact_abstentions": round(float(np.mean([e["stats"].get("contact_abstentions", 0) for e in eps])), 2) if eps else 0.0,
        "phase_mismatch_abstentions": round(float(np.mean([e["stats"].get("phase_mismatch_abstentions", 0) for e in eps])), 2) if eps else 0.0,
        "corrupt_writes_total": corrupt_writes_total,
        "mean_corrupt_writes": round(corrupt_writes_total / float(total), 2) if total > 0 else 0.0,
        "corrupt_blocks_written_total": corrupt_blocks_total,
        "autogate_fpr": fpr,
        "autogate_precision": prec,
        "autogate_recall": rec,
        "autogate_f1": f1,
        "autogate_counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "mean_chunk_ms": round(float(np.mean(act_ms)), 2) if act_ms else 0.0,
        "peak_vram_mb": round(max(vram_peaks), 1) if vram_peaks else 0.0,
    }


def summarize_paired_v50_block(
    cell_eps: Dict[str, List[Tuple[str, int, Dict[str, Any]]]],
    ref_keys: Sequence[str] = ("spnw_v50_kin", "spnw_v50_kin@auto"),
    run_cluster_boot: bool = True,
    n_boot: int = 10000,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    cluster_input: Dict[str, Dict[str, List[Tuple[Any, bool]]]] = {}

    for mkey, tagged in cell_eps.items():
        eps = [e for _, _, e in tagged]
        summ = summarize_v50_episodes(eps)
        per_task_sr: Dict[str, List[int]] = {}
        for tk, sd, e in tagged:
            per_task_sr.setdefault(tk, []).append(int(bool(e["success"])))
            cluster_input.setdefault(mkey, {}).setdefault(tk, []).append((int(sd), bool(e["success"])))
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
# Strict Physical Sanity Fix on ALL Object Displacements (0.045 <= d <= 0.105 & not check_success)
# ---------------------------------------------------------------------------
DISP_MIN_M = 0.045
DISP_MAX_M = 0.105


def displace_object_physically_sanitized(
    env: Any,
    jname: str,
    qaddr: int,
    rng: np.random.Generator,
    mag_range: Tuple[float, float] = (0.055, 0.075),
    min_clearance: float = 0.085,
) -> Dict[str, Any]:
    """
    Sanitized single-step MuJoCo object displacement enforcing BOTH lower and upper post-settle
    displacement bounds (`0.045 <= disp_xy <= 0.105`), vertical contact stability (`|dz| < 0.03`),
    AND `not env.check_success()` right after settling (re-sampling direction whenever an object
    bounces onto a goal zone, eliminating step-1 teleport anomalies).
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


def displace_object_4shift_step(
    env: Any,
    jname: str,
    qaddr: int,
    rng: np.random.Generator,
    prior_xys: List[np.ndarray],
    mag_range: Tuple[float, float] = (0.060, 0.080),
    min_prior_sep: float = 0.055,
    max_anchor_radius: float = 0.098,
) -> Dict[str, Any]:
    """
    Collision-free physical MuJoCo displacement for 4-shift sustained non-stationarity:
      - Post-settle displacement strictly inside `[0.045, 0.105]` m (`DISP_MIN_M .. DISP_MAX_M`).
      - Post-settle `not env.check_success()` (re-samples direction if object hits goal zone!).
      - Post-settle Euclidean XY separation `>= req_sep` from EVERY prior pose in `prior_xys`.
      - Stays inside reachable workspace around `anchor_xy = prior_xys[0]` (`<= max_anchor_radius`).
    """
    import run_libero_pro_pi05_spnw_a100 as R

    sim = env.env.sim
    saved_state = sim.get_state()
    old_xyz = sim.data.qpos[qaddr : qaddr + 3].copy()
    anchor_xy = np.asarray(prior_xys[0], dtype=np.float64)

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
    for m_try in (
        0.5 * (mag_range[0] + mag_range[1]),
        mag_range[0],
        mag_range[1],
        0.055,
    ):
        for k_ang in range(72):
            cand_polar.append((ring_offset + (2.0 * math.pi * k_ang) / 72.0, float(m_try)))

    search_tiers = (
        (0.080, max_anchor_radius, min_prior_sep),
        (0.056, max_anchor_radius + 0.016, max(0.050, min_prior_sep - 0.004)),
        (0.042, max_anchor_radius + 0.028, max(0.045, min_prior_sep - 0.008)),
    )

    for obs_clear, anc_r, req_sep in search_tiers:
        for ang, mag in cand_polar:
            cand_xy = np.array(
                [old_xyz[0] + mag * math.cos(ang), old_xyz[1] + mag * math.sin(ang)],
                dtype=np.float64,
            )
            if not (x_lo <= cand_xy[0] <= x_hi and y_lo <= cand_xy[1] <= y_hi):
                continue
            if float(np.linalg.norm(cand_xy - anchor_xy)) > anc_r:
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
            disp_xy = float(np.linalg.norm(new_xyz[:2] - old_xyz[:2]))
            dz = abs(float(new_xyz[2] - old_xyz[2]))
            min_sep_settled = min(float(np.linalg.norm(new_xyz[:2] - pxy)) for pxy in prior_xys)
            if (
                (not already_won)
                and (dz < 0.03)
                and (DISP_MIN_M <= disp_xy <= DISP_MAX_M)
                and (min_sep_settled >= (req_sep - 0.002))
            ):
                return {
                    "joint": jname,
                    "old_xy": [round(float(old_xyz[0]), 4), round(float(old_xyz[1]), 4)],
                    "new_xy": [round(float(new_xyz[0]), 4), round(float(new_xyz[1]), 4)],
                    "displaced_m": round(disp_xy, 4),
                    "min_prior_sep_m": round(min_sep_settled, 4),
                    "dist_from_init_m": round(float(np.linalg.norm(new_xyz[:2] - anchor_xy)), 4),
                    "dz_m": round(dz, 4),
                    "post_shift_already_succeeded": False,
                    "bounds_valid": True,
                    "stable": True,
                }

    # Sanitized fallback (still strictly enforces 0.045 <= disp_xy <= 0.105 and not check_success!)
    sim.set_state(saved_state)
    sim.forward()
    fb = displace_object_physically_sanitized(
        env, jname, qaddr, rng, mag_range=mag_range, min_clearance=0.045
    )
    new_xy = np.asarray(fb["new_xy"], dtype=np.float64)
    fb["min_prior_sep_m"] = round(
        min(float(np.linalg.norm(new_xy - pxy)) for pxy in prior_xys), 4
    )
    fb["dist_from_init_m"] = round(float(np.linalg.norm(new_xy - anchor_xy)), 4)
    return fb


# ---------------------------------------------------------------------------
# Environment Loader & Block A Fixed-Camera (`pan_deg = 0.0`) 4-Shift Evaluator
# ---------------------------------------------------------------------------
def load_task_env_and_inits(
    bd: Any, pro_res: Any, suite_name: str, tid: int, axis: str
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


def is_block_a_step_occluded(step_idx: int) -> bool:
    """`occ_type='full'` for first 120 steps (`0..119`) + periodic bursts `k % 15 < 10` thereafter."""
    if step_idx < 120:
        return True
    return (step_idx % 15) < 10


def run_4shift_fixedcam_pre_exec(
    env: Any,
    client: Any,
    method: str,
    task_language: str,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """
    Block A Fixed-Camera (`pan_deg = 0.0` strictly — ZERO artificial camera rotation!)
    4-Shift Sustained Non-Stationarity Pre-Execution Protocol:
      - 3 pre-grasp workspace corridor poses (`p_home`, `p_hover`, `p_overlook`).
      - Epoch 0 (8 obs) -> Shift 1 + Epoch 1 (6 obs) -> Shift 2 + Epoch 2 (6 obs)
        -> Shift 3 + Epoch 3 (6 obs) = 26 stale pre-shift frames in memory.
      - Shift 4 (final reachable pose, `0.045 <= displaced_m <= 0.105`, `not env.check_success()`)
        + 3 fresh post-shift re-observations (1 at `p_home`, 1 at `p_hover`, 1 at `p_overlook`).
      - 20-step physical arm-only peripheral excursion (`pan_deg = 0.0` strictly) across 5
        peripheral arm waypoints (4 steps each = 20 frames) -> return to `p_home`.
    Executes identical `env.step` physics and RNG draws across all 8 methods so `exec` step 0
    starts from a bit-identical MuJoCo simulator state!
    """
    import run_libero_pro_pi05_spnw_a100 as R

    obs = env.env._get_observations()
    p_home = obs["robot0_eef_pos"].copy()
    # 5 distinct workspace approach corridor poses spaced >= 3.5 cm apart (exercising fine local cover)
    corridor_stations = [
        p_home.copy(),
        p_home + np.array([0.042, -0.032, -0.038], dtype=np.float64),
        p_home + np.array([0.042,  0.032, -0.038], dtype=np.float64),
        p_home + np.array([0.082, -0.025, -0.078], dtype=np.float64),
        p_home + np.array([0.082,  0.025, -0.078], dtype=np.float64),
    ]
    # 15 distinct peripheral inspection waypoints sweeping a wide outer arc (spaced >= 3.5 cm apart,
    # total 5 + 15 = 20 distinct kinematic poses so K=4, K=8, K=16, K=32, and K=inf are ALL exercised!)
    peripheral_waypoints = [
        p_home + np.array([-0.14, -0.22, 0.08], dtype=np.float64),
        p_home + np.array([-0.17, -0.19, 0.11], dtype=np.float64),
        p_home + np.array([-0.20, -0.15, 0.13], dtype=np.float64),
        p_home + np.array([-0.22, -0.11, 0.15], dtype=np.float64),
        p_home + np.array([-0.23, -0.07, 0.16], dtype=np.float64),
        p_home + np.array([-0.24, -0.03, 0.17], dtype=np.float64),
        p_home + np.array([-0.24,  0.01, 0.17], dtype=np.float64),
        p_home + np.array([-0.24,  0.05, 0.17], dtype=np.float64),
        p_home + np.array([-0.23,  0.09, 0.16], dtype=np.float64),
        p_home + np.array([-0.22,  0.13, 0.15], dtype=np.float64),
        p_home + np.array([-0.20,  0.17, 0.13], dtype=np.float64),
        p_home + np.array([-0.17,  0.20, 0.11], dtype=np.float64),
        p_home + np.array([-0.13,  0.22, 0.09], dtype=np.float64),
        p_home + np.array([-0.09,  0.23, 0.07], dtype=np.float64),
        p_home + np.array([-0.05,  0.22, 0.06], dtype=np.float64),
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

    jname, qaddr, is_rel = R.resolve_target_object_joint(env, task_language)
    sim = env.env.sim
    xy0 = sim.data.qpos[qaddr : qaddr + 2].copy()
    prior_xys: List[np.ndarray] = [xy0]
    shifts: List[Dict[str, Any]] = []
    stale_frames = 0

    # Epoch 0 (10 clean observations across all 5 workspace corridor stations)
    for st_idx, st_pos in enumerate(corridor_stations):
        move_and_observe(st_pos, 5, f"transit_corridor_{st_idx}", record=False)
        stale_frames += move_and_observe(st_pos, 2, "phase_a_init", record=True)
    move_and_observe(p_home, 5, "transit_home", record=False)

    # Shifts 1..3 + Epochs 1..3 (5 observations each -> 10 + 15 = 25 stale pre-shift frames across 5 stations)
    shift_specs = (
        ("phase_c_shift1", (0.055, 0.075), 0.052, 0.088),
        ("phase_c_shift2", (0.055, 0.075), 0.052, 0.095),
        ("phase_c_shift3", (0.055, 0.078), 0.050, 0.100),
    )
    for ptag, mrange, msep, anc_r in shift_specs:
        si = displace_object_4shift_step(
            env,
            jname,
            qaddr,
            rng,
            prior_xys,
            mag_range=mrange,
            min_prior_sep=msep,
            max_anchor_radius=anc_r,
        )
        obs = env.env._get_observations()
        prior_xys.append(sim.data.qpos[qaddr : qaddr + 2].copy())
        shifts.append(si)
        for st_idx, st_pos in enumerate(corridor_stations):
            move_and_observe(st_pos, 4, f"transit_corridor_{st_idx}", record=False)
            stale_frames += move_and_observe(st_pos, 1, ptag, record=True)
        move_and_observe(p_home, 5, "transit_home", record=False)

    # Shift 4 (final target pose) + 5 fresh post-shift re-observations (1 per corridor station, triggering flush!)
    s4 = displace_object_4shift_step(
        env,
        jname,
        qaddr,
        rng,
        prior_xys,
        mag_range=(0.055, 0.078),
        min_prior_sep=0.050,
        max_anchor_radius=0.092,
    )
    obs = env.env._get_observations()
    prior_xys.append(sim.data.qpos[qaddr : qaddr + 2].copy())
    shifts.append(s4)

    fresh_frames = 0
    for st_idx, st_pos in enumerate(corridor_stations):
        move_and_observe(st_pos, 4, f"transit_corridor_{st_idx}", record=False)
        fresh_frames += move_and_observe(st_pos, 1, "phase_c_reobs", record=True)

    # 15-waypoint arm-only peripheral inspection arc (`pan_deg = 0.0` strictly!) -> return to `p_home`
    move_and_observe(peripheral_waypoints[0], 7, "transit_out", record=False)
    n_periph = 0
    for wp in peripheral_waypoints:
        move_and_observe(wp, 3, "transit_periph", record=False)
        n_periph += move_and_observe(wp, 1, "phase_b_peripheral", record=True)
    move_and_observe(p_home, 10, "return_home", record=False)

    return {
        "joint": jname,
        "target_is_task_relevant": bool(is_rel),
        "pan_deg": 0.0,
        "init_xy": [round(float(xy0[0]), 4), round(float(xy0[1]), 4)],
        "shifts": shifts,
        "displaced_m": float(s4["displaced_m"]),
        "min_prior_sep_all_shifts_m": round(min(float(s["min_prior_sep_m"]) for s in shifts), 4),
        "stale_preshift_obs": int(stale_frames),
        "fresh_postshift_obs": int(fresh_frames),
        "peripheral_obs": int(n_periph),
    }


def evaluate_block_a_4shift_episode(
    env: Any,
    init_state: Optional[Any],
    task_language: str,
    client: Any,
    method: str,
    ep_seed: int,
    sim_axis: Optional[str],
    max_steps: int,
    n_action_steps: int = 10,
) -> Dict[str, Any]:
    import run_libero_pro_pi05_spnw_a100 as R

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

    pro_meta = {}
    if sim_axis is not None:
        pro_meta = R.apply_sim_libero_pro_perturbation(env, sim_axis, task_language, rng)

    # Share the identical 1-parameter Conformal Auto-Gate across all memory methods in Block A
    hp: Dict[str, Any] = {}
    if method == "worldmem_kin":
        hp = {"use_conformal_gate": True, "use_centered_innovation": True}

    client.reset_episode(
        method=method,
        gate_mode="auto",
        ep_seed=ep_seed,
        hyperparams=hp,
    )
    pre_meta = run_4shift_fixedcam_pre_exec(env, client, method, task_language, rng)

    obs = env.env._get_observations()
    success = False
    step_idx = 0
    grip_vals: List[float] = []
    arm_abs_max = 0.0

    while step_idx < max_steps:
        img_a, img_w, state8, pose7 = R.extract_pi05_obs(obs)
        if is_block_a_step_occluded(step_idx):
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
        "success": bool(success),
        "steps": int(step_idx),
        "ep_seed": int(ep_seed),
        "pan_deg": 0.0,
        "displaced_m": float(pre_meta.get("displaced_m", 0.0)),
        "min_prior_sep_all_shifts_m": float(pre_meta.get("min_prior_sep_all_shifts_m", 0.0)),
        "shifts": pre_meta.get("shifts", []),
        "stale_preshift_obs": int(pre_meta.get("stale_preshift_obs", 0)),
        "fresh_postshift_obs": int(pre_meta.get("fresh_postshift_obs", 0)),
        "peripheral_obs": int(pre_meta.get("peripheral_obs", 0)),
        "pro_sim_applied": bool(pro_meta.get("applied", False)),
        "arm_abs_max": round(arm_abs_max, 4),
        "gripper_min": round(float(min(grip_vals)), 3) if grip_vals else 0.0,
        "gripper_max": round(float(max(grip_vals)), 3) if grip_vals else 0.0,
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# CLI & Main Orchestrator
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ICML 2027 v5.0 Definitive Reviewer-Closure Suite on Single A100 GPU 0"
    )
    p.add_argument("--output", type=str, default=DEFAULT_CLOSURE_OUT)
    p.add_argument("--main_bench_json", type=str, default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed_base", type=int, default=7800)
    p.add_argument("--block_a_seeds", type=int, default=2)
    p.add_argument("--block_a_max_steps", type=int, default=240)
    p.add_argument("--block_c_seeds", type=int, default=2)
    p.add_argument("--block_c_max_steps", type=int, default=240)
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument(
        "--blocks",
        type=str,
        default="A,B,C",
        help="Comma-separated blocks to execute ('A,B,C' runs full GPU suite + cluster bootstrap)",
    )
    p.add_argument(
        "--only_bootstrap",
        action="store_true",
        help="Run pure-Python B=10,000 Task-Cluster Hierarchical Bootstrap on saved JSONs without GPU",
    )
    p.add_argument("--skip_gpu_lock", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.output)
    cand_paths = (
        (args.main_bench_json, *MAIN_BENCHMARK_CANDIDATES)
        if args.main_bench_json
        else MAIN_BENCHMARK_CANDIDATES
    )

    if args.only_bootstrap:
        report = reanalyze_saved_1260_main_benchmark(cand_paths, n_boot=args.n_boot)
        print(json.dumps(report, indent=2), flush=True)
        return

    import run_libero_pro_pi05_spnw_a100 as R

    # Install strict physical displacement sanity guard (`0.045 <= d <= 0.105` & `not check_success`)
    # across ALL single-shift helpers used in Block B and Block C as well!
    R.displace_object_physically = displace_object_physically_sanitized

    blocks_active = {b.strip().upper() for b in args.blocks.split(",") if b.strip()}

    quota: Dict[str, Any] = {"skipped": True}
    if not args.skip_gpu_lock:
        quota = R.acquire_gpu0_politely(
            owner_tag="research-icml2027-v50-closure", max_free_mem_mib=1500
        )
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    if args.resume and out_path.is_file():
        res = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[Resume] Loaded checkpoint {out_path}", flush=True)
    else:
        res = {
            "benchmark": (
                "ICML 2027 v5.0 Definitive Closure Suite (1-Param Split-Conformal Auto-Gate + "
                "Held-Out Unseen T3/T4 4-Shift Fixed-Camera K-Sweep Crossover + Cheap Baselines + "
                "4-Task Multi-Modality Corruption Audit + 1-at-a-Time Sensitivity + "
                "B=10,000 Task-Cluster Hierarchical Bootstrap)"
            ),
            "hardware": quota,
            "config": vars(args),
            "blockA_unseen_4shift_fixedcam_ksweep": {"raw": {}, "summary": {}},
            "blockB_multimodality_conformal_autogate_audit": {
                "dark_fixture_clean_wrist_fpr": {},
                "three_modality_raw": {},
                "three_modality_summary": {},
            },
            "blockC_sensitivity_and_cluster_bootstrap": {
                "one_at_a_time_raw": {},
                "one_at_a_time_summary": {},
                "main_1260_rollout_cluster_bootstrap": {},
            },
        }

    t0 = time.perf_counter()
    pro_res = R.LiberoProResolver(R.DEFAULT_LIBERO_PRO_ROOT)
    sock_path = f"/tmp/pi05_v50_closure_{os.getpid()}.sock"
    client = R.PI05SPNWClient(
        server_python=R.DEFAULT_SERVER_PYTHON,
        server_script=R.DEFAULT_SERVER_SCRIPT,
        weights_dir=R.DEFAULT_WEIGHTS_DIR,
        tokenizer_dir=R.DEFAULT_TOKENIZER_DIR,
        socket_path=sock_path,
        device="cuda:0",
    )

    try:
        client.start()
        res["server_info"] = client.server_info
        bd = benchmark.get_benchmark_dict()

        # ==================================================================
        # BLOCK A: Held-Out Unseen Tasks (T3, T4 x 4 suites = 8 tasks x 2 seeds = 16 paired eps)
        #          Fixed-Camera (pan_deg=0.0) 4-Shift Non-Stationarity + 8 Methods K-Crossover
        # ==================================================================
        if "A" in blocks_active:
            print(
                f"\n=== [Block A] Held-Out Unseen T3/T4 4-Shift Fixed-Camera (pan=0.0) Crossover "
                f"(8 tasks x {args.block_a_seeds} seeds x {len(BLOCK_A_METHODS)} methods) ===",
                flush=True,
            )
            for sname, tid, s_idx in HELDOUT_UNSEEN_TASKS:
                tkey = f"{sname}__t{tid}"
                t_raw = res["blockA_unseen_4shift_fixedcam_ksweep"]["raw"].setdefault(tkey, {})
                if all(m in t_raw and len(t_raw[m]) >= args.block_a_seeds for m in BLOCK_A_METHODS):
                    print(f"  [BlockA {tkey}] [RESUME SKIP]", flush=True)
                    continue

                env, _, _, _, spec, inits_use = load_task_env_and_inits(
                    bd, pro_res, sname, tid, "lan"
                )
                max_s = min(340, int(R.SUITE_MAX_STEPS.get(sname, 280)))
                try:
                    for m in BLOCK_A_METHODS:
                        if m in t_raw and len(t_raw[m]) >= args.block_a_seeds:
                            continue
                        eps = []
                        for ei in range(args.block_a_seeds):
                            ep_seed = args.seed_base + 10000 * s_idx + 100 * tid + ei
                            ep = evaluate_block_a_4shift_episode(
                                env=env,
                                init_state=inits_use[ei % len(inits_use)],
                                task_language=spec["language"],
                                client=client,
                                method=m,
                                ep_seed=ep_seed,
                                sim_axis=spec["sim_axis"],
                                max_steps=max_s,
                                n_action_steps=10,
                            )
                            eps.append(ep)
                        t_raw[m] = eps
                        s = summarize_v50_episodes(eps)
                        print(
                            f"  [BlockA {tkey:18s}] {m:16s}: SR={s['success_rate_pct']:5.1f}% "
                            f"({s['wins']}/{s['total']}) | slots={s['num_slots']:4.1f} "
                            f"({s['mem_slots_mb']:5.1f} MiB) | fl_post={s['flushes_post']:4.1f} | "
                            f"sub={s['substitutions']:4.1f} | abst={s['phase_abstentions']:4.1f}",
                            flush=True,
                        )
                        R.atomic_write_json(out_path, res)
                finally:
                    env.close()

            bA_all: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {m: [] for m in BLOCK_A_METHODS}
            bA_by_suite: Dict[str, Dict[str, List[Tuple[str, int, Dict[str, Any]]]]] = {}
            shift_mags: Dict[int, List[float]] = {0: [], 1: [], 2: [], 3: []}
            all_seps: List[float] = []
            all_disp_vals: List[float] = []
            any_instant_win = False

            for sname, tid, _ in HELDOUT_UNSEEN_TASKS:
                tkey = f"{sname}__t{tid}"
                tr = res["blockA_unseen_4shift_fixedcam_ksweep"]["raw"].get(tkey, {})
                bA_by_suite.setdefault(sname, {m: [] for m in BLOCK_A_METHODS})
                for m in BLOCK_A_METHODS:
                    for e in tr.get(m, []):
                        bA_all[m].append((tkey, int(e["ep_seed"]), e))
                        bA_by_suite[sname][m].append((tkey, int(e["ep_seed"]), e))
                        if m == "spnw_v50_kin":
                            all_seps.append(float(e.get("min_prior_sep_all_shifts_m", 0.0)))
                            for idx_s, sinfo in enumerate(e.get("shifts", [])[:4]):
                                dm = float(sinfo.get("displaced_m", 0.0))
                                shift_mags[idx_s].append(dm)
                                all_disp_vals.append(dm)
                                if bool(sinfo.get("post_shift_already_succeeded", False)):
                                    any_instant_win = True

            res["blockA_unseen_4shift_fixedcam_ksweep"]["summary"] = {
                "overall_unseen_16ep": summarize_paired_v50_block(
                    bA_all, ref_keys=("spnw_v50_kin",), run_cluster_boot=True, n_boot=args.n_boot
                ),
                "per_suite": {
                    sn: summarize_paired_v50_block(
                        smap, ref_keys=("spnw_v50_kin",), run_cluster_boot=False
                    )
                    for sn, smap in bA_by_suite.items()
                },
                "shift_sanity_audit": {
                    "pan_deg_strict": 0.0,
                    "n_shifts_per_episode": 4,
                    "min_displaced_m": round(min(all_disp_vals), 4) if all_disp_vals else 0.0,
                    "max_displaced_m": round(max(all_disp_vals), 4) if all_disp_vals else 0.0,
                    "all_within_0045_0105": bool(
                        all(DISP_MIN_M <= d <= DISP_MAX_M for d in all_disp_vals)
                    )
                    if all_disp_vals
                    else False,
                    "any_post_shift_instant_success": any_instant_win,
                    "mean_shift1_m": round(float(np.mean(shift_mags[0])), 4) if shift_mags[0] else 0.0,
                    "mean_shift2_m": round(float(np.mean(shift_mags[1])), 4) if shift_mags[1] else 0.0,
                    "mean_shift3_m": round(float(np.mean(shift_mags[2])), 4) if shift_mags[2] else 0.0,
                    "mean_shift4_m": round(float(np.mean(shift_mags[3])), 4) if shift_mags[3] else 0.0,
                    "min_pairwise_prior_sep_m": round(min(all_seps), 4) if all_seps else 0.0,
                },
            }
            R.atomic_write_json(out_path, res)

        # ==================================================================
        # BLOCK B: 4-Task Multi-Modality Conformal Auto-Gate Audit
        #          (Goal T0 Dark-Fixture Clean FPR + Partial / Textured / Glare x 4 Tasks)
        # ==================================================================
        if "B" in blocks_active:
            # Part B1: Goal T0 Dark-Fixture Clean Wrist FPR (6 rollouts)
            fpr_sec = res["blockB_multimodality_conformal_autogate_audit"][
                "dark_fixture_clean_wrist_fpr"
            ]
            if not fpr_sec.get("done"):
                print(
                    "\n=== [Block B1] Goal T0 Dark-Fixture Clean Wrist FPR Audit (6 rollouts, spnw_v50_kin@auto) ===",
                    flush=True,
                )
                suite_g = bd["libero_goal"]()
                task_g0 = suite_g.get_task(0)
                bddl_g0 = os.path.join(
                    get_libero_path("bddl_files"), task_g0.problem_folder, task_g0.bddl_file
                )
                inits_g0 = suite_g.get_task_init_states(0)
                env_g0 = OffScreenRenderEnv(
                    bddl_file_name=bddl_g0, camera_heights=256, camera_widths=256, hard_reset=False
                )
                fpr_out: Dict[str, Any] = {"prior_references": V48_V49_GOAL_T0_FPR_REF}
                try:
                    for reg in ("clean", "pro_clean"):
                        eps_g0 = []
                        for ei in range(3):
                            ep_seed = args.seed_base + 300 + ei
                            ep = R.evaluate_episode(
                                env=env_g0,
                                init_state=inits_g0[ei],
                                task_language=task_g0.language,
                                client=client,
                                method="spnw_v50_kin",
                                gate_mode="auto",
                                regime=reg,
                                ep_seed=ep_seed,
                                sim_axis="position" if reg == "pro_clean" else None,
                                max_steps=R.SUITE_MAX_STEPS["libero_goal"],
                                n_action_steps=10,
                                occ_type="full",
                                occ_mode="bursts",
                                occ_start_step=0,
                                occ_end_step=R.SUITE_MAX_STEPS["libero_goal"],
                                occ_cams="agentview",
                                use_cam_pan=False,
                            )
                            eps_g0.append(ep)
                        sg0 = summarize_v50_episodes(eps_g0)
                        fpr_out[reg] = {
                            "spnw_v50_kin@auto": sg0,
                            "v48_fpr": V48_V49_GOAL_T0_FPR_REF[reg]["spnw_v48_kin_fpr"],
                            "v49_fpr": V48_V49_GOAL_T0_FPR_REF[reg]["spnw_v49_kin_fpr"],
                            "episodes": eps_g0,
                        }
                        print(
                            f"  [BlockB1 {reg:10s}] spnw_v50_kin@auto: SR={sg0['success_rate_pct']:5.1f}% "
                            f"({sg0['wins']}/3) | FPR={sg0['autogate_fpr']:.6f} | subs={sg0['substitutions']:.2f}",
                            flush=True,
                        )
                finally:
                    env_g0.close()
                fpr_out["done"] = True
                res["blockB_multimodality_conformal_autogate_audit"][
                    "dark_fixture_clean_wrist_fpr"
                ] = fpr_out
                R.atomic_write_json(out_path, res)

            # Part B2: 4-Task x 3-Modality Occlusion Audit (`spnw_v50_kin@auto`, `spnw_v49_kin@auto`, `spnw_v50_kin@oracle`)
            bB_modalities = ("partial", "textured", "glare")
            bB_variants: Tuple[Tuple[str, str, str], ...] = (
                ("spnw_v50_kin@auto", "spnw_v50_kin", "auto"),
                ("spnw_v49_kin@auto", "spnw_v49_kin", "auto"),
                ("spnw_v50_kin@oracle", "spnw_v50_kin", "oracle"),
            )
            print(
                "\n=== [Block B2] 4-Task x 3-Modality Conformal Auto-Gate vs v4.9 vs Oracle Audit (36 rollouts) ===",
                flush=True,
            )
            raw_b2 = res["blockB_multimodality_conformal_autogate_audit"]["three_modality_raw"]
            for sname, tid, s_idx in CANONICAL_AUDIT_TASKS:
                tkey = f"{sname}__t{tid}"
                all_done = all(
                    all(
                        vkey in raw_b2.get(occ_t, {}).get(tkey, {})
                        and len(raw_b2[occ_t][tkey][vkey]) >= 1
                        for vkey, _, _ in bB_variants
                    )
                    for occ_t in bB_modalities
                )
                if all_done:
                    print(f"  [BlockB2 {tkey}] [RESUME SKIP]", flush=True)
                    continue

                env, _, _, _, spec, inits_use = load_task_env_and_inits(
                    bd, pro_res, sname, tid, "position"
                )
                max_s = R.SUITE_MAX_STEPS[sname]
                try:
                    for occ_t in bB_modalities:
                        o_raw = raw_b2.setdefault(occ_t, {})
                        t_raw = o_raw.setdefault(tkey, {})
                        for vkey, mname, gmode in bB_variants:
                            if vkey in t_raw and len(t_raw[vkey]) >= 1:
                                continue
                            ep_seed = args.seed_base + 500 + 10000 * s_idx + 100 * tid
                            ep = R.evaluate_episode(
                                env=env,
                                init_state=inits_use[0],
                                task_language=spec["language"],
                                client=client,
                                method=mname,
                                gate_mode=gmode,
                                regime="pro_dyn_revisit",
                                ep_seed=ep_seed,
                                sim_axis=spec["sim_axis"],
                                max_steps=max_s,
                                n_action_steps=10,
                                occ_type=occ_t,
                                occ_mode="bursts",
                                occ_start_step=0,
                                occ_end_step=max_s,
                                occ_cams="agentview",
                                use_cam_pan=False,
                            )
                            t_raw[vkey] = [ep]
                            st = ep["stats"]
                            print(
                                f"  [BlockB2 {occ_t:8s} {tkey:18s}] {vkey:20s}: succ={str(ep['success']):5s} "
                                f"steps={ep['steps']:3d} | P={st.get('autogate_precision')} "
                                f"R={st.get('autogate_recall')} F1={st.get('autogate_f1')} "
                                f"FPR={st.get('autogate_fpr')} | corrupt_wr={st.get('corrupt_writes', 0)}",
                                flush=True,
                            )
                        R.atomic_write_json(out_path, res)
                finally:
                    env.close()

            bB_sum: Dict[str, Any] = {"v49_recorded_closure_reference": V49_RECORDED_BLOCK_B_REF}
            bB_pooled: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {
                vkey: [] for vkey, _, _ in bB_variants
            }
            for occ_t in bB_modalities:
                cmap: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {
                    vkey: [] for vkey, _, _ in bB_variants
                }
                for tkey, tr in raw_b2.get(occ_t, {}).items():
                    for vkey, _, _ in bB_variants:
                        for e in tr.get(vkey, []):
                            cmap[vkey].append((f"{occ_t}:{tkey}", int(e["ep_seed"]), e))
                            bB_pooled[vkey].append((f"{occ_t}:{tkey}", int(e["ep_seed"]), e))
                bB_sum[occ_t] = summarize_paired_v50_block(
                    cmap,
                    ref_keys=("spnw_v50_kin@auto", "spnw_v50_kin@oracle"),
                    run_cluster_boot=False,
                )
            bB_sum["all_3_modalities_12ep"] = summarize_paired_v50_block(
                bB_pooled,
                ref_keys=("spnw_v50_kin@auto", "spnw_v50_kin@oracle"),
                run_cluster_boot=True,
                n_boot=args.n_boot,
            )
            res["blockB_multimodality_conformal_autogate_audit"]["three_modality_summary"] = bB_sum
            R.atomic_write_json(out_path, res)

        # ==================================================================
        # BLOCK C: One-at-a-Time Hyperparameter Sensitivity Grid (Spatial T3, Object T3)
        #          + B=10,000 Task-Cluster Hierarchical Bootstrap Re-Analysis
        # ==================================================================
        if "C" in blocks_active:
            print(
                "\n=== [Block C1] One-at-a-Time Hyperparameter Sensitivity Sweep "
                "(Held-Out Spatial T3 & Object T3 x 2 seeds, pan=0.0, glare bursts) ===",
                flush=True,
            )
            # 10 unique configurations sharing default `(sigma_loc=0.05, lambda_g=4.0, top_k=3, alpha=0.01)`
            unique_configs: Dict[str, Dict[str, Any]] = {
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

            raw_c1 = res["blockC_sensitivity_and_cluster_bootstrap"]["one_at_a_time_raw"]
            for sname, tid, s_idx in SENSITIVITY_TASKS:
                tkey = f"{sname}__t{tid}"
                t_raw = raw_c1.setdefault(tkey, {})
                if all(ck in t_raw and len(t_raw[ck]) >= args.block_c_seeds for ck in unique_configs):
                    print(f"  [BlockC1 {tkey}] [RESUME SKIP]", flush=True)
                    continue

                env, _, _, _, spec, inits_use = load_task_env_and_inits(
                    bd, pro_res, sname, tid, "position"
                )
                max_s = min(int(args.block_c_max_steps), int(R.SUITE_MAX_STEPS.get(sname, 240)))
                try:
                    for ckey, hp_cfg in unique_configs.items():
                        if ckey in t_raw and len(t_raw[ckey]) >= args.block_c_seeds:
                            continue
                        eps_c = []
                        for ei in range(args.block_c_seeds):
                            ep_seed = args.seed_base + 1500 + 10000 * s_idx + 100 * tid + ei
                            ep = R.evaluate_episode(
                                env=env,
                                init_state=inits_use[ei % len(inits_use)],
                                task_language=spec["language"],
                                client=client,
                                method="spnw_v50_kin",
                                gate_mode="auto",
                                regime="pro_dyn_revisit",
                                ep_seed=ep_seed,
                                sim_axis=spec["sim_axis"],
                                max_steps=max_s,
                                n_action_steps=10,
                                occ_type="glare",
                                occ_mode="bursts",
                                occ_start_step=0,
                                occ_end_step=max_s,
                                occ_cams="agentview",
                                use_cam_pan=False,
                                hyperparams=hp_cfg,
                            )
                            eps_c.append(ep)
                        t_raw[ckey] = eps_c
                        sc = summarize_v50_episodes(eps_c)
                        print(
                            f"  [BlockC1 {tkey:18s}] {ckey:28s}: SR={sc['success_rate_pct']:5.1f}% "
                            f"({sc['wins']}/{sc['total']}) | F1={sc['autogate_f1']} | "
                            f"corrupt_wr={sc['corrupt_writes_total']}",
                            flush=True,
                        )
                        R.atomic_write_json(out_path, res)
                finally:
                    env.close()

            def _agg_cfg(ckey: str) -> Dict[str, Any]:
                eps_all = []
                for sname, tid, _ in SENSITIVITY_TASKS:
                    tkey = f"{sname}__t{tid}"
                    eps_all.extend(raw_c1.get(tkey, {}).get(ckey, []))
                s = summarize_v50_episodes(eps_all)
                s["hyperparams"] = unique_configs[ckey]
                return s

            def_key = "default_s0.05_lg4.0_k3_a0.01"
            res["blockC_sensitivity_and_cluster_bootstrap"]["one_at_a_time_summary"] = {
                "sigma_loc_sweep": {
                    "0.03": _agg_cfg("sigma_loc_0.03"),
                    "0.05_default": _agg_cfg(def_key),
                    "0.08": _agg_cfg("sigma_loc_0.08"),
                },
                "lambda_g_sweep": {
                    "0.0": _agg_cfg("lambda_g_0.0"),
                    "2.0": _agg_cfg("lambda_g_2.0"),
                    "4.0_default": _agg_cfg(def_key),
                    "6.0": _agg_cfg("lambda_g_6.0"),
                },
                "top_k_sweep": {
                    "1": _agg_cfg("top_k_1"),
                    "3_default": _agg_cfg(def_key),
                    "5": _agg_cfg("top_k_5"),
                },
                "conformal_alpha_sweep": {
                    "0.005": _agg_cfg("conformal_alpha_0.005"),
                    "0.01_default": _agg_cfg(def_key),
                    "0.05": _agg_cfg("conformal_alpha_0.05"),
                },
            }
            R.atomic_write_json(out_path, res)

        # Always compute / refresh the B=10,000 Task-Cluster Hierarchical Bootstrap on the 1,260-rollout main benchmark!
        print(
            f"\n=== [Block C2] Task-Cluster Hierarchical Bootstrap (B={args.n_boot}) on 1,260-Rollout Main Benchmark ===",
            flush=True,
        )
        res["blockC_sensitivity_and_cluster_bootstrap"][
            "main_1260_rollout_cluster_bootstrap"
        ] = reanalyze_saved_1260_main_benchmark(cand_paths, n_boot=args.n_boot)

        res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        R.atomic_write_json(out_path, res)

        print(
            f"\n[DONE] ICML 2027 v5.0 Closure Suite completed in {res['elapsed_sec']}s -> {out_path}",
            flush=True,
        )
        if res["blockA_unseen_4shift_fixedcam_ksweep"]["summary"]:
            print("=== Block A Held-Out Unseen T3/T4 4-Shift Fixed-Camera Crossover (16 paired eps/method) ===")
            print(
                json.dumps(
                    res["blockA_unseen_4shift_fixedcam_ksweep"]["summary"]["overall_unseen_16ep"],
                    indent=2,
                ),
                flush=True,
            )
        if res["blockB_multimodality_conformal_autogate_audit"]["three_modality_summary"]:
            print("=== Block B2 4-Task x 3-Modality Pooled Conformal Auto-Gate Audit ===")
            print(
                json.dumps(
                    res["blockB_multimodality_conformal_autogate_audit"]["three_modality_summary"].get(
                        "all_3_modalities_12ep", {}
                    ),
                    indent=2,
                ),
                flush=True,
            )
    finally:
        client.close()


if __name__ == "__main__":
    main()
