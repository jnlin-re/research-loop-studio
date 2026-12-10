#!/usr/bin/env python3
"""
ICML 2027 Track 1 — v4.9 Closure Suite (Single A100 GPU 0, <= 9.5 min)
======================================================================
Executes all 5 targeted experimental blocks inside ONE shared PI0.5 server session
under polite single-A100 GPU 0 locking (`research-icml2027-v49-closure`):

  Block A (6 rollouts):
    `Goal T0` (`libero_goal` Task 0) Dark-Fixture Clean Wrist FPR Audit (`clean` x 3 seeds +
    `pro_clean` x 3 seeds, `spnw_v49_kin@auto`), comparing directly against `v4.8`'s
    `2.50% / 6.69%` clean wrist false-positive rates.

  Block B (24 rollouts):
    3-Modality Occlusion Auto-Gate vs. Oracle-Gate Audit (`partial` 59.4%, `textured` 75%
    checkerboard, `glare` 62.5% specular core + chromatic lens-flare halo across
    `Spatial T0, Object T0, Goal T1, LIBERO-10 T0` — running BOTH `spnw_v49_kin@auto` and
    `spnw_v49_kin@oracle` on all 3 modalities = 24 rollouts, reporting block-level
    Precision, Recall, F1, FPR, and paired SR `[b:c]`).

  Block C (12 rollouts):
    Zero-Split Landmark Preservation Check on `PRO-Lan` (`pro_dyn_revisit`,
    `Spatial T0, Object T0, Goal T1, LIBERO-10 T0` x 3 seeds, `spnw_v49_kin@auto`), verifying
    the single unified `kappa_tie = 0.25` (`recency_eta = 0.0`) preserves `>= 75%` SR.

  Block D (54 rollouts):
    3-Shift Sustained Non-Stationarity (`pro_multishift_revisit`, `axis=position`) across
    6 tasks spanning all 4 suites (`Spatial T0, T1`, `Object T0, T1`, `Goal T1`, `LIBERO-10 T0`)
    x 3 paired seeds = N = 18 paired rollouts/method x 3 methods (`no_mem`, `worldmem_kin`,
    `spnw_v49_kin` = 54 rollouts):
      Epoch 0 (10 obs across `p_home` and `p_hover`) -> Shift 1 (5.5-7.5 cm) + Epoch 1 (8 obs)
      -> Shift 2 (6.0-8.0 cm, separated >= 6.0 cm from prior poses) + Epoch 2 (8 obs)
      -> Shift 3 (6.0-8.0 cm to final reachable pose, separated >= 6.0 cm from all 3 prior poses)
      + 3 fresh post-shift re-observations (2 at `p_home`, 1 at `p_hover`)
      + 20-step 70-deg-panned peripheral excursion -> occluded closed-loop `exec`.

  Block E (Zero-Extra-Cost Real MuJoCo Simulator Frame Capture):
    On `Spatial T0` seed 0 under `textured` 75% checkerboard + physical shift + peripheral
    excursion (`no_mem`, `worldmem_kin`, `spnw_v49_kin`), saves upright `(256, 256, 3)` RGB PNGs
    at all 5 milestones (`t_init`, `t_shift`, `t_excur`, `t_occ` [checkerboard `agentview`,
    ground-truth `agentview_gt`, `wrist`], `t_final` [ground-truth `agentview`, `wrist`]) +
    `manifest.json` into `--gallery_dir /home/linjunnuo/research/outputs/sim_frames/icml_spnw`.
"""
from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import json
import math
import sys
import time
import zlib
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, "/home/linjunnuo/research/LIBERO-PRO")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import run_libero_pro_pi05_spnw_a100 as R

CANONICAL_TASKS: Tuple[Tuple[str, int, int], ...] = (
    ("libero_spatial", 0, 0),
    ("libero_object", 0, 1),
    ("libero_goal", 1, 2),
    ("libero_10", 0, 3),
)

MULTISHIFT_TASKS: Tuple[Tuple[str, int, int], ...] = (
    ("libero_spatial", 0, 0),
    ("libero_spatial", 1, 0),
    ("libero_object", 0, 1),
    ("libero_object", 1, 1),
    ("libero_goal", 1, 2),
    ("libero_10", 0, 3),
)

DEFAULT_CLOSURE_OUT = "/home/linjunnuo/research/outputs/a100_icml2027_v49_closure.json"
DEFAULT_GALLERY_DIR = "/home/linjunnuo/research/outputs/sim_frames/icml_spnw"

V48_GOAL_T0_FPR_REF = {
    "clean": {"spnw_v48_kin_fpr": 0.024972, "spnw_v48_kin_sr_pct": 66.67, "fp_blocks": 179, "tn_blocks": 6989},
    "pro_clean": {"spnw_v48_kin_fpr": 0.066860, "spnw_v48_kin_sr_pct": 100.0, "fp_blocks": 368, "tn_blocks": 5136},
}


# ---------------------------------------------------------------------------
# Lossless Upright RGB PNG Writer (PIL with stdlib zlib fallback)
# ---------------------------------------------------------------------------
def save_rgb_png(path: Path, img_u8: np.ndarray) -> None:
    arr = np.ascontiguousarray(img_u8, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        Image.fromarray(arr).save(str(path), format="PNG")
        return
    except Exception:
        pass

    h, w, c = arr.shape
    if c != 3:
        raise ValueError(f"Expected HxWx3 RGB uint8 image, got shape={arr.shape}")
    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


# ---------------------------------------------------------------------------
# Paired Block Statistical Aggregator
# ---------------------------------------------------------------------------
def summarize_paired_block(
    cell_eps: Dict[str, List[Tuple[str, int, Dict[str, Any]]]],
    ref_keys: Sequence[str] = ("spnw_v49_kin", "spnw_v49_kin@auto"),
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for mkey, tagged in cell_eps.items():
        eps = [e for _, _, e in tagged]
        summ = R.summarize_episodes(eps)
        total_sim_steps = sum(int(e["steps"]) for e in eps)
        wins = summ["wins"]
        summ["total_sim_steps"] = total_sim_steps
        summ["sim_steps_per_clean_traj"] = round(total_sim_steps / float(wins), 1) if wins > 0 else None
        # Explicit top-level convenience aliases matching paper tables
        summ["mem_slots_mb"] = summ.get("mean_mem_slots_mb", 0.0)
        summ["num_slots"] = summ.get("mean_num_slots", 0.0)
        summ["flushes_post"] = summ.get("mean_flushes_post", 0.0)
        summ["substitutions"] = summ.get("mean_substitutions", 0.0)
        summ["phase_abstentions"] = summ.get("mean_phase_abstentions", 0.0)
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
                pvals[ok] = R.mcnemar_exact_p(rseq, oseq)
                bc[ok] = [b, c]
        out[ref_k]["mcnemar_exact_p_vs_others"] = pvals
        out[ref_k]["mcnemar_holm_p_vs_others"] = R.holm_bonferroni(pvals)
        out[ref_k]["mcnemar_bc_counts"] = bc
    return out


# ---------------------------------------------------------------------------
# Task Environment Helper & Camera Pan Reset
# ---------------------------------------------------------------------------
def reset_agentview_pan_if_modified(env: Any) -> None:
    if hasattr(env, "_spnw_base_agentview_quat"):
        try:
            sim = env.env.sim
            cid = sim.model.camera_name2id("agentview")
            sim.model.cam_quat[cid] = env._spnw_base_agentview_quat.copy()
            sim.forward()
        except Exception:
            pass


def set_agentview_pan(env: Any, yaw_deg: float, use_cam_pan: bool = True) -> None:
    if not use_cam_pan:
        return
    sim = env.env.sim
    model = sim.model
    try:
        cid = model.camera_name2id("agentview")
    except Exception:
        return
    if not hasattr(env, "_spnw_base_agentview_quat"):
        env._spnw_base_agentview_quat = model.cam_quat[cid].copy()
    base_q = env._spnw_base_agentview_quat.copy()
    if abs(yaw_deg) < 1e-6:
        model.cam_quat[cid] = base_q
    else:
        rad = math.radians(yaw_deg)
        c, s = math.cos(rad / 2.0), math.sin(rad / 2.0)
        w0, x0, y0, z0 = float(base_q[0]), float(base_q[1]), float(base_q[2]), float(base_q[3])
        q_new = np.array(
            [
                c * w0 - s * z0,
                c * x0 - s * y0,
                c * y0 + s * x0,
                c * z0 + s * w0,
            ],
            dtype=np.float64,
        )
        model.cam_quat[cid] = q_new / max(float(np.linalg.norm(q_new)), 1e-8)
    sim.forward()


def load_task_env_and_inits(
    bd: Any, pro_res: R.LiberoProResolver, suite_name: str, tid: int, axis: str
):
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


# ---------------------------------------------------------------------------
# Block D: 3-Shift Sustained Non-Stationarity Protocol (`run_multishift_pre_exec`)
# ---------------------------------------------------------------------------
def displace_object_multishift_step(
    env: Any,
    jname: str,
    qaddr: int,
    rng: np.random.Generator,
    prior_xys: List[np.ndarray],
    mag_range: Tuple[float, float],
    min_prior_sep: float,
    max_anchor_radius: float = 0.108,
) -> Dict[str, Any]:
    """
    Collision-free physical MuJoCo displacement for multi-shift non-stationarity:
      - Step magnitude from current pose `old_xyz[:2]` in `mag_range` (e.g. 5.5-7.5 cm or 6.0-8.0 cm).
      - Post-settle Euclidean XY separation `>= min_prior_sep` from EVERY prior pose in `prior_xys`!
      - Stays strictly inside reachable tabletop workspace bounds (`[-0.29, 0.27] x [-0.33, 0.33]`)
        and bounded rhombus radius around `anchor_xy0 = prior_xys[0]` so PI0.5 can reach the final pose.
      - Verifies 6-step MuJoCo contact settle stability (`|dz| < 0.03 m`).
    """
    sim = env.env.sim
    saved_state = sim.get_state()
    old_xyz = sim.data.qpos[qaddr : qaddr + 3].copy()
    anchor_xy = np.asarray(prior_xys[0], dtype=np.float64)

    other_xys = []
    for oname, oaddr in R.list_free_object_joints(env):
        if oname != jname:
            other_xys.append(sim.data.qpos[oaddr : oaddr + 2].copy())

    x_lo, x_hi = -0.29, 0.27
    y_lo, y_hi = -0.33, 0.33

    # Build candidate (angle, mag) list: 64 seeded random draws + 72 deterministic ring angles
    cand_Polar: List[Tuple[float, float]] = []
    for _ in range(64):
        cand_Polar.append(
            (float(rng.uniform(0.0, 2.0 * math.pi)), float(rng.uniform(mag_range[0], mag_range[1])))
        )
    ring_offset = float(rng.uniform(0.0, 2.0 * math.pi))
    mid_mags = (
        0.5 * (mag_range[0] + mag_range[1]),
        mag_range[0] + 0.25 * (mag_range[1] - mag_range[0]),
        mag_range[0] + 0.80 * (mag_range[1] - mag_range[0]),
    )
    for m_try in mid_mags:
        for k_ang in range(72):
            cand_Polar.append((ring_offset + (2.0 * math.pi * k_ang) / 72.0, float(m_try)))

    search_tiers = (
        (0.082, max_anchor_radius, min_prior_sep),
        (0.058, max_anchor_radius + 0.018, min_prior_sep),
        (0.046, max_anchor_radius + 0.032, max(0.052, min_prior_sep - 0.004)),
    )

    chosen_info: Optional[Dict[str, Any]] = None
    for obs_clear, anc_r, req_sep in search_tiers:
        for ang, mag in cand_Polar:
            cand_xy = np.array(
                [old_xyz[0] + mag * math.cos(ang), old_xyz[1] + mag * math.sin(ang)],
                dtype=np.float64,
            )
            if not (x_lo <= cand_xy[0] <= x_hi and y_lo <= cand_xy[1] <= y_hi):
                continue
            if float(np.linalg.norm(cand_xy - anchor_xy)) > anc_r:
                continue
            # Pre-check candidate separation from all prior object poses (+1.5 mm margin for settle)
            if any(float(np.linalg.norm(cand_xy - pxy)) < (req_sep + 0.001) for pxy in prior_xys):
                continue
            if any(float(np.linalg.norm(cand_xy - oxy)) < obs_clear for oxy in other_xys):
                continue

            sim.set_state(saved_state)
            sim.data.qpos[qaddr : qaddr + 2] = cand_xy
            sim.data.qvel[:] = 0.0
            sim.forward()
            for _ in range(6):
                env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
            new_xyz = sim.data.qpos[qaddr : qaddr + 3].copy()
            disp_xy = float(np.linalg.norm(new_xyz[:2] - old_xyz[:2]))
            dz = abs(float(new_xyz[2] - old_xyz[2]))
            min_sep_settled = min(float(np.linalg.norm(new_xyz[:2] - pxy)) for pxy in prior_xys)
            if dz < 0.03 and disp_xy >= (mag_range[0] - 0.003) and min_sep_settled >= (req_sep - 0.0015):
                chosen_info = {
                    "joint": jname,
                    "old_xy": [round(float(old_xyz[0]), 4), round(float(old_xyz[1]), 4)],
                    "new_xy": [round(float(new_xyz[0]), 4), round(float(new_xyz[1]), 4)],
                    "displaced_m": round(disp_xy, 4),
                    "min_prior_sep_m": round(min_sep_settled, 4),
                    "dist_from_init_m": round(float(np.linalg.norm(new_xyz[:2] - anchor_xy)), 4),
                    "dz_m": round(dz, 4),
                    "stable": True,
                }
                break
        if chosen_info is not None:
            break

    if chosen_info is None:
        # Fallback to single-shift helper so simulation state remains consistent
        sim.set_state(saved_state)
        sim.forward()
        fb = R.displace_object_physically(env, jname, qaddr, rng, mag_range=mag_range, min_clearance=0.055)
        new_xy = np.asarray(fb["new_xy"], dtype=np.float64)
        fb["min_prior_sep_m"] = round(
            min(float(np.linalg.norm(new_xy - pxy)) for pxy in prior_xys), 4
        )
        fb["dist_from_init_m"] = round(float(np.linalg.norm(new_xy - anchor_xy)), 4)
        chosen_info = fb

    return chosen_info


def run_multishift_pre_exec(
    env: Any,
    client: R.PI05SPNWClient,
    method: str,
    task_language: str,
    rng: np.random.Generator,
    use_cam_pan: bool = True,
) -> Dict[str, Any]:
    """
    3-Shift Sustained Non-Stationarity Pre-Execution Protocol (`pro_multishift_revisit`):
      1. Epoch 0: 10 clean observations across `p_home` (5) and `p_hover` (5).
      2. Shift 1 (5.5-7.5 cm) + Epoch 1: 8 observations across `p_home` (4) and `p_hover` (4).
      3. Shift 2 (6.0-8.0 cm, >= 6.0 cm from prior poses) + Epoch 2: 8 obs across `p_home` (4) and `p_hover` (4).
      4. Shift 3 (6.0-8.0 cm to final reachable pose, >= 6.0 cm from all 3 prior poses) +
         3 fresh post-shift re-observations (2 at `p_home`, 1 at `p_hover`).
      5. 20-step 70-deg-panned genuine MuJoCo peripheral arm excursion -> return to `p_home`.
    All `env.step` calls and RNG draws execute identically across `no_mem`, `worldmem_kin`,
    and `spnw_v49_kin`, guaranteeing bit-exact paired simulator state at `exec` step 0!
    """
    obs = env.env._get_observations()
    p_home = obs["robot0_eef_pos"].copy()
    p_hover = p_home + np.array([0.035, 0.020, -0.035], dtype=np.float64)

    peripheral_waypoints = [
        p_home + np.array([-0.18, -0.18, 0.12]),
        p_home + np.array([-0.22, -0.06, 0.16]),
        p_home + np.array([-0.22, 0.10, 0.16]),
        p_home + np.array([-0.18, 0.18, 0.12]),
    ]

    def move_and_observe(tgt_pos: np.ndarray, steps: int, phase_tag: str, record: bool = True) -> int:
        nonlocal obs
        recorded = 0
        for _ in range(steps):
            eef = obs["robot0_eef_pos"]
            delta = np.clip((tgt_pos - eef) * 5.5, -0.85, 0.85)
            obs, _, _, _ = env.step(
                [float(delta[0]), float(delta[1]), float(delta[2]), 0.0, 0.0, 0.0, -1.0]
            )
            if record and method != "no_mem":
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

    # Epoch 0: symmetric 8-step settle + 10 observations across p_home (5) and p_hover (5)
    move_and_observe(p_home, 8, "settle_home", record=False)
    move_and_observe(p_home, 5, "phase_a_init", record=True)
    move_and_observe(p_hover, 8, "transit_hover", record=False)
    move_and_observe(p_hover, 5, "phase_a_init", record=True)
    move_and_observe(p_home, 8, "transit_home", record=False)

    # Shift 1 (5.5-7.5 cm) + Epoch 1 (symmetric settle + 8 obs across p_home and p_hover)
    s1 = displace_object_multishift_step(
        env, jname, qaddr, rng, prior_xys, mag_range=(0.055, 0.075), min_prior_sep=0.055
    )
    obs = env.env._get_observations()
    prior_xys.append(sim.data.qpos[qaddr : qaddr + 2].copy())
    shifts.append(s1)
    move_and_observe(p_home, 8, "settle_home", record=False)
    move_and_observe(p_home, 4, "phase_c_shift1", record=True)
    move_and_observe(p_hover, 8, "transit_hover", record=False)
    move_and_observe(p_hover, 4, "phase_c_shift1", record=True)
    move_and_observe(p_home, 8, "transit_home", record=False)

    # Shift 2 (6.0-8.0 cm, >= 6.0 cm from all prior poses) + Epoch 2 (symmetric settle + 8 obs)
    s2 = displace_object_multishift_step(
        env, jname, qaddr, rng, prior_xys, mag_range=(0.060, 0.080), min_prior_sep=0.060
    )
    obs = env.env._get_observations()
    prior_xys.append(sim.data.qpos[qaddr : qaddr + 2].copy())
    shifts.append(s2)
    move_and_observe(p_home, 8, "settle_home", record=False)
    move_and_observe(p_home, 4, "phase_c_shift2", record=True)
    move_and_observe(p_hover, 8, "transit_hover", record=False)
    move_and_observe(p_hover, 4, "phase_c_shift2", record=True)
    move_and_observe(p_home, 8, "transit_home", record=False)

    # Shift 3 (6.0-8.0 cm to final reachable pose, >= 6.0 cm from all 3 prior poses!)
    # + 3 fresh post-shift re-observations (symmetric settle + 2 at p_home, 1 at p_hover)
    s3 = displace_object_multishift_step(
        env, jname, qaddr, rng, prior_xys, mag_range=(0.060, 0.080), min_prior_sep=0.060
    )
    obs = env.env._get_observations()
    prior_xys.append(sim.data.qpos[qaddr : qaddr + 2].copy())
    shifts.append(s3)
    move_and_observe(p_home, 8, "settle_home", record=False)
    move_and_observe(p_home, 2, "phase_c_reobs", record=True)
    move_and_observe(p_hover, 8, "transit_hover", record=False)
    move_and_observe(p_hover, 1, "phase_c_reobs", record=True)

    # 20-step 70-deg-panned peripheral excursion -> unpan -> return to p_home
    move_and_observe(peripheral_waypoints[0], 10, "transit_out", record=False)
    set_agentview_pan(env, 70.0, use_cam_pan=use_cam_pan)
    n_periph = 0
    for wp in peripheral_waypoints:
        n_periph += move_and_observe(wp, 5, "phase_b_peripheral", record=True)
    set_agentview_pan(env, 0.0, use_cam_pan=use_cam_pan)
    move_and_observe(p_home, 12, "return_home", record=False)

    return {
        "joint": jname,
        "target_is_task_relevant": bool(is_rel),
        "init_xy": [round(float(xy0[0]), 4), round(float(xy0[1]), 4)],
        "shifts": shifts,
        "displaced_m": float(s3["displaced_m"]),
        "min_prior_sep_all_shifts_m": round(min(float(s["min_prior_sep_m"]) for s in shifts), 4),
        "peripheral_obs": int(n_periph),
    }


def evaluate_multishift_episode(
    env: Any,
    init_state: Optional[Any],
    task_language: str,
    client: R.PI05SPNWClient,
    method: str,
    gate_mode: str,
    ep_seed: int,
    sim_axis: Optional[str],
    max_steps: int,
    n_action_steps: int = 10,
    occ_type: str = "full",
    occ_mode: str = "window",
    occ_start_step: int = 0,
    occ_end_step: int = 110,
    occ_cams: str = "agentview",
    gripper_mode: str = "raw",
    use_cam_pan: bool = True,
    hyperparams: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    rng = np.random.default_rng(ep_seed)
    occ_rng = np.random.default_rng(ep_seed + 99991)

    reset_agentview_pan_if_modified(env)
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

    client.reset_episode(
        method=method,
        gate_mode=gate_mode,
        ep_seed=ep_seed,
        hyperparams=hyperparams,
    )
    pre_meta = run_multishift_pre_exec(
        env, client, method, task_language, rng, use_cam_pan=use_cam_pan
    )

    obs = env.env._get_observations()
    success = False
    step_idx = 0
    grip_vals: List[float] = []
    arm_abs_max = 0.0

    while step_idx < max_steps:
        img_a, img_w, state8, pose7 = R.extract_pi05_obs(obs)
        if occ_mode == "long_bursts":
            occ_now = (step_idx >= occ_start_step) and (((step_idx - occ_start_step) % 55) < 42)
        else:
            occ_now = R.is_step_occluded("pro_dyn_revisit", step_idx, occ_mode, occ_start_step, occ_end_step)
        if occ_now:
            img_a_in, img_w_in, oracle_mask = R.apply_occlusion(
                img_a, img_w, occ_type, occ_rng, occ_cams=occ_cams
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
            a_exec = R.format_libero_action(chunk[ti], gripper_mode=gripper_mode)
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
        "displaced_m": float(pre_meta.get("displaced_m", 0.0)),
        "min_prior_sep_all_shifts_m": float(pre_meta.get("min_prior_sep_all_shifts_m", 0.0)),
        "shifts": pre_meta.get("shifts", []),
        "peripheral_obs": int(pre_meta.get("peripheral_obs", 0)),
        "pro_sim_applied": bool(pro_meta.get("applied", False)),
        "arm_abs_max": round(arm_abs_max, 4),
        "gripper_min": round(float(min(grip_vals)), 3) if grip_vals else 0.0,
        "gripper_max": round(float(max(grip_vals)), 3) if grip_vals else 0.0,
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# Block E: Real MuJoCo Simulator 5-Milestone Frame Capture (`pro_dyn_revisit` + `textured`)
# ---------------------------------------------------------------------------
def evaluate_and_capture_gallery_episode(
    env: Any,
    init_state: Optional[Any],
    task_language: str,
    client: R.PI05SPNWClient,
    method: str,
    ep_seed: int,
    sim_axis: Optional[str],
    max_steps: int,
    gallery_dir: Path,
    occ_type: str = "textured",
) -> Dict[str, Any]:
    """
    Execute a real MuJoCo `pro_dyn_revisit` episode under 75% checkerboard (`textured`) occlusion
    and save upright `(256, 256, 3)` RGB PNGs at all 5 milestones:
      - `t_init`:  clean initial workspace (`phase_a_init`)
      - `t_shift`: post-shift workspace after physical displacement (`phase_c_reobs`)
      - `t_excur`: 70-deg-panned side-station peripheral excursion (`phase_b_peripheral`)
      - `t_occ`:   occluded grasp approach (`agentview` with 75% checkerboard + `agentview_gt` + `wrist`)
      - `t_final`: final ground-truth `agentview` + `wrist` + outcome metadata
    """
    rng = np.random.default_rng(ep_seed)
    occ_rng = np.random.default_rng(ep_seed + 99991)

    reset_agentview_pan_if_modified(env)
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

    if sim_axis is not None:
        R.apply_sim_libero_pro_perturbation(env, sim_axis, task_language, rng)

    client.reset_episode(method=method, gate_mode="auto", ep_seed=ep_seed)

    obs = env.env._get_observations()
    home_eef = obs["robot0_eef_pos"].copy()
    peripheral_waypoints = [
        home_eef + np.array([-0.18, -0.18, 0.12]),
        home_eef + np.array([-0.22, -0.06, 0.16]),
        home_eef + np.array([-0.22, 0.10, 0.16]),
        home_eef + np.array([-0.18, 0.18, 0.12]),
    ]

    def move_and_observe(tgt_pos: np.ndarray, steps: int, phase_tag: str, record: bool = True) -> None:
        nonlocal obs
        for _ in range(steps):
            eef = obs["robot0_eef_pos"]
            delta = np.clip((tgt_pos - eef) * 5.5, -0.85, 0.85)
            obs, _, _, _ = env.step(
                [float(delta[0]), float(delta[1]), float(delta[2]), 0.0, 0.0, 0.0, -1.0]
            )
            if record and method != "no_mem":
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

    saved_files: Dict[str, Dict[str, str]] = {}

    def _save_pair(milestone: str, ia: np.ndarray, iw: np.ndarray, extra_gt: Optional[np.ndarray] = None) -> None:
        p_a = gallery_dir / f"{method}_{milestone}_agentview.png"
        p_w = gallery_dir / f"{method}_{milestone}_wrist.png"
        save_rgb_png(p_a, ia)
        save_rgb_png(p_w, iw)
        entry = {"agentview": str(p_a), "wrist": str(p_w)}
        if extra_gt is not None:
            p_gt = gallery_dir / f"{method}_{milestone}_agentview_gt.png"
            save_rgb_png(p_gt, extra_gt)
            entry["agentview_gt"] = str(p_gt)
        # Also write canonical shared aliases on `spnw_v49_kin` for direct figure inclusion
        if method == "spnw_v49_kin":
            save_rgb_png(gallery_dir / f"{milestone}_agentview.png", ia)
            save_rgb_png(gallery_dir / f"{milestone}_wrist.png", iw)
            if extra_gt is not None:
                save_rgb_png(gallery_dir / f"{milestone}_agentview_gt.png", extra_gt)
        saved_files[milestone] = entry

    # 1. `t_init`: 16 pre-shift observations at home_eef
    move_and_observe(home_eef, 16, "phase_a_init", record=True)
    ia_init, iw_init, _, _ = R.extract_pi05_obs(obs)
    _save_pair("t_init", ia_init, iw_init)

    # 2. `t_shift`: physical MuJoCo displacement + 2 post-shift re-observations
    jname, qaddr, _ = R.resolve_target_object_joint(env, task_language)
    disp = R.displace_object_physically(env, jname, qaddr, rng, mag_range=(0.055, 0.075))
    obs = env.env._get_observations()
    move_and_observe(home_eef, 2, "phase_c_reobs", record=True)
    ia_shift, iw_shift, _, _ = R.extract_pi05_obs(obs)
    _save_pair("t_shift", ia_shift, iw_shift)

    # 3. `t_excur`: 20-step 70-deg-panned peripheral excursion (capture at mid-excursion wp[1])
    move_and_observe(peripheral_waypoints[0], 10, "transit_out", record=False)
    set_agentview_pan(env, 70.0, use_cam_pan=True)
    move_and_observe(peripheral_waypoints[0], 5, "phase_b_peripheral", record=True)
    move_and_observe(peripheral_waypoints[1], 5, "phase_b_peripheral", record=True)
    ia_excur, iw_excur, _, _ = R.extract_pi05_obs(obs)
    _save_pair("t_excur", ia_excur, iw_excur)
    move_and_observe(peripheral_waypoints[2], 5, "phase_b_peripheral", record=True)
    move_and_observe(peripheral_waypoints[3], 5, "phase_b_peripheral", record=True)
    set_agentview_pan(env, 0.0, use_cam_pan=True)
    move_and_observe(home_eef, 12, "return_home", record=False)

    # 4. Closed-loop occluded execution: capture `t_occ` during active occluded approach (step 10, fallback step 0)
    obs = env.env._get_observations()
    success = False
    step_idx = 0
    t_occ_step_recorded: Optional[int] = None
    fallback_occ_tuple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    while step_idx < max_steps:
        img_a, img_w, state8, pose7 = R.extract_pi05_obs(obs)
        occ_now = R.is_step_occluded("pro_dyn_revisit", step_idx, "bursts", 0, max_steps)
        if occ_now:
            img_a_in, img_w_in, oracle_mask = R.apply_occlusion(
                img_a, img_w, occ_type, occ_rng, occ_cams="agentview"
            )
            if fallback_occ_tuple is None:
                fallback_occ_tuple = (img_a_in.copy(), img_w_in.copy(), img_a.copy())
            if t_occ_step_recorded is None and step_idx >= 10:
                _save_pair("t_occ", img_a_in, img_w_in, extra_gt=img_a)
                t_occ_step_recorded = int(step_idx)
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
            n_action_steps=10,
            phase_tag="exec",
        )
        chunk = resp["actions"]
        for ti in range(chunk.shape[0]):
            if step_idx >= max_steps:
                break
            a_exec = R.format_libero_action(chunk[ti], gripper_mode="raw")
            obs, _, done, _ = env.step(a_exec.tolist())
            step_idx += 1
            if env.check_success():
                success = True
                break
            if done:
                break
        if success:
            break

    if "t_occ" not in saved_files and fallback_occ_tuple is not None:
        _save_pair("t_occ", fallback_occ_tuple[0], fallback_occ_tuple[1], extra_gt=fallback_occ_tuple[2])
        t_occ_step_recorded = 0

    # 5. `t_final`: ground-truth `agentview` + `wrist` at episode termination
    ia_fin, iw_fin, _, _ = R.extract_pi05_obs(obs)
    _save_pair("t_final", ia_fin, iw_fin)

    stats = client.get_stats()
    return {
        "method": method,
        "success": bool(success),
        "steps": int(step_idx),
        "ep_seed": int(ep_seed),
        "t_occ_step": t_occ_step_recorded,
        "shift_detail": disp,
        "stats": stats,
        "frames": saved_files,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ICML 2027 v4.9 Closure Suite on GPU 0 (<= 9.5 min)")
    p.add_argument("--output", type=str, default=DEFAULT_CLOSURE_OUT)
    p.add_argument("--gallery_dir", type=str, default=DEFAULT_GALLERY_DIR)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed_base", type=int, default=6500)
    p.add_argument("--skip_gpu_lock", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    quota: Dict[str, Any] = {"skipped": True}
    if not args.skip_gpu_lock:
        quota = R.acquire_gpu0_politely(
            owner_tag="research-icml2027-v49-closure", max_free_mem_mib=1500
        )
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    out_path = Path(args.output)
    gallery_dir = Path(args.gallery_dir)
    if args.resume and out_path.is_file():
        res = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[Resume] Loaded {out_path}", flush=True)
    else:
        res = {
            "benchmark": (
                "ICML 2027 v4.9 Closure Suite (Centered-Cone Auto-Gate + 3-Modality Glare/Textured/Partial "
                "+ Zero-Split Landmark Check + 3-Shift Sustained Non-Stationarity + Real MuJoCo Gallery)"
            ),
            "hardware": quota,
            "seed_base": args.seed_base,
            "gallery_dir": str(gallery_dir),
            "blockA_dark_fixture_clean_wrist_fpr": {},
            "blockB_three_modality_autogate_vs_oracle": {"raw": {}, "summary": {}},
            "blockC_zero_split_pro_lan_preservation": {"raw": {}, "summary": {}},
            "blockD_three_shift_nonstationarity": {"raw": {}, "summary": {}},
            "blockE_sim_frame_gallery": {},
        }

    t0 = time.perf_counter()
    pro_res = R.LiberoProResolver(R.DEFAULT_LIBERO_PRO_ROOT)
    sock_path = f"/tmp/pi05_v49_closure_{os.getpid()}.sock"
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

        # ------------------------------------------------------------------
        # Block A (6 rollouts): Goal T0 Dark-Fixture Clean Wrist FPR Audit
        # ------------------------------------------------------------------
        if not res["blockA_dark_fixture_clean_wrist_fpr"].get("done"):
            print(
                "\n=== [Block A] Goal T0 Dark-Fixture Clean Wrist FPR Audit (6 rollouts, spnw_v49_kin@auto) ===",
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
            bA_out: Dict[str, Any] = {"v48_reference": V48_GOAL_T0_FPR_REF}
            try:
                for reg in ("clean", "pro_clean"):
                    eps = []
                    for ei in range(3):
                        ep_seed = args.seed_base + ei
                        ep = R.evaluate_episode(
                            env=env_g0,
                            init_state=inits_g0[ei],
                            task_language=task_g0.language,
                            client=client,
                            method="spnw_v49_kin",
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
                        )
                        eps.append(ep)
                    s = R.summarize_episodes(eps)
                    v48_fpr = V48_GOAL_T0_FPR_REF[reg]["spnw_v48_kin_fpr"]
                    bA_out[reg] = {
                        "spnw_v49_kin@auto": s,
                        "v48_fpr": v48_fpr,
                        "fpr_reduction": round(v48_fpr - float(s["autogate_fpr"]), 6),
                        "episodes": eps,
                    }
                    print(
                        f"  [BlockA {reg:10s}] spnw_v49_kin@auto: SR={s['success_rate_pct']:5.1f}% ({s['wins']}/3) | "
                        f"FPR={s['autogate_fpr']:.6f} (vs v4.8 {v48_fpr:.6f}) | subs={s['mean_substitutions']:.2f}",
                        flush=True,
                    )
            finally:
                env_g0.close()
            bA_out["done"] = True
            res["blockA_dark_fixture_clean_wrist_fpr"] = bA_out
            R.atomic_write_json(out_path, res)

        # ------------------------------------------------------------------
        # Block B (24 rollouts): 3-Modality Occlusion Auto-Gate vs. Oracle-Gate Audit
        # ------------------------------------------------------------------
        bB_modalities = ("partial", "textured", "glare")
        bB_gates = ("auto", "oracle")
        print(
            "\n=== [Block B] 3-Modality Auto-Gate vs. Oracle-Gate Audit (partial / textured / glare, 24 rollouts) ===",
            flush=True,
        )
        for sname, tid, s_idx in CANONICAL_TASKS:
            tkey = f"{sname}__t{tid}"
            all_done = all(
                all(
                    f"spnw_v49_kin@{g}"
                    in res["blockB_three_modality_autogate_vs_oracle"]["raw"]
                    .get(occ_t, {})
                    .get(tkey, {})
                    for g in bB_gates
                )
                for occ_t in bB_modalities
            )
            if all_done:
                print(f"  [BlockB {tkey}] [RESUME SKIP]", flush=True)
                continue

            env, _, _, _, spec, inits_use = load_task_env_and_inits(bd, pro_res, sname, tid, "position")
            max_s = R.SUITE_MAX_STEPS[sname]
            try:
                for occ_t in bB_modalities:
                    o_raw = res["blockB_three_modality_autogate_vs_oracle"]["raw"].setdefault(occ_t, {})
                    t_raw = o_raw.setdefault(tkey, {})
                    for gmode in bB_gates:
                        mkey = f"spnw_v49_kin@{gmode}"
                        if mkey in t_raw and len(t_raw[mkey]) >= 1:
                            continue
                        reset_agentview_pan_if_modified(env)
                        ep_seed = args.seed_base + 500 + 10000 * s_idx + 100 * tid
                        ep = R.evaluate_episode(
                            env=env,
                            init_state=inits_use[0],
                            task_language=spec["language"],
                            client=client,
                            method="spnw_v49_kin",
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
                        )
                        t_raw[mkey] = [ep]
                        st = ep["stats"]
                        print(
                            f"  [BlockB {occ_t:8s} {tkey:18s}] {mkey:20s}: success={ep['success']} steps={ep['steps']} | "
                            f"P={st.get('autogate_precision')} R={st.get('autogate_recall')} F1={st.get('autogate_f1')} FPR={st.get('autogate_fpr')}",
                            flush=True,
                        )
                    R.atomic_write_json(out_path, res)
            finally:
                env.close()

        bB_sum: Dict[str, Any] = {}
        bB_pooled: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {
            f"spnw_v49_kin@{g}": [] for g in bB_gates
        }
        for occ_t in bB_modalities:
            cmap: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {
                f"spnw_v49_kin@{g}": [] for g in bB_gates
            }
            for tkey, tr in res["blockB_three_modality_autogate_vs_oracle"]["raw"].get(occ_t, {}).items():
                for g in bB_gates:
                    mk = f"spnw_v49_kin@{g}"
                    for e in tr.get(mk, []):
                        cmap[mk].append((f"{occ_t}:{tkey}", int(e["ep_seed"]), e))
                        bB_pooled[mk].append((f"{occ_t}:{tkey}", int(e["ep_seed"]), e))
            bB_sum[occ_t] = summarize_paired_block(
                cmap, ref_keys=("spnw_v49_kin@auto", "spnw_v49_kin@oracle")
            )
        bB_sum["all_3_modalities_12ep"] = summarize_paired_block(
            bB_pooled, ref_keys=("spnw_v49_kin@auto", "spnw_v49_kin@oracle")
        )
        res["blockB_three_modality_autogate_vs_oracle"]["summary"] = bB_sum
        R.atomic_write_json(out_path, res)

        # ------------------------------------------------------------------
        # Block C (12 rollouts): Zero-Split Landmark Preservation Check on PRO-Lan (4 tasks x 3 seeds)
        # ------------------------------------------------------------------
        print(
            "\n=== [Block C] Zero-Split Landmark Preservation Check on PRO-Lan (12 rollouts, kappa_tie=0.25) ===",
            flush=True,
        )
        for sname, tid, s_idx in CANONICAL_TASKS:
            tkey = f"{sname}__t{tid}"
            c_raw = res["blockC_zero_split_pro_lan_preservation"]["raw"]
            if tkey in c_raw and len(c_raw[tkey].get("spnw_v49_kin@auto", [])) >= 3:
                print(f"  [BlockC {tkey}] [RESUME SKIP]", flush=True)
                continue
            env, _, _, _, spec, inits_use = load_task_env_and_inits(bd, pro_res, sname, tid, "lan")
            max_s = R.SUITE_MAX_STEPS[sname]
            try:
                eps_c = []
                for ei in range(3):
                    reset_agentview_pan_if_modified(env)
                    ep_seed = args.seed_base + 1000 + 10000 * s_idx + 100 * tid + ei
                    ep = R.evaluate_episode(
                        env=env,
                        init_state=inits_use[ei % len(inits_use)],
                        task_language=spec["language"],
                        client=client,
                        method="spnw_v49_kin",
                        gate_mode="auto",
                        regime="pro_dyn_revisit",
                        ep_seed=ep_seed,
                        sim_axis=spec["sim_axis"],
                        max_steps=max_s,
                        n_action_steps=10,
                        occ_type="full",
                        occ_mode="bursts",
                        occ_start_step=0,
                        occ_end_step=max_s,
                        occ_cams="agentview",
                    )
                    eps_c.append(ep)
                c_raw[tkey] = {"spnw_v49_kin@auto": eps_c, "pro_source": spec["pro_source"]}
                sc = R.summarize_episodes(eps_c)
                print(
                    f"  [BlockC PRO-Lan {tkey:18s}] spnw_v49_kin@auto: SR={sc['success_rate_pct']:5.1f}% ({sc['wins']}/3) | src={spec['pro_source']}",
                    flush=True,
                )
            finally:
                env.close()
            R.atomic_write_json(out_path, res)

        c_eps = [
            e
            for tr in res["blockC_zero_split_pro_lan_preservation"]["raw"].values()
            for e in tr.get("spnw_v49_kin@auto", [])
        ]
        c_summ = R.summarize_episodes(c_eps)
        c_summ["kappa_tie"] = 0.25
        c_summ["recency_eta"] = 0.0
        c_summ["preserves_ge_75pct"] = bool(c_summ["success_rate_pct"] >= 75.0)
        res["blockC_zero_split_pro_lan_preservation"]["summary"] = {"spnw_v49_kin@auto": c_summ}
        R.atomic_write_json(out_path, res)
        print(
            f"  [BlockC Summary] PRO-Lan SR={c_summ['success_rate_pct']:.1f}% ({c_summ['wins']}/{c_summ['total']}) | "
            f"preserves_ge_75pct={c_summ['preserves_ge_75pct']}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Block D (54 rollouts): 3-Shift Sustained Non-Stationarity (`pro_multishift_revisit`)
        # ------------------------------------------------------------------
        bD_methods = ("no_mem", "worldmem_kin", "spnw_v49_kin")
        print(
            "\n=== [Block D] 3-Shift Sustained Non-Stationarity (6 Tasks x 3 Seeds x 3 Methods = 54 rollouts) ===",
            flush=True,
        )
        for sname, tid, s_idx in MULTISHIFT_TASKS:
            tkey = f"{sname}__t{tid}"
            t_raw = res["blockD_three_shift_nonstationarity"]["raw"].setdefault(tkey, {})
            if all(m in t_raw and len(t_raw[m]) >= 3 for m in bD_methods):
                print(f"  [BlockD {tkey}] [RESUME SKIP]", flush=True)
                continue
            env, _, _, _, spec, inits_use = load_task_env_and_inits(bd, pro_res, sname, tid, "position")
            max_s = R.SUITE_MAX_STEPS[sname]
            try:
                for m in bD_methods:
                    if m in t_raw and len(t_raw[m]) >= 3:
                        continue
                    eps = []
                    for ei in range(3):
                        ep_seed = args.seed_base + 2000 + 10000 * s_idx + 100 * tid + ei
                        ep = evaluate_multishift_episode(
                            env=env,
                            init_state=inits_use[ei % len(inits_use)],
                            task_language=spec["language"],
                            client=client,
                            method=m,
                            gate_mode="auto",
                            ep_seed=ep_seed,
                            sim_axis=spec["sim_axis"],
                            max_steps=max_s,
                            n_action_steps=10,
                            occ_type="full",
                            occ_mode="window",
                            occ_start_step=0,
                            occ_end_step=110,
                            occ_cams="agentview",
                        )
                        eps.append(ep)
                    t_raw[m] = eps
                    s = R.summarize_episodes(eps)
                    min_seps = [float(e.get("min_prior_sep_all_shifts_m", 0.0)) for e in eps]
                    print(
                        f"  [BlockD {tkey:18s}] {m:16s}: SR={s['success_rate_pct']:5.1f}% ({s['wins']}/3) | "
                        f"slots={s['mean_num_slots']:.1f} ({s['mean_mem_slots_mb']:.1f} MiB) | "
                        f"fl_post={s['mean_flushes_post']:.1f} | sub={s['mean_substitutions']:.1f} | "
                        f"min_sep={min(min_seps) if min_seps else 0.0:.4f}m",
                        flush=True,
                    )
                    R.atomic_write_json(out_path, res)
            finally:
                env.close()

        bD_all: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {m: [] for m in bD_methods}
        bD_by_suite: Dict[str, Dict[str, List[Tuple[str, int, Dict[str, Any]]]]] = {}
        all_shift_seps: List[float] = []
        shift_mags_by_idx: Dict[int, List[float]] = {0: [], 1: [], 2: []}
        for sname, tid, _ in MULTISHIFT_TASKS:
            tkey = f"{sname}__t{tid}"
            tr = res["blockD_three_shift_nonstationarity"]["raw"].get(tkey, {})
            bD_by_suite.setdefault(sname, {m: [] for m in bD_methods})
            for m in bD_methods:
                for e in tr.get(m, []):
                    bD_all[m].append((tkey, int(e["ep_seed"]), e))
                    bD_by_suite[sname][m].append((tkey, int(e["ep_seed"]), e))
                    if m == "spnw_v49_kin":
                        all_shift_seps.append(float(e.get("min_prior_sep_all_shifts_m", 0.0)))
                        for idx_s, sinfo in enumerate(e.get("shifts", [])[:3]):
                            shift_mags_by_idx[idx_s].append(float(sinfo.get("displaced_m", 0.0)))

        res["blockD_three_shift_nonstationarity"]["summary"] = {
            "overall_18ep": summarize_paired_block(bD_all, ref_keys=("spnw_v49_kin",)),
            "per_suite": {
                sn: summarize_paired_block(smap, ref_keys=("spnw_v49_kin",))
                for sn, smap in bD_by_suite.items()
            },
            "shift_geometry_audit": {
                "mean_shift1_m": round(float(np.mean(shift_mags_by_idx[0])), 4) if shift_mags_by_idx[0] else 0.0,
                "mean_shift2_m": round(float(np.mean(shift_mags_by_idx[1])), 4) if shift_mags_by_idx[1] else 0.0,
                "mean_shift3_m": round(float(np.mean(shift_mags_by_idx[2])), 4) if shift_mags_by_idx[2] else 0.0,
                "min_pairwise_prior_sep_m": round(min(all_shift_seps), 4) if all_shift_seps else 0.0,
                "mean_min_pairwise_prior_sep_m": round(float(np.mean(all_shift_seps)), 4) if all_shift_seps else 0.0,
            },
        }
        R.atomic_write_json(out_path, res)

        # ------------------------------------------------------------------
        # Block E: Real MuJoCo Simulator 5-Milestone Frame Capture (Spatial T0, Textured 75%)
        # ------------------------------------------------------------------
        manifest_path = gallery_dir / "manifest.json"
        if not (res["blockE_sim_frame_gallery"].get("done") and manifest_path.is_file()):
            print(
                f"\n=== [Block E] Real MuJoCo Simulator Frame Capture -> {gallery_dir} ===",
                flush=True,
            )
            gallery_dir.mkdir(parents=True, exist_ok=True)
            env_e, _, _, _, spec_e, inits_e = load_task_env_and_inits(
                bd, pro_res, "libero_spatial", 0, "position"
            )
            max_e = R.SUITE_MAX_STEPS["libero_spatial"]
            ep_seed_e = args.seed_base + 500
            gallery_methods: Dict[str, Any] = {}
            try:
                for m in ("no_mem", "worldmem_kin", "spnw_v49_kin"):
                    m_rec = evaluate_and_capture_gallery_episode(
                        env=env_e,
                        init_state=inits_e[0],
                        task_language=spec_e["language"],
                        client=client,
                        method=m,
                        ep_seed=ep_seed_e,
                        sim_axis=spec_e["sim_axis"],
                        max_steps=max_e,
                        gallery_dir=gallery_dir,
                        occ_type="textured",
                    )
                    gallery_methods[m] = m_rec
                    print(
                        f"  [BlockE libero_spatial__t0 textured] {m:16s}: success={m_rec['success']} "
                        f"steps={m_rec['steps']} t_occ_step={m_rec['t_occ_step']}",
                        flush=True,
                    )
            finally:
                env_e.close()

            manifest = {
                "suite": "libero_spatial",
                "task_id": 0,
                "task_language": spec_e["language"],
                "pro_source": spec_e["pro_source"],
                "regime": "pro_dyn_revisit",
                "occ_type": "textured_75pct_checkerboard",
                "ep_seed": ep_seed_e,
                "image_shape": [256, 256, 3],
                "orientation": "upright_180_flipped_extract_pi05_obs",
                "milestones": ["t_init", "t_shift", "t_excur", "t_occ", "t_final"],
                "methods": gallery_methods,
            }
            R.atomic_write_json(manifest_path, manifest)
            res["blockE_sim_frame_gallery"] = {
                "done": True,
                "manifest_path": str(manifest_path),
                "gallery_dir": str(gallery_dir),
                "outcomes": {
                    m: {"success": r["success"], "steps": r["steps"], "t_occ_step": r["t_occ_step"]}
                    for m, r in gallery_methods.items()
                },
            }
            R.atomic_write_json(out_path, res)

        res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        R.atomic_write_json(out_path, res)

        print(
            f"\n[DONE] ICML 2027 v4.9 Closure Suite completed in {res['elapsed_sec']}s -> {out_path}",
            flush=True,
        )
        print("=== Block B 3-Modality Pooled Auto vs. Oracle (12 paired eps) ===")
        print(
            json.dumps(
                res["blockB_three_modality_autogate_vs_oracle"]["summary"]["all_3_modalities_12ep"],
                indent=2,
            ),
            flush=True,
        )
        print("=== Block D 3-Shift Sustained Non-Stationarity (18 paired eps/method) ===")
        print(
            json.dumps(
                res["blockD_three_shift_nonstationarity"]["summary"]["overall_18ep"],
                indent=2,
            ),
            flush=True,
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
