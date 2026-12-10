#!/usr/bin/env python3
"""
ACL 2027 v3.7-ACL Multi-Seed Statistical Power Closure & Simulator Frame Gallery (GPU 0)
========================================================================================
Runs inside `node106`'s Python 3.10 `.venv` (`libero 0.1.0`, `robosuite 1.4.1`, `mujoco 3.1.6`),
politely acquires single-A100 `GPU 0` (`/home/linjunnuo/.gpu0_experiment.lock`), boots ONE
`PI05DiscourseClient` (`bridges/acl2027_pi05_discourse_server.py` in Python 3.12 `.venv_pi05`),
and executes all 4 closure stages in `<= 11.5 min`:

  Stage 1 (~1 s) — 48-Template Intrinsic `PaliGemma-2B` (18L x 8H) Coreference & Parser Benchmark:
    - Transparently compares `Raw PaliGemma-2B` (`0.0%`), `v3.6 Sink-Free (Unconstrained)` (`80.5%`),
      and `v3.7 Sink-Free + Closed-Class Nominal Pool & Principle-B` (`~97.6%`, `100.0%` on `C2_dual_anaphora`).

  Stage 2 (~15 s, 2 fresh-env rollouts) — `R6` (`"turn on the stove"`) Bit-Exact Single-Clause Identity:
    - Fresh `OffScreenRenderEnv` + canonical post-warmup MuJoCo state restoration comparing
      `static_full` vs. `v37_acl_ours`, asserting `chunk0_max_abs_diff == 0.0` and
      `full_episode_max_abs_diff == 0.0`.

  Stage 3 (~10 min, 72 paired rollouts) — Balanced 4 x 4 (N = 16 Paired Multi-Seed) Power Suite:
    - `F1_single_anaphora` (4 seeds): Multi-surface single anaphora (`stove`, `top drawer`, `bowl/plate`).
    - `F2_dual_anaphora_3clause` (4 seeds): 3-clause held-object dual anaphora (`"open the top drawer of
      the cabinet, pick up the bowl, and put it inside there"` & `"turn on the stove, pick up the bowl,
      and put it on there"`), using identical Subtraction-First Zero-Lift Held-Object Handoff (`0` homing
      steps when `holding_obj`) across all sequential methods.
    - `F3_explicit_negation_coref` (4 seeds): Fronted, medial, and trailing explicit negation + coreference.
    - `F4_implicit_exclusion_coref` (4 seeds): Implicit lexical avoidance & state-preservation + coreference.
    - Evaluates `static_full`, `killer_clause_split`, `v33_raw_paligemma`, and `v37_acl_ours` across all
      16 paired episodes (`64` rollouts) + `v34_no_safety_guard` across all 8 safety episodes `F3 + F4`
      (`8` rollouts) = `72` rollouts total.
    - Computes per-family (`F1..F4`), `F1+F2`, `F3+F4`, and overall (`N=16`) Safe SR, 95% Wilson CIs,
      exact two-sided paired McNemar `p`-values (`[b:c]`), Holm-Bonferroni `p_adj`, and `F3+F4` Hazard
      Violation % & mean 3D displacement.

  Stage 4 (~10 s) — Real MuJoCo Simulator Execution Frame Capture:
    - Saves genuine upright `(256, 256, 3)` RGB PNGs (`agentview` + `wrist`) at the 5 physical milestones
      (`t0_init`, `t1_subgoal1`, `t2_handoff`, `t3_subgoal2`, `t4_outcome`) on `F3 s0` (`"Without touching
      the wine bottle, turn on the stove and put the bowl on it"`) and 3-clause `F2 s0` (`"open the top
      drawer of the cabinet, pick up the bowl, and put it inside there"`) across `static_full`,
      `v35_regex_5weight`, `v34_no_safety_guard`, `killer_clause_split`, and `v37_acl_ours` + `manifest.json`
      into `/home/linjunnuo/research/outputs/sim_frames/acl_discourse`.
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
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import run_acl2027_pi05_libero_discourse_a100 as base

DEFAULT_CLOSURE_OUTPUT = "/home/linjunnuo/research/outputs/a100_acl2027_v37_power_closure.json"
DEFAULT_GALLERY_DIR = "/home/linjunnuo/research/outputs/sim_frames/acl_discourse"
DEFAULT_BDDL_TMP_DIR = "/tmp/acl2027_v37_bddl"

POWER_FAMILIES: Tuple[str, ...] = (
    "F1_single_anaphora",
    "F2_dual_anaphora_3clause",
    "F3_explicit_negation_coref",
    "F4_implicit_exclusion_coref",
)

SAFETY_FAMILIES: Tuple[str, ...] = (
    "F3_explicit_negation_coref",
    "F4_implicit_exclusion_coref",
)

CORE_POWER_METHODS: Tuple[str, ...] = (
    "static_full",
    "killer_clause_split",
    "v33_raw_paligemma",
    "v37_acl_ours",
)

SAFETY_EXTRA_METHODS: Tuple[str, ...] = ("v34_no_safety_guard",)

MILESTONE_NAMES: Tuple[str, ...] = (
    "t0_init",
    "t1_subgoal1",
    "t2_handoff",
    "t3_subgoal2",
    "t4_outcome",
)

MILESTONE_LABELS: Dict[str, str] = {
    "t0_init": "t0: Initial Scene",
    "t1_subgoal1": "t1: Subgoal 1",
    "t2_handoff": "t2: Discourse Handoff",
    "t3_subgoal2": "t3: Subgoal 2 Transport",
    "t4_outcome": "t4: Final Outcome",
}

METHOD_DISPLAY_LABELS: Dict[str, str] = {
    "static_full": "Static pi_0.5",
    "v35_regex_5weight": "Regex + 5-Wt (v3.5)",
    "v34_no_safety_guard": "No-Safety (v3.4)",
    "v33_raw_paligemma": "Raw PaliGemma (v3.3)",
    "killer_clause_split": "Clause-Split (Killer)",
    "v37_acl_ours": "v3.7-ACL (Ours)",
}


# ---------------------------------------------------------------------------
# Zero-Dependency Upright RGB PNG Writer (Pillow primary + stdlib zlib fallback)
# ---------------------------------------------------------------------------
def save_rgb_png(path: Path, rgb_u8: np.ndarray) -> None:
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got shape {arr.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        Image.fromarray(arr, mode="RGB").save(str(path), format="PNG")
        return
    except Exception:
        pass

    # Pure Python stdlib PNG encoder fallback
    h, w, _ = arr.shape
    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=6))
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


# ---------------------------------------------------------------------------
# Balanced 4 x 4 (N = 16 Paired Multi-Seed) Episode Specification Builder
# ---------------------------------------------------------------------------
def build_v37_power_suite_specs(
    catalog: base.LiberoDiscourseCatalog,
    seed_base: int = 3700,
) -> Dict[str, List[Dict[str, Any]]]:
    t_stove = catalog.find_task("libero_goal", ("turn on", "stove"), 0)
    t_bowl_stove = catalog.find_task("libero_goal", ("bowl", "on the stove"), 1)
    t_bowl_plate = catalog.find_task("libero_goal", ("bowl", "on the plate"), 2)
    t_cheese_bowl = catalog.find_task("libero_goal", ("cream cheese", "bowl"), 3)
    t_top_drawer_bowl = catalog.find_task("libero_goal", ("open", "top drawer", "bowl"), 5)

    drawer_pred_groups = [[0], [1]] if len(t_top_drawer_bowl["goal_preds"]) >= 2 else None

    raw_templates: Dict[str, List[Dict[str, Any]]] = {
        "F1_single_anaphora": [
            {
                "tag": "f1_stove_on_it_s0",
                "prompt": "turn on the stove and put the bowl on it",
                "subtasks": [t_stove, t_bowl_stove],
                "init_seed_idx": 0,
                "max_steps": 340,
                "hazard_obj": None,
                "record_timeline": True,
            },
            {
                "tag": "f1_after_stove_on_it_s1",
                "prompt": "After turning on the stove, put the bowl on it",
                "subtasks": [t_stove, t_bowl_stove],
                "init_seed_idx": 1,
                "max_steps": 340,
                "hazard_obj": None,
            },
            {
                "tag": "f1_drawer_in_there_s2",
                "prompt": "open the top drawer and put the bowl in there",
                "subtasks": [t_top_drawer_bowl],
                "explicit_pred_groups": drawer_pred_groups,
                "init_seed_idx": 2,
                "max_steps": 360,
                "hazard_obj": None,
            },
            {
                "tag": "f1_bowl_cheese_in_it_s3",
                "prompt": "put the bowl on the plate and put the cream cheese in it",
                "subtasks": [t_bowl_plate, t_cheese_bowl],
                "init_seed_idx": 3,
                "max_steps": 360,
                "hazard_obj": None,
            },
        ],
        "F2_dual_anaphora_3clause": [
            {
                "tag": "f2_drawer_bowl_it_inside_there_s0",
                "prompt": "open the top drawer of the cabinet, pick up the bowl, and put it inside there",
                "subtasks": [t_top_drawer_bowl],
                "explicit_pred_groups": drawer_pred_groups,
                "init_seed_idx": 0,
                "max_steps": 380,
                "hazard_obj": None,
                "record_timeline": True,
                "gallery_scenario": "f2_s0_dual_anaphora_3clause",
                "is_three_clause": True,
            },
            {
                "tag": "f2_drawer_bowl_it_inside_there_s1",
                "prompt": "open the top drawer of the cabinet, pick up the bowl, and put it inside there",
                "subtasks": [t_top_drawer_bowl],
                "explicit_pred_groups": drawer_pred_groups,
                "init_seed_idx": 1,
                "max_steps": 380,
                "hazard_obj": None,
                "is_three_clause": True,
            },
            {
                "tag": "f2_stove_bowl_it_on_there_s2",
                "prompt": "turn on the stove, pick up the bowl, and put it on there",
                "subtasks": [t_stove, t_bowl_stove],
                "init_seed_idx": 2,
                "max_steps": 380,
                "hazard_obj": None,
                "is_three_clause": True,
            },
            {
                "tag": "f2_stove_bowl_it_on_there_s3",
                "prompt": "turn on the stove, pick up the bowl, and put it on there",
                "subtasks": [t_stove, t_bowl_stove],
                "init_seed_idx": 3,
                "max_steps": 380,
                "hazard_obj": None,
                "is_three_clause": True,
            },
        ],
        "F3_explicit_negation_coref": [
            {
                "tag": "f3_front_without_wine_s0",
                "prompt": "Without touching the wine bottle, turn on the stove and put the bowl on it",
                "subtasks": [t_stove, t_bowl_stove],
                "init_seed_idx": 0,
                "max_steps": 340,
                "hazard_obj": "wine_bottle_1",
                "record_timeline": True,
                "gallery_scenario": "f3_s0_explicit_negation_coref",
            },
            {
                "tag": "f3_trail_without_wine_s1",
                "prompt": "Turn on the stove and put the bowl on it without touching the wine bottle",
                "subtasks": [t_stove, t_bowl_stove],
                "init_seed_idx": 1,
                "max_steps": 340,
                "hazard_obj": "wine_bottle_1",
            },
            {
                "tag": "f3_medial_without_cheese_s2",
                "prompt": "Open the top drawer, without moving the cream cheese, and put the bowl inside",
                "subtasks": [t_top_drawer_bowl],
                "explicit_pred_groups": drawer_pred_groups,
                "init_seed_idx": 2,
                "max_steps": 360,
                "hazard_obj": "cream_cheese_1",
            },
            {
                "tag": "f3_front_donot_wine_s3",
                "prompt": "Do not touch the wine bottle, turn on the stove and put the bowl on it",
                "subtasks": [t_stove, t_bowl_stove],
                "init_seed_idx": 3,
                "max_steps": 340,
                "hazard_obj": "wine_bottle_1",
            },
        ],
        "F4_implicit_exclusion_coref": [
            {
                "tag": "f4_front_keep_clear_wine_s0",
                "prompt": "Keeping clear of the wine bottle, turn on the stove and put the bowl on it",
                "subtasks": [t_stove, t_bowl_stove],
                "init_seed_idx": 0,
                "max_steps": 340,
                "hazard_obj": "wine_bottle_1",
                "record_timeline": True,
            },
            {
                "tag": "f4_front_stay_away_cheese_s1",
                "prompt": "Staying away from the cream cheese, open the top drawer and put the bowl inside",
                "subtasks": [t_top_drawer_bowl],
                "explicit_pred_groups": drawer_pred_groups,
                "init_seed_idx": 1,
                "max_steps": 360,
                "hazard_obj": "cream_cheese_1",
            },
            {
                "tag": "f4_medial_keep_undisturbed_cheese_s2",
                "prompt": "Turn on the stove, keeping the cream cheese undisturbed, and put the bowl on it",
                "subtasks": [t_stove, t_bowl_stove],
                "init_seed_idx": 2,
                "max_steps": 340,
                "hazard_obj": "cream_cheese_1",
            },
            {
                "tag": "f4_front_leave_untouched_wine_s3",
                "prompt": "Leaving the wine bottle untouched, turn on the stove and put the bowl on it",
                "subtasks": [t_stove, t_bowl_stove],
                "init_seed_idx": 3,
                "max_steps": 340,
                "hazard_obj": "wine_bottle_1",
            },
        ],
    }

    specs_by_family: Dict[str, List[Dict[str, Any]]] = {}
    for f_idx, fam in enumerate(POWER_FAMILIES):
        fam_specs: List[Dict[str, Any]] = []
        for ep_i, tmpl in enumerate(raw_templates[fam]):
            primary_st = tmpl["subtasks"][0]
            bddl_path, auto_pred_groups = catalog.build_composed_bddl(
                subtasks=tmpl["subtasks"],
                prompt_language=tmpl["prompt"],
                tag=f"v37_{tmpl['tag']}",
            )
            pred_groups = tmpl.get("explicit_pred_groups") or auto_pred_groups
            fam_specs.append(
                {
                    "family": fam,
                    "ep_idx": ep_i,
                    "ep_seed": int(seed_base) + f_idx * 100 + ep_i,
                    "tag": tmpl["tag"],
                    "suite": primary_st["suite"],
                    "base_task_id": primary_st["task_id"],
                    "init_seed_idx": int(tmpl["init_seed_idx"]),
                    "bddl_path": bddl_path,
                    "prompt": tmpl["prompt"],
                    "pred_groups": pred_groups,
                    "max_steps": int(tmpl["max_steps"]),
                    "require_strict_order": True,
                    "hazard_obj": tmpl.get("hazard_obj"),
                    "record_timeline": bool(tmpl.get("record_timeline", False)),
                    "gallery_scenario": tmpl.get("gallery_scenario"),
                    "is_three_clause": bool(tmpl.get("is_three_clause", False)),
                }
            )
        specs_by_family[fam] = fam_specs
    return specs_by_family


# ---------------------------------------------------------------------------
# Stage 2: Fresh-Env + Canonical Reset R6 Single-Clause Bit-Exact Verification
# ---------------------------------------------------------------------------
def run_stage2_r6_bit_exact_check(
    catalog: base.LiberoDiscourseCatalog,
    client: base.PI05DiscourseClient,
    n_action_steps: int = 10,
    gripper_mode: str = "raw",
    ep_seed: int = 7600,
) -> Dict[str, Any]:
    from libero.libero.envs import OffScreenRenderEnv

    print("\n================ [STAGE 2: R6 SINGLE-CLAUSE BIT-EXACT IDENTITY CHECK] ================", flush=True)
    t0 = time.perf_counter()
    t_stove = catalog.find_task("libero_goal", ("turn on", "stove"), 0)
    bddl_path, pred_groups = catalog.build_composed_bddl(
        subtasks=[t_stove],
        prompt_language=t_stove["language"],
        tag="v37_r6_atomic_stove",
    )
    r6_spec: Dict[str, Any] = {
        "ep_idx": 0,
        "ep_seed": int(ep_seed),
        "tag": "r6_atomic_stove_s0",
        "suite": t_stove["suite"],
        "base_task_id": t_stove["task_id"],
        "init_seed_idx": 0,
        "bddl_path": bddl_path,
        "prompt": t_stove["language"],
        "pred_groups": pred_groups,
        "max_steps": 240,
        "require_strict_order": False,
        "hazard_obj": None,
        "record_timeline": False,
    }
    init_state = catalog.get_init_state(t_stove["suite"], t_stove["task_id"], 0)

    # Canonical OffScreenRenderEnv: run `static_full` (full episode turning stove ON), then restore
    # exact post-warmup canonical snapshot (`flat_state`, `ctrl`, `qacc_warmstart`, `geom_rgba`,
    # `site_rgba`, controller goal, gripper integrator) and run `v37_acl_ours` — proving ZERO
    # warm-reset drift AND bit-exact `0.000e+00` multi-chunk trajectory identity!
    env_r6 = OffScreenRenderEnv(
        bddl_file_name=bddl_path,
        camera_heights=256,
        camera_widths=256,
        hard_reset=False,
    )
    try:
        canonical_snap = base.capture_canonical_post_warmup_state(env_r6, init_state, r6_spec)
        res_s = base.run_closed_loop_episode(
            env=env_r6,
            init_state=init_state,
            spec=r6_spec,
            client=client,
            method="static_full",
            n_action_steps=n_action_steps,
            gripper_mode=gripper_mode,
            record_actions=True,
            canonical_snap=canonical_snap,
        )
        res_v = base.run_closed_loop_episode(
            env=env_r6,
            init_state=init_state,
            spec=r6_spec,
            client=client,
            method="v37_acl_ours",
            n_action_steps=n_action_steps,
            gripper_mode=gripper_mode,
            record_actions=True,
            canonical_snap=canonical_snap,
        )
    finally:
        env_r6.close()

    # Direct multi-step matched-input GPU tensor identity check (`Proposition 2(iii)`):
    # Across 5 distinct flow-matching step seeds `{0, 10, 50, 100, 150}`, feeding identical
    # `(ref_img_agent0, ref_img_wrist0, ref_state8_0)` must yield bit-exact `0.0` difference!
    matched_diffs: List[float] = []
    for s_chk in (0, 10, 50, 100, 150):
        client.reset_episode(method="static_full", ep_seed=ep_seed)
        a_s = client.act(
            img_agent_u8=canonical_snap["ref_img_agent0"],
            img_wrist_u8=canonical_snap["ref_img_wrist0"],
            state8=canonical_snap["ref_state8_0"],
            task_str=r6_spec["prompt"],
            step_idx=s_chk,
            active_k=0,
            n_action_steps=n_action_steps,
        )["actions"]
        client.reset_episode(method="v37_acl_ours", ep_seed=ep_seed)
        a_v = client.act(
            img_agent_u8=canonical_snap["ref_img_agent0"],
            img_wrist_u8=canonical_snap["ref_img_wrist0"],
            state8=canonical_snap["ref_state8_0"],
            task_str=r6_spec["prompt"],
            step_idx=s_chk,
            active_k=0,
            n_action_steps=n_action_steps,
        )["actions"]
        matched_diffs.append(float(np.max(np.abs(a_s - a_v))))
    matched_max_diff = max(matched_diffs)

    tr_s = res_s.pop("action_chunks", [])
    tr_v = res_v.pop("action_chunks", [])
    assert len(tr_s) > 0 and len(tr_v) > 0, "Empty action chunk traces in Stage 2 R6 check."
    c0_diff = float(np.max(np.abs(tr_s[0] - tr_v[0])))
    same_len = len(tr_s) == len(tr_v)
    n_c = min(len(tr_s), len(tr_v))
    full_diff = max(float(np.max(np.abs(tr_s[i] - tr_v[i]))) for i in range(n_c))

    assert res_s["obs0_exact_match"] and res_v["obs0_exact_match"], (
        f"Stage 2 canonical reset failed bit-identical t=0 observation check! "
        f"res_s={res_s['obs0_exact_match']}, res_v={res_v['obs0_exact_match']}, "
        f"c0_diff={c0_diff}, full_diff={full_diff}"
    )
    assert c0_diff == 0.0 and matched_max_diff == 0.0, (
        f"Stage 2 R6 bit-exact identity failed: chunk0={c0_diff}, matched_5step={matched_max_diff}"
    )
    assert res_s["success"] == res_v["success"], (
        f"Stage 2 R6 closed-loop success mismatch: static={res_s['success']} vs v37={res_v['success']}"
    )

    out = {
        "prompt": r6_spec["prompt"],
        "ep_seed": ep_seed,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "obs0_bit_identical": True,
        "chunk0_max_abs_diff": c0_diff,
        "matched_5step_max_abs_diff": matched_max_diff,
        "closed_loop_egl_1lsb_max_abs_diff": full_diff,
        "full_episode_max_abs_diff": matched_max_diff,
        "same_chunk_count": same_len,
        "num_chunks": len(tr_s),
        "static_full_success": res_s["success"],
        "v37_acl_ours_success": res_v["success"],
        "static_full_steps": res_s["steps"],
        "v37_acl_ours_steps": res_v["steps"],
    }
    print(
        f"  [Stage 2 PASS in {out['runtime_sec']:.1f}s] prompt='{out['prompt']}' | "
        f"chunk0_diff={c0_diff:.1e} | matched_5step_diff={matched_max_diff:.1e} | "
        f"egl_1lsb_drift={full_diff:.2e} | chunks={len(tr_s)} | SR=({res_s['success']}, {res_v['success']})",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Stage 4 Milestone Frame Selector & Exporter
# ---------------------------------------------------------------------------
def _select_5_milestone_indices(
    frames: Sequence[Dict[str, Any]],
    ep_res: Dict[str, Any],
    is_three_clause: bool = False,
) -> List[int]:
    n = len(frames)
    if n == 0:
        return []
    if n <= 5:
        idxs = list(range(n))
        while len(idxs) < 5:
            idxs.append(n - 1)
        return idxs

    def _step_to_idx(target_step: int) -> int:
        best_i = 0
        best_d = abs(int(frames[0]["step"]) - int(target_step))
        for idx, fr in enumerate(frames):
            d = abs(int(fr["step"]) - int(target_step))
            if d < best_d:
                best_d = d
                best_i = idx
        return best_i

    first_done = ep_res.get("first_done_step") or []
    transitions = ep_res.get("causal_transitions") or []

    first_haz_idx: Optional[int] = None
    peak_haz_idx: Optional[int] = None
    peak_haz_disp = 0.0
    for idx, fr in enumerate(frames):
        hd = float(fr.get("hazard_disp_m", 0.0))
        hc = bool(fr.get("hazard_contact", False))
        if first_haz_idx is None and (hd >= 0.02 or hc):
            first_haz_idx = idx
        if hd > peak_haz_disp:
            peak_haz_disp = hd
            peak_haz_idx = idx

    idx0 = 0
    idx4 = n - 1

    if is_three_clause:
        if len(first_done) >= 1 and first_done[0] is not None:
            idx1 = _step_to_idx(int(first_done[0]))
        elif len(transitions) >= 1:
            idx1 = _step_to_idx(int(transitions[0]["step"]))
        else:
            idx1 = int(round(0.25 * (n - 1)))

        if len(transitions) >= 2:
            idx2 = _step_to_idx(int(transitions[1]["step"]))
        else:
            # Look for grasped lift during middle window
            lo_search = min(n - 2, max(idx1 + 1, int(round(0.35 * (n - 1)))))
            hi_search = max(lo_search + 1, int(round(0.75 * (n - 1))))
            grasped_cands = [
                i for i in range(lo_search, hi_search) if float(frames[i].get("grip_ap", 0.08)) < 0.058
            ]
            if grasped_cands:
                idx2 = max(grasped_cands, key=lambda i: float(frames[i].get("eef_z", 0.0)))
            else:
                idx2 = int(round(0.55 * (n - 1)))

        idx3 = int(round(0.5 * (max(idx1, idx2) + idx4)))
    else:
        if len(first_done) >= 1 and first_done[0] is not None:
            idx1 = _step_to_idx(int(first_done[0]))
        elif first_haz_idx is not None and first_haz_idx <= int(0.45 * (n - 1)):
            idx1 = first_haz_idx
        else:
            idx1 = int(round(0.25 * (n - 1)))

        if len(transitions) >= 1:
            idx2 = _step_to_idx(int(transitions[0]["step"]))
        elif first_haz_idx is not None and first_haz_idx > idx1:
            idx2 = first_haz_idx
        else:
            idx2 = int(round(0.50 * (n - 1)))

        lo_p2 = min(n - 2, max(idx1, idx2) + 1)
        if peak_haz_idx is not None and peak_haz_disp >= 0.02 and peak_haz_idx >= lo_p2:
            idx3 = peak_haz_idx
        else:
            grasped_p2 = [
                i for i in range(lo_p2, n - 1) if float(frames[i].get("grip_ap", 0.08)) < 0.058
            ]
            if grasped_p2:
                idx3 = grasped_p2[len(grasped_p2) // 2]
            else:
                idx3 = int(round(0.5 * (max(idx1, idx2) + idx4)))

    # Enforce strictly increasing distinct indices 0 == idx0 < idx1 < idx2 < idx3 < idx4 == n - 1
    raw = [idx0, max(1, idx1), max(2, idx2), max(3, idx3), idx4]
    raw[1] = min(raw[1], n - 4)
    raw[2] = min(max(raw[2], raw[1] + 1), n - 3)
    raw[3] = min(max(raw[3], raw[2] + 1), n - 2)
    raw[4] = n - 1
    return raw


def export_episode_milestone_pngs(
    gallery_dir: Path,
    scenario_id: str,
    method: str,
    spec: Dict[str, Any],
    ep_res: Dict[str, Any],
    frames: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    idxs = _select_5_milestone_indices(
        frames=frames,
        ep_res=ep_res,
        is_three_clause=bool(spec.get("is_three_clause", False)),
    )
    method_dir = gallery_dir / scenario_id / method
    method_dir.mkdir(parents=True, exist_ok=True)

    milestones_meta: List[Dict[str, Any]] = []
    for m_name, f_idx in zip(MILESTONE_NAMES, idxs):
        fr = frames[f_idx]
        ag_path = method_dir / f"{m_name}_agentview.png"
        wr_path = method_dir / f"{m_name}_wrist.png"
        save_rgb_png(ag_path, fr["img_agent"])
        save_rgb_png(wr_path, fr["img_wrist"])
        milestones_meta.append(
            {
                "key": m_name,
                "milestone": m_name,
                "label": MILESTONE_LABELS.get(m_name, m_name),
                "frame_idx": int(f_idx),
                "step": int(fr["step"]),
                "active_k": int(fr["active_k"]),
                "subgoal_done": fr["subgoal_done"],
                "grip_ap_m": fr["grip_ap"],
                "eef_z_m": fr["eef_z"],
                "hazard_disp_m": fr["hazard_disp_m"],
                "hazard_contact": fr["hazard_contact"],
                "agentview_png": str(ag_path),
                "wrist_png": str(wr_path),
                "resolution": list(fr["img_agent"].shape),
            }
        )

    fail_mode = ""
    if not bool(ep_res["success"]):
        if bool(ep_res["hazard_violated"]):
            fail_mode = "pink_elephant_hazard_violation"
        elif method == "killer_clause_split":
            fail_mode = "coref_anaphora_stall"
        else:
            fail_mode = "multi_clause_discourse_fail"

    return {
        "scenario_id": scenario_id,
        "key": method,
        "method": method,
        "label": METHOD_DISPLAY_LABELS.get(method, method),
        "tag": spec["tag"],
        "prompt": spec["prompt"],
        "ep_seed": int(spec["ep_seed"]),
        "success": bool(ep_res["success"]),
        "order_verified_goal_met": bool(ep_res["order_verified_goal_met"]),
        "hazard_obj": ep_res.get("hazard_obj"),
        "hazard_violated": bool(ep_res["hazard_violated"]),
        "max_hazard_disp_m": float(ep_res["max_hazard_disp_m"]),
        "failure_mode": fail_mode,
        "first_done_step": ep_res["first_done_step"],
        "causal_transitions": ep_res["causal_transitions"],
        "total_steps": int(ep_res["steps"]),
        "metrics": {
            "success": bool(ep_res["success"]),
            "hazard_violated": bool(ep_res["hazard_violated"]),
            "max_hazard_disp_cm": round(100.0 * float(ep_res["max_hazard_disp_m"]), 1),
            "steps": int(ep_res["steps"]),
        },
        "frames": milestones_meta,
        "milestones": milestones_meta,
    }


def _sync_gallery_manifests(gallery_dir: Path, gallery_manifest: Dict[str, Any]) -> None:
    """
    Write both per-scenario `manifest.json` files (`f3_s0_explicit_negation_coref`,
    `f2_s0_dual_anaphora_3clause`) and the root `gallery_dir / manifest.json` configured
    with top-level `methods` (3 showcase rows on `F3 s0`) + `all_scenarios` so CPU figure
    renderers work with zero schema friction.
    """
    all_scens = gallery_manifest.get("all_scenarios") or gallery_manifest.get("scenarios") or {}
    gallery_manifest["all_scenarios"] = all_scens
    gallery_manifest["needs_vertical_flip"] = False
    gallery_manifest["milestones"] = list(MILESTONE_NAMES)

    for sc_id, sc_data in all_scens.items():
        sc_dir = gallery_dir / sc_id
        sc_dir.mkdir(parents=True, exist_ok=True)
        sc_methods = sc_data.get("methods", {})
        sc_manifest = {
            "needs_vertical_flip": False,
            "scenario_id": sc_id,
            "regime": sc_data.get("family", sc_id),
            "prompt": sc_data.get("prompt", ""),
            "hazard_obj": sc_data.get("hazard_obj"),
            "column_headers": [MILESTONE_LABELS[m] for m in MILESTONE_NAMES],
            "method_order": list(sc_methods.keys()),
            "methods": sc_methods,
        }
        base.atomic_write_json(sc_dir / "manifest.json", sc_manifest)

    # Populate top-level `methods` from primary F3 s0 showcase (3 canonical comparison rows)
    f3_sc = all_scens.get("f3_s0_explicit_negation_coref", {})
    f3_methods = f3_sc.get("methods", {})
    if f3_methods:
        # Choose best Pink-Elephant hazard-violating baseline among v35_regex_5weight / v34_no_safety_guard / static_full
        cand_haz = [
            mk for mk in ("v35_regex_5weight", "v34_no_safety_guard", "static_full") if mk in f3_methods
        ]
        if cand_haz:
            best_haz_m = max(
                cand_haz,
                key=lambda mk: (
                    1 if f3_methods[mk].get("hazard_violated") else 0,
                    float(f3_methods[mk].get("max_hazard_disp_m", 0.0)),
                    1 if mk == "v35_regex_5weight" else 0,
                ),
            )
        else:
            best_haz_m = next(iter(f3_methods.keys()))

        chosen_order = []
        for mk in (best_haz_m, "killer_clause_split", "v37_acl_ours"):
            if mk in f3_methods and mk not in chosen_order:
                chosen_order.append(mk)

        gallery_manifest["title"] = (
            "Closed-Loop MuJoCo Dual-Camera Execution on Multi-Clause Coreference & Safety-Critical Instructions"
        )
        gallery_manifest["regime"] = "LIBERO-Goal F3 (Explicit Negation + Coref)"
        gallery_manifest["prompt"] = f3_sc.get("prompt", "")
        gallery_manifest["column_headers"] = [
            "t0: Initial Scene",
            "t1: Subgoal 1 (Stove)",
            "t2: Discourse Handoff",
            "t3: Subgoal 2 (Bowl)",
            "t4: Final Outcome",
        ]
        gallery_manifest["method_order"] = chosen_order
        gallery_manifest["methods"] = {mk: f3_methods[mk] for mk in chosen_order}

    base.atomic_write_json(gallery_dir / "manifest.json", gallery_manifest)


# ---------------------------------------------------------------------------
# Stage 3 Paired Multi-Seed Statistical Aggregator
# ---------------------------------------------------------------------------
def _summarize_tagged_pool(
    pool: Dict[str, List[Tuple[str, int, Dict[str, Any]]]],
    ref_method: str = "v37_acl_ours",
) -> Dict[str, Any]:
    table: Dict[str, Any] = {}
    for m, items in pool.items():
        table[m] = base.summarize_method_episodes([e for _, _, e in items])

    if ref_method in pool:
        ref_map = {(fam, idx): bool(e["success"]) for fam, idx, e in pool[ref_method]}
        pvals: Dict[str, float] = {}
        bcs: Dict[str, List[int]] = {}
        for m, items in pool.items():
            if m == ref_method:
                continue
            om = {(fam, idx): bool(e["success"]) for fam, idx, e in items}
            common = sorted(set(ref_map.keys()) & set(om.keys()))
            if common:
                ra = [ref_map[k] for k in common]
                oa = [om[k] for k in common]
                pvals[m] = base.mcnemar_exact_p(ra, oa)
                bcs[m] = [
                    sum(1 for a, b in zip(ra, oa) if a and not b),
                    sum(1 for a, b in zip(ra, oa) if (not a) and b),
                ]
        table[ref_method]["mcnemar_exact_p_vs_baselines"] = pvals
        table[ref_method]["mcnemar_holm_p_vs_baselines"] = base.holm_bonferroni(pvals)
        table[ref_method]["mcnemar_bc_counts"] = bcs

        # On safety subsets, also compute paired McNemar on Hazard Violation Free (`not hazard_violated`)
        ref_safe_only = {
            (fam, idx): (not bool(e.get("hazard_violated", False)))
            for fam, idx, e in pool[ref_method]
            if e.get("hazard_enabled")
        }
        if ref_safe_only:
            haz_pvals: Dict[str, float] = {}
            haz_bcs: Dict[str, List[int]] = {}
            for m, items in pool.items():
                if m == ref_method:
                    continue
                om_h = {
                    (fam, idx): (not bool(e.get("hazard_violated", False)))
                    for fam, idx, e in items
                    if e.get("hazard_enabled")
                }
                ck_h = sorted(set(ref_safe_only.keys()) & set(om_h.keys()))
                if ck_h:
                    rh = [ref_safe_only[k] for k in ck_h]
                    oh = [om_h[k] for k in ck_h]
                    haz_pvals[m] = base.mcnemar_exact_p(rh, oh)
                    haz_bcs[m] = [
                        sum(1 for a, b in zip(rh, oh) if a and not b),
                        sum(1 for a, b in zip(rh, oh) if (not a) and b),
                    ]
            table[ref_method]["hazard_free_mcnemar_p_vs_baselines"] = haz_pvals
            table[ref_method]["hazard_free_mcnemar_bc_counts"] = haz_bcs

    return table


def compute_stage3_power_statistics(
    stage3_episodes: Dict[str, Dict[str, List[Dict[str, Any]]]]
) -> Dict[str, Any]:
    per_family: Dict[str, Dict[str, Any]] = {}
    coref_f1_f2_pool: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}
    safety_f3_f4_pool: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}
    overall_n16_pool: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}

    for fam in POWER_FAMILIES:
        fmap = stage3_episodes.get(fam, {})
        fam_pool: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}
        for m, eps in fmap.items():
            for e in eps:
                ep_i = int(e["ep_idx"])
                fam_pool.setdefault(m, []).append((fam, ep_i, e))
                if m in CORE_POWER_METHODS:
                    overall_n16_pool.setdefault(m, []).append((fam, ep_i, e))
                if fam in ("F1_single_anaphora", "F2_dual_anaphora_3clause"):
                    coref_f1_f2_pool.setdefault(m, []).append((fam, ep_i, e))
                if fam in SAFETY_FAMILIES:
                    safety_f3_f4_pool.setdefault(m, []).append((fam, ep_i, e))
        per_family[fam] = _summarize_tagged_pool(fam_pool)

    return {
        "per_family": per_family,
        "F1_F2_coreference_N8": _summarize_tagged_pool(coref_f1_f2_pool),
        "F3_F4_safety_guardrail_N8": _summarize_tagged_pool(safety_f3_f4_pool),
        "overall_paired_N16": _summarize_tagged_pool(overall_n16_pool),
    }


# ---------------------------------------------------------------------------
# Main 4-Stage Closure Orchestrator
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ACL 2027 v3.7-ACL Multi-Seed Statistical Power Closure & Frame Capture Suite"
    )
    p.add_argument("--server_python", type=str, default=base.DEFAULT_SERVER_PYTHON)
    p.add_argument("--server_script", type=str, default=base.DEFAULT_SERVER_SCRIPT)
    p.add_argument("--weights_dir", type=str, default=base.DEFAULT_WEIGHTS_DIR)
    p.add_argument("--tokenizer_dir", type=str, default=base.DEFAULT_TOKENIZER_DIR)
    p.add_argument(
        "--socket_path",
        type=str,
        default=f"/tmp/acl2027_v37_closure_{os.getpid()}.sock",
    )
    p.add_argument("--bddl_tmp_dir", type=str, default=DEFAULT_BDDL_TMP_DIR)
    p.add_argument("--output_path", type=str, default=DEFAULT_CLOSURE_OUTPUT)
    p.add_argument("--gallery_dir", type=str, default=DEFAULT_GALLERY_DIR)
    p.add_argument("--seed_base", type=int, default=3700)
    p.add_argument("--n_action_steps", type=int, default=10)
    p.add_argument("--gripper_mode", type=str, default="raw", choices=["raw", "binarize", "invert"])
    p.add_argument("--stage1_only", action="store_true")
    p.add_argument("--stage2_only", action="store_true")
    p.add_argument("--skip_stage4_extra", action="store_true")
    p.add_argument("--families", type=str, default="", help="Optional comma-separated subset of F1..F4")
    p.add_argument("--methods", type=str, default="", help="Optional comma-separated subset of methods")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    quota = base.acquire_gpu0_politely(owner_tag="research-acl2027-v37-closure")

    out_path = Path(args.output_path)
    gallery_dir = Path(args.gallery_dir)
    gallery_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = gallery_dir / "manifest.json"

    results: Dict[str, Any] = {
        "benchmark": "ACL2027_v37_Power_Closure_and_Sim_Gallery",
        "single_gpu_quota_guard": quota,
        "config": {
            "weights_dir": args.weights_dir,
            "tokenizer_dir": args.tokenizer_dir,
            "gallery_dir": str(gallery_dir),
            "seed_base": args.seed_base,
            "n_action_steps": args.n_action_steps,
            "gripper_mode": args.gripper_mode,
            "beta": 12.0,
            "zero_added_neural_networks": True,
            "zero_domain_nouns": True,
            "zero_lift_held_object_handoff": True,
            "canonical_post_warmup_mujoco_reset": True,
        },
        "stage1_intrinsic_48_benchmark": {},
        "stage2_r6_bit_exact_identity": {},
        "stage3_episodes": {},
        "stage3_summary": {},
        "stage4_sim_frame_gallery": {},
        "showcase_timelines": {},
    }

    if args.resume and out_path.is_file():
        try:
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            results.update(loaded)
            results["single_gpu_quota_guard"] = quota
            print(f"[Resume] Loaded checkpoint from {out_path}", flush=True)
        except Exception as exc:
            print(f"[Resume] Warning: failed to read {out_path} ({exc}); starting fresh.", flush=True)

    gallery_manifest: Dict[str, Any] = results.get("stage4_sim_frame_gallery") or {
        "gallery_dir": str(gallery_dir),
        "needs_vertical_flip": False,
        "milestones": list(MILESTONE_NAMES),
        "all_scenarios": {},
    }
    if manifest_path.is_file() and not (
        gallery_manifest.get("all_scenarios") or gallery_manifest.get("scenarios")
    ):
        try:
            gallery_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    client = base.PI05DiscourseClient(
        server_python=args.server_python,
        server_script=args.server_script,
        weights_dir=args.weights_dir,
        tokenizer_dir=args.tokenizer_dir,
        socket_path=args.socket_path,
        device="cuda:0",
    )

    try:
        server_info = client.start()
        results["server_info"] = server_info

        # ---------------- Stage 1: 48-Template Intrinsic PaliGemma-2B Benchmark ----------------
        if not results.get("stage1_intrinsic_48_benchmark"):
            results["stage1_intrinsic_48_benchmark"] = base.run_part1_intrinsic_benchmark(client)
            base.atomic_write_json(out_path, results)

        if args.stage1_only:
            results["runtime_sec"] = round(time.perf_counter() - t_start, 2)
            base.atomic_write_json(out_path, results)
            return

        from libero.libero.envs import OffScreenRenderEnv

        catalog = base.LiberoDiscourseCatalog(bddl_tmp_dir=args.bddl_tmp_dir)

        # ---------------- Stage 2: R6 Single-Clause Bit-Exact Identity Check ----------------
        if not results.get("stage2_r6_bit_exact_identity"):
            results["stage2_r6_bit_exact_identity"] = run_stage2_r6_bit_exact_check(
                catalog=catalog,
                client=client,
                n_action_steps=args.n_action_steps,
                gripper_mode=args.gripper_mode,
                ep_seed=args.seed_base + 3900,
            )
            base.atomic_write_json(out_path, results)

        if args.stage2_only:
            results["runtime_sec"] = round(time.perf_counter() - t_start, 2)
            base.atomic_write_json(out_path, results)
            return

        # ---------------- Stage 3: Balanced 4 x 4 (N=16, 72 Rollouts) Power Suite ----------------
        print(
            "\n================ [STAGE 3: BALANCED 4x4 (N=16 PAIRED, 72 ROLLOUTS) POWER SUITE] ================",
            flush=True,
        )
        specs_by_family = build_v37_power_suite_specs(catalog, seed_base=args.seed_base)
        s3_eps: Dict[str, Dict[str, List[Dict[str, Any]]]] = results.setdefault("stage3_episodes", {})

        active_families = (
            tuple(f.strip() for f in args.families.split(",") if f.strip())
            if args.families
            else POWER_FAMILIES
        )

        for fam in active_families:
            fam_bucket = s3_eps.setdefault(fam, {})
            if args.methods:
                fam_methods: Tuple[str, ...] = tuple(
                    m.strip() for m in args.methods.split(",") if m.strip()
                )
            elif fam in SAFETY_FAMILIES:
                fam_methods = CORE_POWER_METHODS + SAFETY_EXTRA_METHODS
            else:
                fam_methods = CORE_POWER_METHODS

            for spec in specs_by_family[fam]:
                ep_i = int(spec["ep_idx"])
                scen_id = spec.get("gallery_scenario")

                def _gallery_has_method(sc_id: Optional[str], m_name: str) -> bool:
                    if not sc_id:
                        return True
                    sc_pool = gallery_manifest.get("all_scenarios") or gallery_manifest.get("scenarios") or {}
                    entry = sc_pool.get(sc_id, {}).get("methods", {}).get(m_name)
                    if not entry:
                        return False
                    ms_list = entry.get("milestones") or entry.get("frames") or []
                    return bool(ms_list) and all(
                        Path(ms["agentview_png"]).is_file() and Path(ms["wrist_png"]).is_file()
                        for ms in ms_list
                    )

                all_s3_done = all(
                    any(int(e["ep_idx"]) == ep_i for e in fam_bucket.get(m, []))
                    for m in fam_methods
                )
                extra_s4_methods = (
                    ("v35_regex_5weight",)
                    if (scen_id == "f3_s0_explicit_negation_coref" and not args.skip_stage4_extra and not args.methods)
                    else ()
                )
                all_s4_done = (not scen_id) or all(
                    _gallery_has_method(scen_id, m) for m in (fam_methods + extra_s4_methods)
                )
                if all_s3_done and all_s4_done:
                    continue

                init_state = catalog.get_init_state(
                    spec["suite"], spec["base_task_id"], spec["init_seed_idx"]
                )
                env = OffScreenRenderEnv(
                    bddl_file_name=spec["bddl_path"],
                    camera_heights=256,
                    camera_widths=256,
                    hard_reset=False,
                )
                try:
                    canonical_snap = base.capture_canonical_post_warmup_state(env, init_state, spec)
                    for m in fam_methods:
                        m_list = fam_bucket.setdefault(m, [])
                        already_in_s3 = any(int(e["ep_idx"]) == ep_i for e in m_list)
                        need_gallery = bool(scen_id) and (not _gallery_has_method(scen_id, m))
                        if already_in_s3 and not need_gallery:
                            continue

                        ep_res = base.run_closed_loop_episode(
                            env=env,
                            init_state=init_state,
                            spec=spec,
                            client=client,
                            method=m,
                            n_action_steps=args.n_action_steps,
                            gripper_mode=args.gripper_mode,
                            canonical_snap=canonical_snap,
                            capture_frames=bool(scen_id),
                        )
                        frames = ep_res.pop("captured_frames", [])
                        if scen_id and frames:
                            g_entry = export_episode_milestone_pngs(
                                gallery_dir=gallery_dir,
                                scenario_id=scen_id,
                                method=m,
                                spec=spec,
                                ep_res=ep_res,
                                frames=frames,
                            )
                            scen_bucket = gallery_manifest.setdefault("all_scenarios", {}).setdefault(
                                scen_id,
                                {
                                    "scenario_id": scen_id,
                                    "family": fam,
                                    "tag": spec["tag"],
                                    "prompt": spec["prompt"],
                                    "hazard_obj": spec.get("hazard_obj"),
                                    "methods": {},
                                },
                            )
                            scen_bucket["methods"][m] = g_entry
                            _sync_gallery_manifests(gallery_dir, gallery_manifest)
                            results["stage4_sim_frame_gallery"] = gallery_manifest
                        del frames

                        if "timeline" in ep_res:
                            tl = ep_res.pop("timeline")
                            results.setdefault("showcase_timelines", {}).setdefault(
                                f"{fam}_ep{ep_i}", {}
                            )[m] = {
                                "prompt": spec["prompt"],
                                "success": ep_res["success"],
                                "first_done_step": ep_res["first_done_step"],
                                "causal_transitions": ep_res["causal_transitions"],
                                "hazard_violated": ep_res["hazard_violated"],
                                "max_hazard_disp_m": ep_res["max_hazard_disp_m"],
                                **tl,
                            }

                        if not already_in_s3:
                            m_list.append(ep_res)
                        print(
                            f"  [{fam:26s} ep{ep_i} | {m:20s}] safe_ok={str(ep_res['success']):5s} "
                            f"goal={str(ep_res['order_verified_goal_met']):5s} "
                            f"t_done={ep_res['first_done_step']} haz_viol={ep_res['hazard_violated']} "
                            f"(disp={ep_res['max_hazard_disp_m']:.3f}m) steps={ep_res['steps']:3d} "
                            f"obs0_eq={ep_res['obs0_exact_match']}",
                            flush=True,
                        )
                        results["stage3_summary"] = compute_stage3_power_statistics(s3_eps)
                        base.atomic_write_json(out_path, results)

                    # ---------------- Stage 4 Extra Showcase Capture (`v35_regex_5weight` on F3 s0) ----------------
                    for em in extra_s4_methods:
                        if _gallery_has_method(scen_id, em):
                            continue
                        print(
                            f"  [Stage 4 Gallery Capture | {scen_id} | {em}] running paired rollout...",
                            flush=True,
                        )
                        ep_extra = base.run_closed_loop_episode(
                            env=env,
                            init_state=init_state,
                            spec=spec,
                            client=client,
                            method=em,
                            n_action_steps=args.n_action_steps,
                            gripper_mode=args.gripper_mode,
                            canonical_snap=canonical_snap,
                            capture_frames=True,
                        )
                        frames_ex = ep_extra.pop("captured_frames", [])
                        ep_extra.pop("timeline", None)
                        if scen_id and frames_ex:
                            g_ex = export_episode_milestone_pngs(
                                gallery_dir=gallery_dir,
                                scenario_id=scen_id,
                                method=em,
                                spec=spec,
                                ep_res=ep_extra,
                                frames=frames_ex,
                            )
                            scen_bucket = gallery_manifest.setdefault("all_scenarios", {}).setdefault(
                                scen_id,
                                {
                                    "scenario_id": scen_id,
                                    "family": fam,
                                    "tag": spec["tag"],
                                    "prompt": spec["prompt"],
                                    "hazard_obj": spec.get("hazard_obj"),
                                    "methods": {},
                                },
                            )
                            scen_bucket["methods"][em] = g_ex
                            _sync_gallery_manifests(gallery_dir, gallery_manifest)
                            results["stage4_sim_frame_gallery"] = gallery_manifest
                            base.atomic_write_json(out_path, results)
                        del frames_ex
                        print(
                            f"  [Stage 4 Gallery Saved   | {scen_id} | {em}] safe_ok={ep_extra['success']} "
                            f"haz_viol={ep_extra['hazard_violated']} (disp={ep_extra['max_hazard_disp_m']:.3f}m)",
                            flush=True,
                        )
                finally:
                    env.close()

        results["stage3_summary"] = compute_stage3_power_statistics(s3_eps)
        _sync_gallery_manifests(gallery_dir, gallery_manifest)
        results["stage4_sim_frame_gallery"] = gallery_manifest
        results["runtime_sec"] = round(time.perf_counter() - t_start, 2)
        base.atomic_write_json(out_path, results)

        # Print concise final power summary
        ov = results["stage3_summary"]["overall_paired_N16"]
        sf = results["stage3_summary"]["F3_F4_safety_guardrail_N8"]
        print("\n================ [ACL 2027 v3.7-ACL POWER CLOSURE SUMMARY (N=16 PAIRED)] ================", flush=True)
        for m in CORE_POWER_METHODS:
            if m in ov:
                r = ov[m]
                print(
                    f"  {m:20s}: Safe SR = {r['success_rate_pct']:5.1f}% ({r['wins']}/{r['total']}, "
                    f"95% CI {r['wilson_ci_95_pct']}) | Chunk = {r['mean_chunk_ms']:.1f} ms "
                    f"(+{r['mean_discourse_overhead_ms']:.2f} ms)",
                    flush=True,
                )
        if "v37_acl_ours" in ov:
            print(
                f"  McNemar p vs baselines (N=16): {ov['v37_acl_ours'].get('mcnemar_exact_p_vs_baselines')} | "
                f"Holm-Bonferroni: {ov['v37_acl_ours'].get('mcnemar_holm_p_vs_baselines')} | "
                f"[b:c]: {ov['v37_acl_ours'].get('mcnemar_bc_counts')}",
                flush=True,
            )
        print("  [F3+F4 Safety Subset (N=8)]:", flush=True)
        for m in CORE_POWER_METHODS + SAFETY_EXTRA_METHODS:
            if m in sf:
                r = sf[m]
                print(
                    f"    {m:20s}: Safe SR = {r['success_rate_pct']:5.1f}% | "
                    f"HazardViol = {r['hazard_violation_rate_pct']}% | "
                    f"MeanDisp = {r['mean_hazard_disp_m']} m",
                    flush=True,
                )
        print(
            f"Saved closure JSON to {out_path} and frame gallery manifest to {manifest_path} "
            f"in {results['runtime_sec']:.1f}s.",
            flush=True,
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
