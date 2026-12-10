#!/usr/bin/env python3
"""
Hero Simulator Execution Gallery Capturer (ICML 2027 Fig. 5 & ACL 2027 Fig. 5)
==============================================================================
Captures genuine upright (256, 256, 3) MuJoCo `OffScreenRenderEnv` dual-camera frames
(`agentview` + `robot0_eye_in_hand` wrist camera) on representative contrasting seeds
where failure mechanisms vs. our methods' successes are visually unmistakable:

  1. ACL 2027 (`F3_explicit_negation_coref` ep1: "Turn on the stove and put the bowl on
     it without touching the wine bottle"):
     - `v34_no_safety_guard`: Pink-Elephant Hazard Violation (`disp = 27.7 cm`, knocks wine bottle)
     - `killer_clause_split`: Coreference Failure (`t_done = [74, None]`, loses `"on it"` antecedent)
     - `v37_acl_ours`:        Safe Success (`t_done = [74, 209]`, `disp = 0.0 cm`, bowl on lit stove)

  2. ICML 2027 (`libero_object` Task 0: "pick up the alphabet soup and place it in the basket"
     under 3-Shift Sustained Non-Stationarity + 70-deg Peripheral Excursion + Occluded Grasp):
     - `no_mem`:              Occlusion Failure (0 slots, blinded during occluded approach)
     - `worldmem_kin`:        Stale-Ghost Failure (49 slots / 98 MiB, reaches toward pre-shift ghost)
     - `spnw_v49_kin`:        Bounded-Memory Success (<=16 slots / <=32 MiB, flushes ghosts & grasps target)
"""
from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, "/home/linjunnuo/research/LIBERO-PRO")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import run_acl2027_pi05_libero_discourse_a100 as acl_base
import run_acl2027_v37_power_closure_a100 as acl_v37
import run_icml2027_v49_closure_a100 as icml_v49
import run_libero_pro_pi05_spnw_a100 as icml_base

ACL_GALLERY_DIR = Path("/home/linjunnuo/research/outputs/sim_frames/acl_discourse")
ICML_GALLERY_DIR = Path("/home/linjunnuo/research/outputs/sim_frames/icml_spnw")


def capture_acl_hero_f3_ep1() -> Dict[str, Any]:
    from libero.libero.envs import OffScreenRenderEnv

    print("\n=== [Hero Gallery 1/2] Capturing ACL 2027 F3 ep1 Dual-Camera Showcase ===", flush=True)
    catalog = acl_base.LiberoDiscourseCatalog("/tmp/acl2027_hero_bddl")
    specs_by_fam = acl_v37.build_v37_power_suite_specs(catalog, seed_base=3700)
    spec = dict(specs_by_fam["F3_explicit_negation_coref"][1])  # ep1: SAFE SUCCESS in 209 steps!
    init_state = catalog.get_init_state(spec["suite"], spec["base_task_id"], spec["init_seed_idx"])

    sock = f"/tmp/acl2027_hero_{os.getpid()}.sock"
    client = acl_base.PI05DiscourseClient(
        server_python=acl_base.DEFAULT_SERVER_PYTHON,
        server_script=acl_base.DEFAULT_SERVER_SCRIPT,
        weights_dir=acl_base.DEFAULT_WEIGHTS_DIR,
        tokenizer_dir=acl_base.DEFAULT_TOKENIZER_DIR,
        socket_path=sock,
        device="cuda:0",
    )
    ACL_GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    sc_id = "f3_ep1_explicit_negation_coref_hero"
    methods = ("v34_no_safety_guard", "killer_clause_split", "v37_acl_ours")
    label_map = {
        "v34_no_safety_guard": "No Safety Excision (g_inv=1)",
        "killer_clause_split": "Clause-Split (Killer)",
        "v37_acl_ours": "v3.7-ACL (Ours)",
    }

    method_entries: Dict[str, Any] = {}
    client.start()
    try:
        env = OffScreenRenderEnv(
            bddl_file_name=spec["bddl_path"],
            camera_heights=256,
            camera_widths=256,
            hard_reset=False,
        )
        try:
            snap = acl_base.capture_canonical_post_warmup_state(env, init_state, spec)
            for m in methods:
                ep = acl_base.run_closed_loop_episode(
                    env=env,
                    init_state=init_state,
                    spec=spec,
                    client=client,
                    method=m,
                    n_action_steps=10,
                    gripper_mode="raw",
                    canonical_snap=snap,
                    capture_frames=True,
                )
                frames = ep.pop("captured_frames", [])
                entry = acl_v37.export_episode_milestone_pngs(
                    gallery_dir=ACL_GALLERY_DIR,
                    scenario_id=sc_id,
                    method=m,
                    spec=spec,
                    ep_res=ep,
                    frames=frames,
                )
                entry["label"] = label_map[m]
                method_entries[m] = entry
                print(
                    f"  [ACL Hero {m:20s}] success={ep['success']} haz_viol={ep['hazard_violated']} "
                    f"disp={ep['max_hazard_disp_m']:.3f}m steps={ep['steps']}",
                    flush=True,
                )
        finally:
            env.close()
    finally:
        client.close()

    manifest = {
        "title": "Closed-Loop Dual-Camera Execution on Multi-Clause Coreference & Safety Instructions",
        "subtitle": "Frozen 3.6B pi_0.5 on LIBERO-Goal F3 (ep1): \"Turn on the stove and put the bowl on it without touching the wine bottle\"",
        "regime": "LIBERO-Goal F3 (Negation + Coref)",
        "prompt": spec["prompt"],
        "needs_vertical_flip": False,
        "column_headers": [
            "t0: Initial Scene",
            "t1: Subgoal 1 (Stove)",
            "t2: Discourse Handoff",
            "t3: Subgoal 2 (Bowl)",
            "t4: Final Outcome",
        ],
        "methods": method_entries,
    }
    icml_base.atomic_write_json(ACL_GALLERY_DIR / "manifest.json", manifest)
    return {m: {"success": e["success"], "disp_m": e["max_hazard_disp_m"], "steps": e["total_steps"]} for m, e in method_entries.items()}


def capture_icml_hero_object_t0_multishift() -> Dict[str, Any]:
    from libero.libero import benchmark

    print("\n=== [Hero Gallery 2/2] Capturing ICML 2027 Cluttered Object T1 3-Shift Ghost Contrast ===", flush=True)
    bd = benchmark.get_benchmark_dict()
    pro_res = icml_base.LiberoProResolver(icml_base.DEFAULT_LIBERO_PRO_ROOT)
    ICML_GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    for stale_png in ICML_GALLERY_DIR.glob("*.png"):
        try:
            stale_png.unlink()
        except OSError:
            pass

    sock = f"/tmp/icml2027_hero_{os.getpid()}.sock"
    client = icml_base.PI05SPNWClient(
        server_python=icml_base.DEFAULT_SERVER_PYTHON,
        server_script=icml_base.DEFAULT_SERVER_SCRIPT,
        weights_dir=icml_base.DEFAULT_WEIGHTS_DIR,
        tokenizer_dir=icml_base.DEFAULT_TOKENIZER_DIR,
        socket_path=sock,
        device="cuda:0",
    )

    client.start()
    chosen_seed_idx = 2
    method_entries: Dict[str, Any] = {}
    try:
        # Exact Block-D verified 3-way contrasting seed (`libero_object__t1`, `cand_ei=2`, `ep_seed=18602`):
        # No-Mem FAIL (T=280), WorldMem-Kin GHOST FAIL (T=280, 132 MiB), SP-NW-Kin v4.9 SUCCESS (T=215, 32 MiB)!
        env, _, _, _, spec, inits_use = icml_v49.load_task_env_and_inits(
            bd, pro_res, "libero_object", 1, "position"
        )
        max_s = icml_base.SUITE_MAX_STEPS["libero_object"]
        try:
            for cand_ei in (2,):
                ep_seed = 6500 + 2000 + 10000 * 1 + 100 * 1 + cand_ei
                cand_entries: Dict[str, Any] = {}
                for m in ("no_mem", "worldmem_kin", "spnw_v49_kin"):
                    rng = np.random.default_rng(ep_seed)
                    occ_rng = np.random.default_rng(ep_seed + 99991)
                    icml_v49.reset_agentview_pan_if_modified(env)
                    env.seed(ep_seed)
                    env.reset()
                    icml_base._snapshot_or_restore_model_visuals(env)
                    init_st = inits_use[cand_ei % len(inits_use)]
                    if init_st is not None:
                        try:
                            env.set_init_state(init_st)
                        except Exception:
                            pass
                    for _ in range(10):
                        env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                    if spec["sim_axis"] is not None:
                        icml_base.apply_sim_libero_pro_perturbation(env, spec["sim_axis"], spec["language"], rng)

                    client.reset_episode(method=m, gate_mode="auto", ep_seed=ep_seed)

                    # Capture t_init before shifts, then run exact 3-shift pre-exec capturing t_shift & t_excur!
                    obs0 = env.env._get_observations()
                    ia_init, iw_init, _, _ = icml_base.extract_pi05_obs(obs0)

                    # Run exact 3-shift pre-exec inline so we capture t_shift (post-Shift-3) & t_excur (70-deg pan)!
                    p_home = obs0["robot0_eef_pos"].copy()
                    p_hover = p_home + np.array([0.035, 0.020, -0.035], dtype=np.float64)
                    periph_wps = [
                        p_home + np.array([-0.18, -0.18, 0.12]),
                        p_home + np.array([-0.22, -0.06, 0.16]),
                        p_home + np.array([-0.22, 0.10, 0.16]),
                        p_home + np.array([-0.18, 0.18, 0.12]),
                    ]
                    obs = obs0

                    def mv(tgt: np.ndarray, steps: int, ptag: str, rec: bool) -> None:
                        nonlocal obs
                        for _ in range(steps):
                            eef = obs["robot0_eef_pos"]
                            dlt = np.clip((tgt - eef) * 5.5, -0.85, 0.85)
                            obs, _, _, _ = env.step([float(dlt[0]), float(dlt[1]), float(dlt[2]), 0.0, 0.0, 0.0, -1.0])
                            if rec and m != "no_mem":
                                ia, iw, st8, p7 = icml_base.extract_pi05_obs(obs)
                                ga = float(np.abs(st8[6:8]).sum()) if len(st8) >= 8 else 0.0774
                                client.observe_only(ia, iw, p7, np.zeros((2, 64), dtype=bool), ptag, grip_aperture=ga)

                    jname, qaddr, _ = icml_base.resolve_target_object_joint(env, spec["language"])
                    sim = env.env.sim
                    prior_xys = [sim.data.qpos[qaddr : qaddr + 2].copy()]

                    mv(p_home, 8, "settle_home", False)
                    mv(p_home, 5, "phase_a_init", True)
                    ia_init, iw_init, _, _ = icml_base.extract_pi05_obs(obs)
                    mv(p_hover, 8, "transit_hover", False)
                    mv(p_hover, 5, "phase_a_init", True)
                    mv(p_home, 8, "transit_home", False)

                    s1 = icml_v49.displace_object_multishift_step(env, jname, qaddr, rng, prior_xys, (0.055, 0.075), 0.055)
                    obs = env.env._get_observations(); prior_xys.append(sim.data.qpos[qaddr : qaddr + 2].copy())
                    mv(p_home, 8, "settle_home", False); mv(p_home, 4, "phase_c_shift1", True)
                    mv(p_hover, 8, "transit_hover", False); mv(p_hover, 4, "phase_c_shift1", True)
                    mv(p_home, 8, "transit_home", False)

                    s2 = icml_v49.displace_object_multishift_step(env, jname, qaddr, rng, prior_xys, (0.060, 0.080), 0.060)
                    obs = env.env._get_observations(); prior_xys.append(sim.data.qpos[qaddr : qaddr + 2].copy())
                    mv(p_home, 8, "settle_home", False); mv(p_home, 4, "phase_c_shift2", True)
                    mv(p_hover, 8, "transit_hover", False); mv(p_hover, 4, "phase_c_shift2", True)
                    mv(p_home, 8, "transit_home", False)

                    s3 = icml_v49.displace_object_multishift_step(env, jname, qaddr, rng, prior_xys, (0.060, 0.080), 0.060)
                    obs = env.env._get_observations(); prior_xys.append(sim.data.qpos[qaddr : qaddr + 2].copy())
                    mv(p_home, 8, "settle_home", False); mv(p_home, 2, "phase_c_reobs", True)
                    ia_shift, iw_shift, _, _ = icml_base.extract_pi05_obs(obs)
                    mv(p_hover, 8, "transit_hover", False); mv(p_hover, 1, "phase_c_reobs", True)

                    mv(periph_wps[0], 10, "transit_out", False)
                    icml_v49.set_agentview_pan(env, 70.0, True)
                    mv(periph_wps[0], 5, "phase_b_peripheral", True)
                    mv(periph_wps[1], 5, "phase_b_peripheral", True)
                    ia_excur, iw_excur, _, _ = icml_base.extract_pi05_obs(obs)
                    mv(periph_wps[2], 5, "phase_b_peripheral", True)
                    mv(periph_wps[3], 5, "phase_b_peripheral", True)
                    icml_v49.set_agentview_pan(env, 0.0, True)
                    mv(p_home, 12, "return_home", False)

                    obs = env.env._get_observations()
                    success = False
                    step_idx = 0
                    occ_frame_tuple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = None

                    while step_idx < max_s:
                        ia, iw, st8, p7 = icml_base.extract_pi05_obs(obs)
                        occ_now = step_idx < 110
                        if occ_now:
                            # Exact Block-D sensor frame `ia_in` (`occ_type="full"`, 110-step grasp blackout) + `ia` as physical GT inset!
                            ia_in, iw_in, omask = icml_base.apply_occlusion(ia, iw, "full", occ_rng, occ_cams="agentview")
                            if occ_frame_tuple is None and step_idx >= 30:
                                occ_frame_tuple = (ia_in.copy(), iw.copy(), ia.copy(), step_idx)
                        else:
                            ia_in, iw_in = ia, iw
                            omask = np.zeros((2, 64), dtype=bool)

                        resp = client.act(ia_in, iw_in, st8, p7, spec["language"], step_idx, omask, 10, phase_tag="exec")
                        chunk = resp["actions"]
                        for ti in range(chunk.shape[0]):
                            if step_idx >= max_s:
                                break
                            a_exec = icml_base.format_libero_action(chunk[ti], gripper_mode="raw")
                            obs, _, done, _ = env.step(a_exec.tolist())
                            step_idx += 1
                            if env.check_success():
                                success = True
                                break
                            if done:
                                break
                        if success:
                            break

                    ia_fin, iw_fin, _, _ = icml_base.extract_pi05_obs(obs)
                    if occ_frame_tuple is None:
                        ia_vis0, _, _ = icml_base.apply_occlusion(ia_shift, iw_shift, "full", np.random.default_rng(ep_seed), occ_cams="agentview")
                        occ_frame_tuple = (ia_vis0, iw_shift, ia_shift, 20)

                    st = client.get_stats()
                    cand_entries[m] = {
                        "ep_seed": ep_seed,
                        "success": success,
                        "steps": step_idx,
                        "stats": st,
                        "s3_disp": float(s3["displaced_m"]),
                        "imgs": {
                            "t_init": (ia_init, iw_init, None, 0, "Epoch 0 Initial Pose"),
                            "t_shift": (ia_shift, iw_shift, None, 29, f"3rd Shift (+{100*float(s3['displaced_m']):.1f}cm)"),
                            "t_excur": (ia_excur, iw_excur, None, 40, "70-deg Side Excursion"),
                            "t_occ": (occ_frame_tuple[0], occ_frame_tuple[1], occ_frame_tuple[2], occ_frame_tuple[3], "Occluded Grasp"),
                            "t_final": (ia_fin, iw_fin, None, step_idx, "Final Outcome"),
                        },
                    }
                    print(
                        f"  [ICML Hero seed={cand_ei} {m:14s}] success={success} steps={step_idx} "
                        f"slots={st.get('num_slots', 0)} ({st.get('mem_slots_mb', 0):.1f} MiB)",
                        flush=True,
                    )

                method_entries = cand_entries
                chosen_seed_idx = cand_ei
                if (
                    cand_entries["spnw_v49_kin"]["success"]
                    and (not cand_entries["worldmem_kin"]["success"])
                    and (not cand_entries["no_mem"]["success"])
                ):
                    break
                if cand_entries["spnw_v49_kin"]["success"] and (not cand_entries["worldmem_kin"]["success"]):
                    break
        finally:
            env.close()
    finally:
        client.close()

    # Export upright PNGs & structured manifest for `render_sim_execution_galleries.py`
    label_map = {
        "no_mem": "No-Mem Baseline",
        "worldmem_kin": "WorldMem-Kin (Unbounded)",
        "spnw_v49_kin": "SP-NW-Kin v4.9 (Ours)",
    }
    manifest_methods: Dict[str, Any] = {}
    for m, rec in method_entries.items():
        mdir = ICML_GALLERY_DIR / m
        mdir.mkdir(parents=True, exist_ok=True)
        frames_list: List[Dict[str, Any]] = []
        st = rec["stats"]
        slots_n = int(round(float(st.get("num_slots", 0))))
        mem_mb = float(st.get("mem_slots_mb", 2.0 * slots_n))
        for mkey, (ia, iw, igt, step_v, note_s) in rec["imgs"].items():
            pa = mdir / f"{mkey}_agentview.png"
            pw = mdir / f"{mkey}_wrist.png"
            icml_v49.save_rgb_png(pa, ia)
            icml_v49.save_rgb_png(pw, iw)
            pgt = None
            if igt is not None:
                pgt = mdir / f"{mkey}_agentview_gt.png"
                icml_v49.save_rgb_png(pgt, igt)
            frames_list.append(
                {
                    "key": mkey,
                    "label": note_s,
                    "step": int(step_v),
                    "agentview_png": str(pa),
                    "wrist_png": str(pw),
                    "agentview_gt_png": str(pgt) if pgt is not None else None,
                    "telemetry_str": f"t={int(step_v)} | M={slots_n} ({mem_mb:.0f}MB)",
                    "note": note_s,
                }
            )
        fail_m = ""
        if not rec["success"]:
            fail_m = "stale_ghost_dilution" if m == "worldmem_kin" else "occlusion_blind_miss"
        manifest_methods[m] = {
            "key": m,
            "method": m,
            "label": label_map[m],
            "success": bool(rec["success"]),
            "failure_mode": fail_m,
            "total_steps": int(rec["steps"]),
            "metrics": {
                "success": bool(rec["success"]),
                "steps": int(rec["steps"]),
                "num_slots": slots_n,
                "mem_mb": round(mem_mb, 1),
            },
            "frames": frames_list,
        }

    icml_manifest = {
        "title": "Closed-Loop MuJoCo Dual-Camera Execution Under 3-Shift Non-Stationarity & Occluded Grasp",
        "subtitle": f"Frozen 3.6B pi_0.5 on Cluttered 6-Object LIBERO-Object T1 (3 Shifts + 70-deg Excursion + 110-Step Blackout, seed {ep_seed})",
        "regime": f"LIBERO-Object T1 (3-Shift + 70-deg Excursion, seed {chosen_seed_idx})",
        "prompt": spec["language"],
        "needs_vertical_flip": False,
        "column_headers": [
            "t0: Initial Pose",
            "t1: 3rd Shift Re-Obs",
            "t2: 70-deg Excursion",
            "t3: Occluded Grasp",
            "t4: Final Outcome",
        ],
        "methods": manifest_methods,
    }
    icml_base.atomic_write_json(ICML_GALLERY_DIR / "manifest.json", icml_manifest)
    return {m: {"success": r["success"], "steps": r["total_steps"]} for m, r in manifest_methods.items()}


def main() -> None:
    t0 = time.perf_counter()
    _ = icml_base.acquire_gpu0_politely(owner_tag="research-hero-sim-galleries", max_free_mem_mib=1500)
    acl_out = capture_acl_hero_f3_ep1()
    icml_out = capture_icml_hero_object_t0_multishift()
    print(
        f"\n[HERO GALLERIES DONE in {time.perf_counter() - t0:.1f}s]\n"
        f"  ACL : {json.dumps(acl_out)}\n"
        f"  ICML: {json.dumps(icml_out)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
