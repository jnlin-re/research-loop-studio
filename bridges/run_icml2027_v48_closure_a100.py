#!/usr/bin/env python3
"""
ICML 2027 Track 1 — v4.8 Senior-Area-Chair Closure Suite (Single A100 GPU 0)
============================================================================
Addresses every single critique from the ICML 2027 Senior Area Chair audit (`b5409f12`)
inside ONE shared PI0.5 server session (~22 min on `node106` `GPU 0`, polite lock):

  Block 0: Auto-Gate Signal-1b Residual-Confirmation Verification on `libero_goal__t0`
           (`clean` & `pro_clean`), verifying `0.00%` static dark-stove false positives.
  Block 1: Factorized 2x2 Ablation + `recency_eta=0` Subtraction (`spnw_v48_kin`) +
           Killer Baseline `worldmem_kin` + Fast/Slow Sensorimotor Handoff Telemetry
           across all 4 suites (`Spatial T0`, `Object T0`, `Goal T1`, `LIBERO-10 T0`,
           `N=12` paired episodes/cell on `pro_occ` & `pro_dyn_revisit`, `pro_axis=position`).
  Block 2: Partial Spatial-Patch (`59.4%` center blocker) & Textured (`75%` checkerboard,
           Auto-Gate Signal 2) Occlusion + `Auto-Gate` vs `Oracle-Gate` (`N=8` paired/cell).
  Block 3: Multi-Axis Official `LIBERO-PRO` Generalization (`lan`, `object`, `environment`,
           combined with Block 1's `position` => all 4 axes, `N=48` paired OOD rollouts/method)
           + Ruler-2 Zero-Human-Label Autonomous OOD Trajectory Collection Yield.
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
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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

DEFAULT_CLOSURE_OUT = "/home/linjunnuo/research/outputs/a100_icml2027_v48_closure.json"


def summarize_paired_block(
    cell_eps: Dict[str, List[Tuple[str, int, Dict[str, Any]]]],
    ref_keys: Sequence[str] = ("spnw_v48_kin", "spnw_v48_kin@auto"),
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for mkey, tagged in cell_eps.items():
        eps = [e for _, _, e in tagged]
        summ = R.summarize_episodes(eps)
        total_sim_steps = sum(int(e["steps"]) for e in eps)
        wins = summ["wins"]
        summ["total_sim_steps"] = total_sim_steps
        summ["sim_steps_per_clean_traj"] = round(total_sim_steps / float(wins), 1) if wins > 0 else None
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


def load_task_env_and_inits(bd: Any, pro_res: R.LiberoProResolver, suite_name: str, tid: int, axis: str):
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ICML 2027 v4.8 SAC Closure Suite on GPU 0")
    p.add_argument("--output", type=str, default=DEFAULT_CLOSURE_OUT)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed_base", type=int, default=6500)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    quota = R.acquire_gpu0_politely(owner_tag="research-icml2027-v48-closure", max_free_mem_mib=1500)

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    out_path = Path(args.output)
    if args.resume and out_path.is_file():
        res = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[Resume] Loaded {out_path}", flush=True)
    else:
        res = {
            "benchmark": "ICML 2027 v4.8 SAC Closure Suite (Factorized Ablation + WorldMem-Kin + Partial/Textured Gate + 4-Axis LIBERO-PRO)",
            "hardware": quota,
            "seed_base": args.seed_base,
            "block0_dark_fixture_clean_fpr": {},
            "block1_factorized_ablation": {"raw": {}, "summary": {}},
            "block2_occ_modalities_and_oracle_gate": {"raw": {}, "summary": {}},
            "block3_multiaxis_libero_pro_yield": {"raw": {}, "summary": {}},
        }

    t0 = time.perf_counter()
    pro_res = R.LiberoProResolver(R.DEFAULT_LIBERO_PRO_ROOT)
    sock_path = f"/tmp/pi05_v48_closure_{os.getpid()}.sock"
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
        # Block 0: Verify 0.00% Clean FPR on `libero_goal__t0` dark stove
        # ------------------------------------------------------------------
        if not res["block0_dark_fixture_clean_fpr"].get("done"):
            print("\n=== [Block 0] Auto-Gate Dark-Fixture Clean FPR Check (libero_goal__t0) ===", flush=True)
            suite_g = bd["libero_goal"]()
            task_g0 = suite_g.get_task(0)
            bddl_g0 = os.path.join(get_libero_path("bddl_files"), task_g0.problem_folder, task_g0.bddl_file)
            inits_g0 = suite_g.get_task_init_states(0)
            env_g0 = OffScreenRenderEnv(bddl_file_name=bddl_g0, camera_heights=256, camera_widths=256, hard_reset=False)
            b0_out: Dict[str, Any] = {}
            try:
                for reg in ("clean", "pro_clean"):
                    b0_out[reg] = {}
                    for m in ("no_mem", "spnw_v48_kin"):
                        eps = []
                        for ei in range(3):
                            ep_seed = args.seed_base + ei
                            ep = R.evaluate_episode(
                                env=env_g0,
                                init_state=inits_g0[ei],
                                task_language=task_g0.language,
                                client=client,
                                method=m,
                                gate_mode="auto",
                                regime=reg,
                                ep_seed=ep_seed,
                                sim_axis="position" if reg == "pro_clean" else None,
                                max_steps=R.SUITE_MAX_STEPS["libero_goal"],
                                n_action_steps=10,
                                occ_type="full",
                                occ_mode="bursts",
                                occ_start_step=0,
                                occ_end_step=300,
                                occ_cams="agentview",
                            )
                            eps.append(ep)
                        s = R.summarize_episodes(eps)
                        b0_out[reg][m] = s
                        print(f"  [Block0 {reg:10s}] {m:16s}: SR={s['success_rate_pct']:5.1f}% | FPR={s['autogate_fpr']:.6f} | subs={s['mean_substitutions']:.2f}", flush=True)
            finally:
                env_g0.close()
            b0_out["done"] = True
            res["block0_dark_fixture_clean_fpr"] = b0_out
            R.atomic_write_json(out_path, res)

        # ------------------------------------------------------------------
        # Block 1: Factorized 2x2 Ablation + eta=0 Subtraction + WorldMem-Kin
        # ------------------------------------------------------------------
        b1_methods = (
            "no_mem",
            "spnw_v45",
            "spnw_se3_abstain",
            "spnw_kin_no_abstain",
            "worldmem_kin",
            "spnw_v47_kin",
            "spnw_v48_kin",
        )
        b1_regimes = ("pro_occ", "pro_dyn_revisit")
        print("\n=== [Block 1] Factorized 2x2 Ablation + eta=0 + WorldMem-Kin (4 Suites x 3 Eps, axis=position) ===", flush=True)
        for sname, tid, s_idx in CANONICAL_TASKS:
            tkey = f"{sname}__t{tid}"
            t_raw = res["block1_factorized_ablation"]["raw"].setdefault(tkey, {})
            if all(reg in t_raw and all(m in t_raw[reg] for m in b1_methods) for reg in b1_regimes):
                print(f"  [Block1 {tkey}] [RESUME SKIP]", flush=True)
                continue
            env, task, _, _, spec, inits_use = load_task_env_and_inits(bd, pro_res, sname, tid, "position")
            max_s = R.SUITE_MAX_STEPS[sname]
            try:
                for reg in b1_regimes:
                    r_raw = t_raw.setdefault(reg, {})
                    for m in b1_methods:
                        if m in r_raw and len(r_raw[m]) >= 3:
                            continue
                        eps = []
                        for ei in range(3):
                            ep_seed = args.seed_base + 10000 * s_idx + 100 * tid + ei
                            ep = R.evaluate_episode(
                                env=env,
                                init_state=inits_use[ei % len(inits_use)],
                                task_language=spec["language"],
                                client=client,
                                method=m,
                                gate_mode="auto",
                                regime=reg,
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
                            eps.append(ep)
                        r_raw[m] = eps
                        s = R.summarize_episodes(eps)
                        print(
                            f"  [Block1 {tkey:18s} {reg:15s}] {m:20s}: SR={s['success_rate_pct']:5.1f}% ({s['wins']}/3) | "
                            f"sub(app/tr)={s['mean_approach_substitutions']:.1f}/{s['mean_transport_substitutions']:.1f} | "
                            f"abs(cnt/ph)={s['mean_contact_abstentions']:.1f}/{s['mean_phase_mismatch_abstentions']:.1f}",
                            flush=True,
                        )
            finally:
                env.close()
            R.atomic_write_json(out_path, res)

        # Compute Block 1 aggregates
        b1_sum: Dict[str, Any] = {}
        b1_combined: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {m: [] for m in b1_methods}
        for reg in b1_regimes:
            cell_map: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {m: [] for m in b1_methods}
            for tkey, tr in res["block1_factorized_ablation"]["raw"].items():
                for m in b1_methods:
                    for e in tr.get(reg, {}).get(m, []):
                        cell_map[m].append((f"{tkey}:{reg}", int(e["ep_seed"]), e))
                        b1_combined[m].append((f"{tkey}:{reg}", int(e["ep_seed"]), e))
            b1_sum[reg] = summarize_paired_block(cell_map)
        b1_sum["combined_stress_24ep"] = summarize_paired_block(b1_combined)
        res["block1_factorized_ablation"]["summary"] = b1_sum
        R.atomic_write_json(out_path, res)

        # ------------------------------------------------------------------
        # Block 2: Partial (59.4%) & Textured (75%) Occluders + Auto vs Oracle Gate
        # ------------------------------------------------------------------
        b2_specs = {
            "partial": [("no_mem", "auto"), ("worldmem_kin", "auto"), ("spnw_v48_kin", "auto"), ("spnw_v48_kin", "oracle")],
            "textured": [("no_mem", "auto"), ("spnw_v48_kin", "auto"), ("spnw_v48_kin", "oracle")],
        }
        print("\n=== [Block 2] Partial & Textured Occluders + Auto vs Oracle Gate (4 Suites x 2 Eps) ===", flush=True)
        for occ_t, mlist in b2_specs.items():
            o_raw = res["block2_occ_modalities_and_oracle_gate"]["raw"].setdefault(occ_t, {})
            for sname, tid, s_idx in CANONICAL_TASKS:
                tkey = f"{sname}__t{tid}"
                t_raw = o_raw.setdefault(tkey, {})
                if all(f"{m}@{g}" in t_raw and len(t_raw[f"{m}@{g}"]) >= 2 for m, g in mlist):
                    print(f"  [Block2 {occ_t:8s} {tkey}] [RESUME SKIP]", flush=True)
                    continue
                env, _, _, _, spec, inits_use = load_task_env_and_inits(bd, pro_res, sname, tid, "position")
                max_s = R.SUITE_MAX_STEPS[sname]
                try:
                    for m, gmode in mlist:
                        mkey = f"{m}@{gmode}"
                        if mkey in t_raw and len(t_raw[mkey]) >= 2:
                            continue
                        eps = []
                        for ei in range(2):
                            ep_seed = args.seed_base + 500 + 10000 * s_idx + 100 * tid + ei
                            ep = R.evaluate_episode(
                                env=env,
                                init_state=inits_use[ei % len(inits_use)],
                                task_language=spec["language"],
                                client=client,
                                method=m,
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
                            eps.append(ep)
                        t_raw[mkey] = eps
                        s = R.summarize_episodes(eps)
                        print(
                            f"  [Block2 {occ_t:8s} {tkey:18s}] {mkey:20s}: SR={s['success_rate_pct']:5.1f}% ({s['wins']}/2) | F1={s['autogate_f1']}",
                            flush=True,
                        )
                finally:
                    env.close()
                R.atomic_write_json(out_path, res)

        b2_sum: Dict[str, Any] = {}
        for occ_t, mlist in b2_specs.items():
            cmap: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {f"{m}@{g}": [] for m, g in mlist}
            for tkey, tr in res["block2_occ_modalities_and_oracle_gate"]["raw"].get(occ_t, {}).items():
                for m, g in mlist:
                    mk = f"{m}@{g}"
                    for e in tr.get(mk, []):
                        cmap[mk].append((tkey, int(e["ep_seed"]), e))
            b2_sum[occ_t] = summarize_paired_block(cmap, ref_keys=("spnw_v48_kin@auto", "spnw_v48_kin@oracle"))
        res["block2_occ_modalities_and_oracle_gate"]["summary"] = b2_sum
        R.atomic_write_json(out_path, res)

        # ------------------------------------------------------------------
        # Block 3: All 4 LIBERO-PRO Axes (`lan`, `object`, `environment` + Block 1 `position`)
        # ------------------------------------------------------------------
        b3_axes = ("lan", "object", "environment")
        b3_methods = ("no_mem", "worldmem_kin", "spnw_v48_kin")
        print("\n=== [Block 3] Multi-Axis LIBERO-PRO Generalization & OOD Rollout Yield ===", flush=True)
        for ax in b3_axes:
            ax_raw = res["block3_multiaxis_libero_pro_yield"]["raw"].setdefault(ax, {})
            for sname, tid, s_idx in CANONICAL_TASKS:
                tkey = f"{sname}__t{tid}"
                t_raw = ax_raw.setdefault(tkey, {})
                if all(m in t_raw and len(t_raw[m]) >= 3 for m in b3_methods):
                    print(f"  [Block3 {ax:11s} {tkey}] [RESUME SKIP]", flush=True)
                    continue
                env, _, _, _, spec, inits_use = load_task_env_and_inits(bd, pro_res, sname, tid, ax)
                max_s = R.SUITE_MAX_STEPS[sname]
                try:
                    for m in b3_methods:
                        if m in t_raw and len(t_raw[m]) >= 3:
                            continue
                        eps = []
                        for ei in range(3):
                            ep_seed = args.seed_base + 1000 + 10000 * s_idx + 100 * tid + ei
                            ep = R.evaluate_episode(
                                env=env,
                                init_state=inits_use[ei % len(inits_use)],
                                task_language=spec["language"],
                                client=client,
                                method=m,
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
                            eps.append(ep)
                        t_raw[m] = eps
                        s = R.summarize_episodes(eps)
                        print(f"  [Block3 {ax:11s} {tkey:18s}] {m:16s}: SR={s['success_rate_pct']:5.1f}% ({s['wins']}/3) | src={spec['pro_source']}", flush=True)
                finally:
                    env.close()
                R.atomic_write_json(out_path, res)

        # Combine Block 1 (`position`) + Block 3 (`lan`, `object`, `environment`) => All 4 Axes (`N=48`/method!)
        b3_sum: Dict[str, Any] = {}
        all4_combined: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {m: [] for m in b3_methods}
        # First add `position` from Block 1 `pro_dyn_revisit`
        pos_map: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {m: [] for m in b3_methods}
        for tkey, tr in res["block1_factorized_ablation"]["raw"].items():
            for m in b3_methods:
                for e in tr.get("pro_dyn_revisit", {}).get(m, []):
                    pos_map[m].append((f"position:{tkey}", int(e["ep_seed"]), e))
                    all4_combined[m].append((f"position:{tkey}", int(e["ep_seed"]), e))
        b3_sum["position"] = summarize_paired_block(pos_map)

        for ax in b3_axes:
            cmap: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {m: [] for m in b3_methods}
            for tkey, tr in res["block3_multiaxis_libero_pro_yield"]["raw"].get(ax, {}).items():
                for m in b3_methods:
                    for e in tr.get(m, []):
                        cmap[m].append((f"{ax}:{tkey}", int(e["ep_seed"]), e))
                        all4_combined[m].append((f"{ax}:{tkey}", int(e["ep_seed"]), e))
            b3_sum[ax] = summarize_paired_block(cmap)

        b3_sum["all_4_axes_48ep"] = summarize_paired_block(all4_combined)
        res["block3_multiaxis_libero_pro_yield"]["summary"] = b3_sum
        res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        R.atomic_write_json(out_path, res)

        print(f"\n[DONE] ICML 2027 v4.8 Closure Suite completed in {res['elapsed_sec']}s -> {out_path}", flush=True)
        print("=== Block 1 Combined (24 paired eps/method) ===")
        print(json.dumps(res["block1_factorized_ablation"]["summary"]["combined_stress_24ep"], indent=2), flush=True)
        print("=== Block 3 All-4-Axes Yield (48 paired eps/method) ===")
        print(json.dumps(res["block3_multiaxis_libero_pro_yield"]["summary"]["all_4_axes_48ep"], indent=2), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
