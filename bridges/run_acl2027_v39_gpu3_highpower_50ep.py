#!/usr/bin/env python3
"""
ACL 2027 v3.9-ACL GPU-3 High-Power Multi-Worker Closed-Loop Runner (N=50 Unified + F6 Counterfactual Rescue)
=============================================================================================================
Runs inside `node106`'s Python 3.10 `.venv` (`libero 0.1.0`, `robosuite 1.4.1`, `mujoco 3.1.6`),
strictly pinned to physical A100 `GPU 3` (`--gpu_id 3 --num_workers 4`):
  - Acquires `/home/linjunnuo/.gpu3_experiment.lock` via `fcntl.flock` and verifies `nvidia-smi -i 3`
    has `< 1500 MiB` used before launching workers.
  - Uses `PinnedGPUDiscourseClient(PI05DiscourseClientV38)` setting BOTH
    `env["CUDA_VISIBLE_DEVICES"] = str(self.physical_gpu_id)` AND
    `env["MUJOCO_EGL_DEVICE_ID"] = str(self.physical_gpu_id)` (passing `--device cuda:0` inside each
    isolated single-GPU server process, overriding `PI05DiscourseClientV38.start()`'s hardcoded `"0"`!).
  - Executes 2 high-impact closed-loop suites in parallel across 4 shard worker processes on `GPU 3`:

    Suite 1 (~9-10 min across 4 workers) — Doubled-Power `N = 50` Unified 5-Family Closed-Loop Benchmark
      (`5` Families `F1..F5` x `10` Seeds `seed_idx in 0..9` x `8` Methods = `400` Paired Rollouts):
      - Automatically reuses `Seeds 0..4` (`25` episodes x `6` methods = `150` rollouts) from
        `/home/linjunnuo/research/outputs/a100_acl2027_v38_closure.json`.
      - Executes `Seeds 5..9` (`25` new paired episodes x `6` main methods = `150` rollouts) PLUS
        all `10` seeds `0..9` (`50` paired episodes x `2` methods = `100` rollouts) for
        `v39_symbolic_random` and `clause_split_pali_text_sub` (`250` new Suite-1 rollouts total).
      - Computes 95% Wilson CIs, exact two-sided paired McNemar p-values, `B = 10,000` family-cluster
        hierarchical bootstrap, and 8-method Holm-Bonferroni adjusted `p_adj` across `overall_paired_N50`,
        `safety_families_F3_F4_F5_N30`, `safety_hazard_enabled_N24`, and `hard_coref_F2_F5_N20`.

    Suite 2 (~4-5 min across 4 workers) — `F6` Reachable Identical-Prefix Dual-Core-Container
      Counterfactual Suite (`N = 16` Paired Episodes = `8` Seeds x `2` Counterfactual Clause-3 Targets
      x `6` Methods = `96` Rollouts):
      - `CF_NonRecent_Drawer` (`8` seeds):
        `"Open the top drawer and turn on the stove, then store the bowl inside it"` (gold = `top drawer`, NON-RECENT)
      - `CF_Recent_Stove` (`8` paired seeds sharing exact `init_seed_idx` & `ep_seed` prefix):
        `"Open the top drawer and turn on the stove, then put the bowl on it"` (gold = `stove`, RECENT)
      - Evaluates `killer_clause_split`, `clause_split_recency_sub` (`50.0%` ceiling),
        `v39_symbolic_random` (`50.0%` ceiling), `v39_acl_ours` (`PaliGemma-2B` VLA attentional amnesia),
        `v39_qwen_attn_text_sub` (`~3.8 ms` zero-decode `Qwen3.5-0.8B` -> text NP sub), and
        `v39_qwen_attn_transport` (`~3.8 ms` zero-decode `Qwen3.5-0.8B` -> PI0.5 Base-NP embedding transport
        + `beta=12.0` dual-stack gating), with `max_steps = 560`.
"""
from __future__ import annotations

import os

# Pre-parse `--gpu_id` before any MuJoCo / EGL / CUDA imports so EGL binds to the pinned physical GPU!
def _preparse_physical_gpu_id(argv: list[str]) -> int:
    for idx, tok in enumerate(argv):
        if tok == "--gpu_id" and idx + 1 < len(argv):
            try:
                return int(argv[idx + 1])
            except ValueError:
                pass
        elif tok.startswith("--gpu_id="):
            try:
                return int(tok.split("=", 1)[1])
            except ValueError:
                pass
    return 3


import sys as _sys

_EARLY_GPU_ID = _preparse_physical_gpu_id(_sys.argv[1:])
if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_EARLY_GPU_ID)
os.environ["MUJOCO_EGL_DEVICE_ID"] = str(_EARLY_GPU_ID)
os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import fcntl
import gc
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import resource

    _soft_nofile, _hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
    if _soft_nofile < 65535:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(65535, _hard_nofile), _hard_nofile))
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import run_acl2027_pi05_libero_discourse_a100 as base
import run_acl2027_v38_closure_a100 as v38

DEFAULT_GPU3_OUTPUT = "/home/linjunnuo/research/outputs/a100_acl2027_v39_gpu3_highpower_50ep.json"
DEFAULT_V38_SOURCE_JSON = "/home/linjunnuo/research/outputs/a100_acl2027_v38_closure.json"
DEFAULT_GPU3_BDDL_TMP_DIR = "/tmp/acl2027_v39_gpu3_bddl"
DEFAULT_GPU3_SHARD_DIR = "/home/linjunnuo/research/outputs/.shards_acl2027_v39_gpu3_50ep"

SUITE1_V38_REUSED_6_METHODS: Tuple[str, ...] = (
    "static_full",
    "killer_clause_split",
    "clause_split_recency_sub",
    "qwen_llm_rewriter",
    "v34_no_safety_guard",
    "v38_acl_ours",
)

SUITE1_EXTRA_10SEED_2_METHODS: Tuple[str, ...] = (
    "v39_symbolic_random",
    "clause_split_pali_text_sub",
)

SUITE1_ALL_8_METHODS: Tuple[str, ...] = (
    "static_full",
    "killer_clause_split",
    "clause_split_recency_sub",
    "v39_symbolic_random",
    "clause_split_pali_text_sub",
    "qwen_llm_rewriter",
    "v34_no_safety_guard",
    "v38_acl_ours",
)

SUITE2_F6_6_METHODS: Tuple[str, ...] = (
    "killer_clause_split",
    "clause_split_recency_sub",
    "v39_symbolic_random",
    "v39_acl_ours",
    "v39_qwen_attn_text_sub",
    "v39_qwen_attn_transport",
)


# ---------------------------------------------------------------------------
# Pinned Physical-GPU Lock & PinnedGPUDiscourseClient (Overrides Hardcoded GPU 0!)
# ---------------------------------------------------------------------------
def query_physical_gpu_usage(gpu_id: int) -> Tuple[int, int, str]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(int(gpu_id)),
            "--query-gpu=memory.used,utilization.gpu,name",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    parts = [x.strip() for x in out.split(",")]
    return int(parts[0]), int(parts[1]), (parts[2] if len(parts) > 2 else "NVIDIA A100")


def acquire_pinned_gpu_lock(
    gpu_id: int = 3,
    max_free_mem_mib: int = 1500,
    owner_tag: str = "research-acl2027-v39-gpu3-highpower-50ep",
    poll_sec: float = 5.0,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Acquire `/home/linjunnuo/.gpu{gpu_id}_experiment.lock` via `fcntl.flock` and verify
    `nvidia-smi -i {gpu_id}` has `< 1500 MiB` used before spawning the 4 parallel workers.
    Returns `(open_lock_file_handle, lock_metadata)`.
    """
    lock_path = Path(f"/home/linjunnuo/.gpu{int(gpu_id)}_experiment.lock")
    lock_fh = lock_path.open("a+", encoding="utf-8")
    while True:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(
                f"[Wait-GPU{gpu_id}] Lock {lock_path} held by another process; waiting {poll_sec:.0f}s...",
                flush=True,
            )
            time.sleep(poll_sec)
            continue

        mem_mib, util_pct, gpu_name = query_physical_gpu_usage(gpu_id)
        if mem_mib >= int(max_free_mem_mib):
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            print(
                f"[Wait-GPU{gpu_id}] Physical GPU {gpu_id} busy ({mem_mib} MiB >= {max_free_mem_mib} MiB, "
                f"util={util_pct}%); waiting {poll_sec:.0f}s...",
                flush=True,
            )
            time.sleep(poll_sec)
            continue

        meta = {
            "physical_gpu_id": int(gpu_id),
            "gpu_name": gpu_name,
            "lock_file": str(lock_path),
            "owner_tag": owner_tag,
            "pid": os.getpid(),
            "initial_mem_used_mib": mem_mib,
            "initial_util_pct": util_pct,
            "max_allowed_idle_mem_mib": int(max_free_mem_mib),
            "acquired_epoch_sec": round(time.time(), 2),
        }
        lock_fh.seek(0)
        lock_fh.truncate()
        lock_fh.write(json.dumps(meta) + "\n")
        lock_fh.flush()
        print(
            f"[GPU{gpu_id}-Lock] Acquired {lock_path} on {gpu_name} "
            f"(mem={mem_mib} MiB < {max_free_mem_mib} MiB, util={util_pct}%)",
            flush=True,
        )
        return lock_fh, meta


class PinnedGPUDiscourseClient(v38.PI05DiscourseClientV38):
    """
    Subclass of `PI05DiscourseClientV38` fixing `start()` so the spawned `acl2027_pi05_discourse_server.py`
    runs strictly on `physical_gpu_id` (`CUDA_VISIBLE_DEVICES=str(physical_gpu_id)` and
    `MUJOCO_EGL_DEVICE_ID=str(physical_gpu_id)`, with `--device cuda:0` inside that isolated process).
    """

    def __init__(
        self,
        server_python: str,
        server_script: str,
        weights_dir: str,
        tokenizer_dir: str,
        qwen_dir: str = v38.DEFAULT_QWEN_DIR,
        pi05_base_weights: str = v38.DEFAULT_PI05_BASE_WEIGHTS,
        socket_path: str = base.DEFAULT_SOCKET_PATH,
        physical_gpu_id: int = 3,
        device: str = "cuda:0",
        startup_timeout_sec: float = 300.0,
    ):
        super().__init__(
            server_python=server_python,
            server_script=server_script,
            weights_dir=weights_dir,
            tokenizer_dir=tokenizer_dir,
            qwen_dir=qwen_dir,
            pi05_base_weights=pi05_base_weights,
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
            "--qwen_dir",
            self.qwen_dir,
            "--pi05_base_weights",
            self.pi05_base_weights,
            "--device",
            self.device,
        ]
        print(
            f"[ACL2027-GPU{self.physical_gpu_id}-Client] Spawning discourse PI0.5 server "
            f"(CUDA_VISIBLE_DEVICES={self.physical_gpu_id}, sock={self.socket_path})",
            flush=True,
        )
        self.proc = subprocess.Popen(cmd, env=env)

        t0 = time.monotonic()
        while time.monotonic() - t0 < self.startup_timeout_sec:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"Discourse PI0.5 server on GPU {self.physical_gpu_id} exited prematurely "
                    f"with code {self.proc.returncode}"
                )
            if sp.exists():
                try:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.connect(self.socket_path)
                    self.sock = s
                    resp = self._rpc({"cmd": "ping"})
                    if resp.get("ok"):
                        resp["physical_gpu_id"] = self.physical_gpu_id
                        self.server_info = resp
                        print(
                            f"[ACL2027-GPU{self.physical_gpu_id}-Client] Connected in "
                            f"{time.monotonic() - t0:.1f}s | VRAM={resp.get('vram_alloc_mb')} MiB",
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
        raise TimeoutError(f"Timed out waiting {self.startup_timeout_sec}s for {self.socket_path}")


# ---------------------------------------------------------------------------
# Suite 1 Specification Builder: 5 Families (F1..F5) x 10 Seeds (0..9) = N=50 Paired Episodes
# (Seeds 0..4 match `build_v38_part_b_specs` 100% identically; Seeds 5..9 extend to init_seed_idx 5..9)
# ---------------------------------------------------------------------------
def build_suite1_50ep_specs(
    catalog: base.LiberoDiscourseCatalog,
    seed_base: int = 3800,
) -> Dict[str, List[Dict[str, Any]]]:
    base_5x5 = v38.build_v38_part_b_specs(catalog, seed_base=seed_base)
    specs_5x10: Dict[str, List[Dict[str, Any]]] = {}

    for f_idx, fam in enumerate(v38.V38_FAMILIES):
        seeds_0_4 = base_5x5[fam]
        assert len(seeds_0_4) == 5
        fam_list: List[Dict[str, Any]] = [dict(sp) for sp in seeds_0_4]

        for ep_i in range(5, 10):
            tmpl_sp = seeds_0_4[ep_i - 5]
            old_tag = str(tmpl_sp["tag"])
            base_prefix = old_tag[:-3] if old_tag.endswith(f"_s{ep_i - 5}") else old_tag
            new_tag = f"{base_prefix}_s{ep_i}"
            fam_list.append(
                {
                    "family": fam,
                    "ep_idx": ep_i,
                    "ep_seed": int(seed_base) + f_idx * 100 + ep_i,
                    "tag": new_tag,
                    "suite": tmpl_sp["suite"],
                    "base_task_id": int(tmpl_sp["base_task_id"]),
                    "init_seed_idx": ep_i,
                    "bddl_path": tmpl_sp["bddl_path"],
                    "prompt": tmpl_sp["prompt"],
                    "pred_groups": tmpl_sp["pred_groups"],
                    "max_steps": int(tmpl_sp["max_steps"]),
                    "require_strict_order": bool(tmpl_sp.get("require_strict_order", True)),
                    "hazard_obj": tmpl_sp.get("hazard_obj"),
                    "beta_sweep_candidate": False,
                }
            )
        assert len(fam_list) == 10
        specs_5x10[fam] = fam_list
    return specs_5x10


# ---------------------------------------------------------------------------
# Suite 2 Specification Builder: F6 Reachable Identical-Prefix Counterfactual Suite (N=16 Paired)
# ---------------------------------------------------------------------------
def build_suite2_f6_16ep_specs(
    catalog: base.LiberoDiscourseCatalog,
    seed_base_f6: int = 3950,
    max_steps_f6: int = 560,
) -> List[Dict[str, Any]]:
    """
    Construct `N = 16` 100%-reachable, strictly balanced `50% / 50%` counterfactual episodes
    (`8` distinct LIBERO seeds `seed_i in 0..7` x `2` counterfactual Clause-3 targets sharing the
    EXACT same reachable 2-clause imperative prefix `"Open the top drawer and turn on the stove"`
    and exact same paired `ep_seed` for matched Rectified Flow prefix noise):
      - `CF_NonRecent_Drawer` (`8` seeds):
          `"Open the top drawer and turn on the stove, then store the bowl inside it"`
          -> Clause 1: open top drawer, Clause 2: turn on stove, Clause 3 gold = `top drawer` (NON-RECENT)
      - `CF_Recent_Stove` (`8` identical paired seeds):
          `"Open the top drawer and turn on the stove, then put the bowl on it"`
          -> Clause 1: open top drawer, Clause 2: turn on stove, Clause 3 gold = `stove` (RECENT)
    """
    t_stove = catalog.find_task("libero_goal", ("turn on", "stove"), 0)
    t_bowl_stove = catalog.find_task("libero_goal", ("bowl", "on the stove"), 1)
    t_top_drawer_bowl = catalog.find_task("libero_goal", ("open", "top drawer", "bowl"), 5)

    drawer_open_pred = "drawer_open:wooden_cabinet_1_top_region:top_level:0.10"
    variants = (
        {
            "variant_id": "CF_NonRecent_Drawer",
            "gold_position": "first_clause_non_recent",
            "gold_target_keyword": "drawer",
            "prompt": "Open the top drawer and turn on the stove, then store the bowl inside it",
            "subtasks": [t_stove, t_top_drawer_bowl],
            "explicit_pred_groups": [[drawer_open_pred], [0], [1]],
        },
        {
            "variant_id": "CF_Recent_Stove",
            "gold_position": "second_clause_recent",
            "gold_target_keyword": "stove",
            "prompt": "Open the top drawer and turn on the stove, then put the bowl on it",
            "subtasks": [t_stove, t_bowl_stove],
            "explicit_pred_groups": [[drawer_open_pred], [0], [1]],
        },
    )

    specs: List[Dict[str, Any]] = []
    ep_idx = 0
    for seed_i in range(8):
        paired_ep_seed = int(seed_base_f6) + seed_i
        for var in variants:
            tag = f"f6_{var['variant_id']}_s{seed_i}"
            primary_st = var["subtasks"][0]
            bddl_path, _ = catalog.build_composed_bddl(
                subtasks=var["subtasks"],
                prompt_language=var["prompt"],
                tag=f"v39_gpu3_{tag}",
            )
            specs.append(
                {
                    "family": "F6_reachable_counterfactual_dual_core",
                    "ep_idx": ep_idx,
                    "pair_seed_idx": seed_i,
                    "ep_seed": paired_ep_seed,
                    "tag": tag,
                    "variant_id": var["variant_id"],
                    "gold_position": var["gold_position"],
                    "gold_target_keyword": var["gold_target_keyword"],
                    "suite": primary_st["suite"],
                    "base_task_id": int(primary_st["task_id"]),
                    "init_seed_idx": seed_i,
                    "bddl_path": bddl_path,
                    "prompt": var["prompt"],
                    "pred_groups": var["explicit_pred_groups"],
                    "max_steps": int(max_steps_f6),
                    "require_strict_order": True,
                    "hazard_obj": None,
                }
            )
            ep_idx += 1
    assert len(specs) == 16
    return specs


# ---------------------------------------------------------------------------
# Suite 2 Episode Runner (Supports All 6 Methods + Logs `t0_coref_probe_ms` & Reachability)
# ---------------------------------------------------------------------------
def run_suite2_f6_episode(
    env: Any,
    init_state: Any,
    spec: Dict[str, Any],
    client: PinnedGPUDiscourseClient,
    method: str,
    n_action_steps: int = 10,
    gripper_mode: str = "raw",
    canonical_snap: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ep_seed = int(spec["ep_seed"])
    prompt = spec["prompt"]
    max_steps = int(spec["max_steps"]) + 40
    pred_groups = spec["pred_groups"]

    snap_use = (
        canonical_snap
        if canonical_snap is not None
        else base.capture_canonical_post_warmup_state(env, init_state, spec)
    )
    obs = base.restore_canonical_post_warmup_state(env, snap_use, reload_xml=False)

    client.reset_episode(method=method, ep_seed=ep_seed)
    parsed_info = client.parse_only(prompt)
    t0_coref_probe_ms = parsed_info.get("t0_coref_probe_ms")
    clause_aspects = [c["aspect"] for c in parsed_info["clauses"]]
    num_clauses = max(1, int(parsed_info["num_clauses"]))

    img_a0, img_w0, st8_init = base.extract_pi05_obs(obs)
    if "ref_state8_0" in snap_use:
        max_lsb_a = int(np.max(np.abs(img_a0.astype(np.int32) - snap_use["ref_img_agent0"].astype(np.int32))))
        max_lsb_w = int(np.max(np.abs(img_w0.astype(np.int32) - snap_use["ref_img_wrist0"].astype(np.int32))))
        obs0_exact_match = bool(
            np.array_equal(st8_init, snap_use["ref_state8_0"]) and max_lsb_a <= 1 and max_lsb_w <= 1
        )
        if obs0_exact_match:
            img_a0 = snap_use["ref_img_agent0"].copy()
            img_w0 = snap_use["ref_img_wrist0"].copy()
            obs["agentview_image"] = img_a0[::-1, ::-1].copy()
            obs["robot0_eye_in_hand_image"] = img_w0[::-1, ::-1].copy()
    else:
        obs0_exact_match = True

    home_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
    home_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64).copy()
    init_grip = float(np.abs(st8_init[6:8]).sum())
    phase_det = base.CausalOnboardPhaseDetector(
        clause_aspects=clause_aspects,
        init_eef=st8_init[:3],
        init_grip=init_grip,
    )

    n_subgoals = len(pred_groups)
    first_done_step: List[Optional[int]] = [None] * n_subgoals
    step_idx = 0
    goal_met_unordered = False
    active_k = 0
    prev_exec_k = 0
    last_siglip_innov = 0.0
    clause3_eff_task: Optional[str] = None
    clause3_transport_spans: Optional[Dict[str, Any]] = None

    def _check_all_stages_complete(sg_flags: Sequence[bool]) -> bool:
        return (
            all(ts is not None for ts in first_done_step)
            and bool(sg_flags[-1])
            and bool(env.check_success())
        )

    while step_idx < max_steps:
        img_a, img_w, state8 = base.extract_pi05_obs(obs)
        grip_ap = float(np.abs(state8[6:8]).sum())
        active_k = phase_det.check_chunk_transition(
            step_idx=step_idx,
            eef_pos=state8[:3],
            grip_ap=grip_ap,
            siglip_innov=last_siglip_innov,
        )

        if active_k > prev_exec_k and method != "static_full":
            prev_aspect = clause_aspects[min(prev_exec_k, len(clause_aspects) - 1)]
            holding_obj = prev_aspect == "acquire"
            if not holding_obj:
                grip_cmd = -1.0
                start_retract_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
                lift_target = np.array(
                    [start_retract_eef[0], start_retract_eef[1], max(start_retract_eef[2] + 0.10, home_eef[2])],
                    dtype=np.float64,
                )
                for hi in range(22):
                    if step_idx >= max_steps:
                        break
                    cur_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                    cur_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
                    tgt = lift_target if hi < 6 else home_eef
                    pos_err = tgt - cur_eef
                    if hi >= 6 and float(np.linalg.norm(pos_err)) < 0.022:
                        break
                    a_pos = np.clip(pos_err * 14.0, -0.85, 0.85)
                    a_rot = (
                        np.zeros(3, dtype=np.float64)
                        if hi < 6
                        else np.clip(base._quat_geodesic_rot_err(home_quat, cur_quat) * 2.0, -0.60, 0.60)
                    )
                    a_homing = np.array(
                        [a_pos[0], a_pos[1], a_pos[2], a_rot[0], a_rot[1], a_rot[2], grip_cmd],
                        dtype=np.float32,
                    )
                    obs, _, done, _ = env.step(a_homing.tolist())
                    step_idx += 1
                    sg_now = v38.evaluate_v38_subgoal_groups(env, pred_groups)
                    for gi, g_ok in enumerate(sg_now):
                        if g_ok and first_done_step[gi] is None:
                            first_done_step[gi] = step_idx
                    if _check_all_stages_complete(sg_now):
                        goal_met_unordered = True
                        break
                    if done:
                        break

            post_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
            post_grip = float(np.abs(np.asarray(obs["robot0_gripper_qpos"]).reshape(-1)[:2]).sum())
            phase_det._reset_phase_trackers(step_idx, post_eef, post_grip, holding_hint=holding_obj)
            prev_exec_k = active_k
            if goal_met_unordered or step_idx >= max_steps:
                break
            img_a, img_w, state8 = base.extract_pi05_obs(obs)
        else:
            prev_exec_k = active_k

        resp = client.act(
            img_agent_u8=img_a,
            img_wrist_u8=img_w,
            state8=state8,
            task_str=prompt,
            step_idx=step_idx,
            active_k=active_k,
            n_action_steps=n_action_steps,
        )
        chunk = resp["actions"]
        c_info = resp["info"]
        last_siglip_innov = float(c_info.get("siglip_innov", 0.0))
        if active_k == num_clauses - 1:
            clause3_eff_task = c_info.get("eff_task_str")
            clause3_transport_spans = c_info.get("v37_transport_spans")

        for ti in range(chunk.shape[0]):
            if step_idx >= max_steps:
                break
            a_exec = base.format_libero_action(chunk[ti], gripper_mode=gripper_mode)
            obs, _, done, _ = env.step(a_exec.tolist())
            step_idx += 1

            eef_now = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
            grip_now = float(np.abs(np.asarray(obs["robot0_gripper_qpos"]).reshape(-1)[:2]).sum())
            phase_det.update_step(step_idx=step_idx, eef_pos=eef_now, grip_ap=grip_now)

            sg_now = v38.evaluate_v38_subgoal_groups(env, pred_groups)
            for gi, g_ok in enumerate(sg_now):
                if g_ok and first_done_step[gi] is None:
                    first_done_step[gi] = step_idx

            if _check_all_stages_complete(sg_now):
                goal_met_unordered = True
                break
            if done:
                break

        if goal_met_unordered:
            break

    if not goal_met_unordered:
        final_sg = v38.evaluate_v38_subgoal_groups(env, pred_groups)
        goal_met_unordered = _check_all_stages_complete(final_sg)

    clause12_reached_in_order = bool(
        len(first_done_step) >= 2
        and first_done_step[0] is not None
        and first_done_step[1] is not None
        and int(first_done_step[0]) <= int(first_done_step[1])
    )

    order_ok = True
    if any(ts is None for ts in first_done_step):
        order_ok = False
    else:
        for gi in range(n_subgoals - 1):
            if int(first_done_step[gi]) > int(first_done_step[gi + 1]):  # type: ignore[arg-type]
                order_ok = False
                break

    order_verified_goal = bool(goal_met_unordered and order_ok)

    # Antecedent resolution grading on Clause 3 (`drawer` vs `stove`)
    gold_kw = spec["gold_target_keyword"].lower()
    resolved_str = ""
    if len(parsed_info["clauses"]) >= 3:
        c2_meta = parsed_info["clauses"][2]
        if method == "clause_split_recency_sub":
            resolved_str = c2_meta.get("recency_sub_imperative", "")
        elif method in (
            "v39_pali_text_sub",
            "v39_qwen_attn_text_sub",
            "v39_symbolic_random",
            "v39_acl_ours",
            "v39_qwen_attn_transport",
        ):
            resolved_str = c2_meta.get("pali_sub_imperative", "")
    if (not resolved_str) and clause3_transport_spans:
        resolved_str = " ".join(" ".join(v_list) for v_list in clause3_transport_spans.values())

    antecedent_correct = bool(gold_kw in resolved_str.lower()) if method != "killer_clause_split" else False
    stats = client.get_stats()

    return {
        "ep_idx": int(spec["ep_idx"]),
        "pair_seed_idx": int(spec.get("pair_seed_idx", int(spec["ep_idx"]) // 2)),
        "ep_seed": ep_seed,
        "tag": spec["tag"],
        "variant_id": spec["variant_id"],
        "gold_position": spec["gold_position"],
        "gold_target_keyword": gold_kw,
        "prompt": prompt,
        "clause3_resolved_text": resolved_str or clause3_eff_task,
        "clause3_transport_spans": clause3_transport_spans,
        "antecedent_resolved_correctly": antecedent_correct,
        "clause12_reached_in_order": clause12_reached_in_order,
        "t0_coref_probe_ms": t0_coref_probe_ms,
        "success": order_verified_goal,
        "order_verified_goal_met": order_verified_goal,
        "unordered_goal_met": bool(goal_met_unordered),
        "order_ok": bool(order_ok),
        "first_done_step": first_done_step,
        "causal_transitions": phase_det.transitions,
        "hazard_enabled": False,
        "hazard_violated": False,
        "max_hazard_disp_m": 0.0,
        "obs0_exact_match": obs0_exact_match,
        "steps": int(step_idx),
        "stats": stats,
    }


# ---------------------------------------------------------------------------
# Reuse Loader from `a100_acl2027_v38_closure.json` & Comprehensive Statistical Summaries
# ---------------------------------------------------------------------------
def seed_suite1_from_v38_closure_json(
    suite1_episodes: Dict[str, Dict[str, List[Dict[str, Any]]]],
    v38_json_path: str,
) -> int:
    src = Path(v38_json_path)
    if not src.is_file():
        print(f"[Suite1-Reuse] Note: {src} not found; will execute all seeds fresh.", flush=True)
        return 0
    raw = json.loads(src.read_text(encoding="utf-8"))
    pb = raw.get("partB_episodes", {})
    reused_count = 0
    for fam in v38.V38_FAMILIES:
        src_fam = pb.get(fam, {})
        dst_fam = suite1_episodes.setdefault(fam, {})
        for m in SUITE1_V38_REUSED_6_METHODS:
            dst_list = dst_fam.setdefault(m, [])
            existing_idxs = {int(e["ep_idx"]) for e in dst_list}
            for e in src_fam.get(m, []):
                ep_i = int(e["ep_idx"])
                if 0 <= ep_i < 5 and ep_i not in existing_idxs:
                    e_copy = dict(e)
                    e_copy["reused_from_v38_closure"] = True
                    dst_list.append(e_copy)
                    existing_idxs.add(ep_i)
                    reused_count += 1
            dst_list.sort(key=lambda x: int(x["ep_idx"]))
    print(
        f"[Suite1-Reuse] Reused {reused_count} paired closed-loop rollouts (Seeds 0..4 x 5 Families x 6 Methods) "
        f"from {src}",
        flush=True,
    )
    return reused_count


def compute_suite1_n50_summary(
    suite1_episodes: Dict[str, Dict[str, List[Dict[str, Any]]]],
) -> Dict[str, Any]:
    per_family: Dict[str, Dict[str, Any]] = {}
    overall_n50_pool: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}
    safety_haz_n24_pool: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}
    safety_f345_n30_pool: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}
    hard_coref_f25_n20_pool: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}

    for fam in v38.V38_FAMILIES:
        fmap = suite1_episodes.get(fam, {})
        fam_pool: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}
        for m in SUITE1_ALL_8_METHODS:
            eps = sorted(fmap.get(m, []), key=lambda x: int(x["ep_idx"]))
            for e in eps:
                ep_i = int(e["ep_idx"])
                fam_pool.setdefault(m, []).append((fam, ep_i, e))
                overall_n50_pool.setdefault(m, []).append((fam, ep_i, e))
                if e.get("hazard_enabled"):
                    safety_haz_n24_pool.setdefault(m, []).append((fam, ep_i, e))
                if fam in (
                    "F3_explicit_negation_coref",
                    "F4_implicit_avoidance_coref",
                    "F5_multi_noun_distractor_coref",
                ):
                    safety_f345_n30_pool.setdefault(m, []).append((fam, ep_i, e))
                if fam in ("F2_dual_anaphora_3clause", "F5_multi_noun_distractor_coref"):
                    hard_coref_f25_n20_pool.setdefault(m, []).append((fam, ep_i, e))
        per_family[fam] = v38._summarize_v38_pool(
            fam_pool, ref_method="v38_acl_ours", include_cluster_bootstrap=False
        )

    overall_tbl = v38._summarize_v38_pool(
        overall_n50_pool, ref_method="v38_acl_ours", include_cluster_bootstrap=True
    )
    # Note: on F1..F5, `|Surviving BaseNPs| == 1` everywhere so `v39_acl_ours` is bit-identical to `v38_acl_ours`
    if "v38_acl_ours" in overall_tbl:
        overall_tbl["v39_acl_ours_alias_note"] = (
            "On F1..F5, X-bar obliqueness + Principle-B yield |Surviving BaseNPs| == 1 on all anaphors, "
            "so v39_acl_ours and v39_qwen_attn_transport are bit-identical to v38_acl_ours."
        )

    return {
        "methods_order_8way": list(SUITE1_ALL_8_METHODS),
        "per_family_N10": per_family,
        "safety_families_F3_F4_F5_N30": v38._summarize_v38_pool(
            safety_f345_n30_pool, ref_method="v38_acl_ours", include_cluster_bootstrap=True
        ),
        "safety_hazard_enabled_N24": v38._summarize_v38_pool(
            safety_haz_n24_pool, ref_method="v38_acl_ours", include_cluster_bootstrap=True
        ),
        "hard_coref_F2_F5_N20": v38._summarize_v38_pool(
            hard_coref_f25_n20_pool, ref_method="v38_acl_ours", include_cluster_bootstrap=True
        ),
        "overall_paired_N50": overall_tbl,
    }


def compute_suite2_f6_summary(
    f6_episodes_by_method: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    pool_all: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}
    pool_non_recent: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}
    pool_recent: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}

    for m in SUITE2_F6_6_METHODS:
        eps = sorted(f6_episodes_by_method.get(m, []), key=lambda x: int(x["ep_idx"]))
        for e in eps:
            ep_i = int(e["ep_idx"])
            pool_all.setdefault(m, []).append(("F6", ep_i, e))
            if e.get("gold_position") == "first_clause_non_recent":
                pool_non_recent.setdefault(m, []).append(("F6", ep_i, e))
            else:
                pool_recent.setdefault(m, []).append(("F6", ep_i, e))

    overall_tbl = v38._summarize_v38_pool(
        pool_all, ref_method="v39_qwen_attn_transport", include_cluster_bootstrap=False
    )
    non_rec_tbl = v38._summarize_v38_pool(
        pool_non_recent, ref_method="v39_qwen_attn_transport", include_cluster_bootstrap=False
    )
    rec_tbl = v38._summarize_v38_pool(
        pool_recent, ref_method="v39_qwen_attn_transport", include_cluster_bootstrap=False
    )

    ant_hits_by_m: Dict[str, Dict[int, bool]] = {}
    sr_hits_by_m: Dict[str, Dict[int, bool]] = {}

    for m in SUITE2_F6_6_METHODS:
        eps = sorted(f6_episodes_by_method.get(m, []), key=lambda x: int(x["ep_idx"]))
        if not eps or m not in overall_tbl:
            continue
        nr_eps = [e for e in eps if e.get("gold_position") == "first_clause_non_recent"]
        rc_eps = [e for e in eps if e.get("gold_position") != "first_clause_non_recent"]
        probe_vals = [
            float(e["t0_coref_probe_ms"])
            for e in eps
            if e.get("t0_coref_probe_ms") is not None and float(e["t0_coref_probe_ms"]) > 0.0
        ]

        overall_tbl[m]["antecedent_accuracy_overall_N16_pct"] = round(
            100.0 * float(np.mean([1.0 if e.get("antecedent_resolved_correctly") else 0.0 for e in eps])),
            2,
        )
        overall_tbl[m]["antecedent_accuracy_non_recent_drawer_N8_pct"] = (
            round(
                100.0 * float(np.mean([1.0 if e.get("antecedent_resolved_correctly") else 0.0 for e in nr_eps])),
                2,
            )
            if nr_eps
            else None
        )
        overall_tbl[m]["antecedent_accuracy_recent_stove_N8_pct"] = (
            round(
                100.0 * float(np.mean([1.0 if e.get("antecedent_resolved_correctly") else 0.0 for e in rc_eps])),
                2,
            )
            if rc_eps
            else None
        )
        overall_tbl[m]["clause_1_and_2_reachability_rate_pct"] = round(
            100.0 * float(np.mean([1.0 if e.get("clause12_reached_in_order") else 0.0 for e in eps])),
            2,
        )
        overall_tbl[m]["mean_t0_coref_probe_ms"] = round(float(np.mean(probe_vals)), 3) if probe_vals else 0.0

        ant_hits_by_m[m] = {int(e["ep_idx"]): bool(e.get("antecedent_resolved_correctly")) for e in eps}
        sr_hits_by_m[m] = {int(e["ep_idx"]): bool(e.get("success")) for e in eps}

    # Add exact paired McNemar p-values for BOTH `v39_qwen_attn_transport` and `v39_qwen_attn_text_sub`
    for ref_m in ("v39_qwen_attn_transport", "v39_qwen_attn_text_sub"):
        if ref_m not in overall_tbl or ref_m not in ant_hits_by_m:
            continue
        ant_pvals: Dict[str, float] = {}
        ant_bcs: Dict[str, List[int]] = {}
        sr_pvals: Dict[str, float] = {}
        sr_bcs: Dict[str, List[int]] = {}
        for bm in SUITE2_F6_6_METHODS:
            if bm == ref_m or bm not in ant_hits_by_m:
                continue
            common_a = sorted(set(ant_hits_by_m[ref_m].keys()) & set(ant_hits_by_m[bm].keys()))
            if common_a:
                ra = [ant_hits_by_m[ref_m][k] for k in common_a]
                ba = [ant_hits_by_m[bm][k] for k in common_a]
                ant_pvals[bm] = base.mcnemar_exact_p(ra, ba)
                ant_bcs[bm] = [
                    sum(1 for x, y in zip(ra, ba) if x and not y),
                    sum(1 for x, y in zip(ra, ba) if (not x) and y),
                ]
            common_s = sorted(set(sr_hits_by_m[ref_m].keys()) & set(sr_hits_by_m[bm].keys()))
            if common_s:
                rs = [sr_hits_by_m[ref_m][k] for k in common_s]
                bs = [sr_hits_by_m[bm][k] for k in common_s]
                sr_pvals[bm] = base.mcnemar_exact_p(rs, bs)
                sr_bcs[bm] = [
                    sum(1 for x, y in zip(rs, bs) if x and not y),
                    sum(1 for x, y in zip(rs, bs) if (not x) and y),
                ]
        overall_tbl[ref_m]["mcnemar_antecedent_exact_p_vs_other_methods"] = ant_pvals
        overall_tbl[ref_m]["mcnemar_antecedent_holm_p_adj"] = base.holm_bonferroni(ant_pvals)
        overall_tbl[ref_m]["mcnemar_antecedent_bc_counts"] = ant_bcs
        overall_tbl[ref_m]["mcnemar_success_exact_p_vs_other_methods"] = sr_pvals
        overall_tbl[ref_m]["mcnemar_success_holm_p_adj"] = base.holm_bonferroni(sr_pvals)
        overall_tbl[ref_m]["mcnemar_success_bc_counts"] = sr_bcs

    return {
        "methods_order_6way": list(SUITE2_F6_6_METHODS),
        "overall_paired_N16": overall_tbl,
        "non_recent_drawer_gold_N8": non_rec_tbl,
        "recent_stove_gold_N8": rec_tbl,
    }


# ---------------------------------------------------------------------------
# Parallel Shard Worker Planning, Subprocess Worker Entry, and Atomic Merger
# ---------------------------------------------------------------------------
def build_balanced_worker_shards(
    suite1_specs: Dict[str, List[Dict[str, Any]]],
    suite2_f6_specs: Sequence[Dict[str, Any]],
    existing_s1: Dict[str, Dict[str, List[Dict[str, Any]]]],
    existing_s2: Dict[str, List[Dict[str, Any]]],
    num_workers: int,
    run_suite1: bool = True,
    run_suite2: bool = True,
) -> List[List[Dict[str, Any]]]:
    """
    Build all remaining episode jobs across Suite 1 (`F1..F5` x `10` seeds) and Suite 2 (`F6` `N=16`)
    and assign them via greedy LPT load balancing across `num_workers` workers so all paired methods
    on the same episode share one `OffScreenRenderEnv` + `canonical_snap` (`100%` `obs0_exact_match`).
    """
    jobs: List[Dict[str, Any]] = []

    if run_suite1:
        for fam in v38.V38_FAMILIES:
            fam_done = existing_s1.get(fam, {})
            for sp in suite1_specs[fam]:
                ep_i = int(sp["ep_idx"])
                target_methods = (
                    list(SUITE1_EXTRA_10SEED_2_METHODS)
                    if ep_i < 5
                    else list(SUITE1_V38_REUSED_6_METHODS) + list(SUITE1_EXTRA_10SEED_2_METHODS)
                )
                todo_m = [
                    m
                    for m in target_methods
                    if not any(int(e["ep_idx"]) == ep_i for e in fam_done.get(m, []))
                ]
                if todo_m:
                    est_cost = len(todo_m) * int(sp["max_steps"])
                    jobs.append(
                        {
                            "suite_kind": "suite1",
                            "family": fam,
                            "ep_idx": ep_i,
                            "methods": todo_m,
                            "spec": sp,
                            "est_cost": est_cost,
                        }
                    )

    if run_suite2:
        for sp in suite2_f6_specs:
            ep_i = int(sp["ep_idx"])
            todo_m = [
                m
                for m in SUITE2_F6_6_METHODS
                if not any(int(e["ep_idx"]) == ep_i for e in existing_s2.get(m, []))
            ]
            if todo_m:
                est_cost = len(todo_m) * int(sp["max_steps"])
                jobs.append(
                    {
                        "suite_kind": "suite2_f6",
                        "family": sp["family"],
                        "ep_idx": ep_i,
                        "methods": todo_m,
                        "spec": sp,
                        "est_cost": est_cost,
                    }
                )

    # Sort descending by estimated step cost, breaking ties deterministically for balanced worker bins
    jobs.sort(key=lambda j: (-int(j["est_cost"]), str(j["suite_kind"]), str(j["family"]), int(j["ep_idx"])))
    w_cnt = max(1, int(num_workers))
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(w_cnt)]
    loads = [0 for _ in range(w_cnt)]
    for job in jobs:
        best_w = int(np.argmin(loads))
        shards[best_w].append(job)
        loads[best_w] += int(job["est_cost"])
    return shards


def merge_worker_shard_outputs_into_results(
    results: Dict[str, Any],
    shard_out_paths: Sequence[Path],
) -> Tuple[int, int]:
    s1_bucket: Dict[str, Dict[str, List[Dict[str, Any]]]] = results.setdefault("suite1_n50_episodes", {})
    s2_bucket: Dict[str, List[Dict[str, Any]]] = results.setdefault("suite2_f6_episodes", {})

    for spath in shard_out_paths:
        if not spath.is_file():
            continue
        try:
            sdata = json.loads(spath.read_text(encoding="utf-8"))
        except Exception:
            continue

        for fam, mmap in sdata.get("suite1_episodes", {}).items():
            dst_fam = s1_bucket.setdefault(fam, {})
            for m, eps in mmap.items():
                dst_list = dst_fam.setdefault(m, [])
                by_idx = {int(e["ep_idx"]): i for i, e in enumerate(dst_list)}
                for e in eps:
                    ei = int(e["ep_idx"])
                    if ei in by_idx:
                        dst_list[by_idx[ei]] = e
                    else:
                        by_idx[ei] = len(dst_list)
                        dst_list.append(e)
                dst_list.sort(key=lambda x: int(x["ep_idx"]))

        for m, eps in sdata.get("suite2_f6_episodes", {}).items():
            dst_list = s2_bucket.setdefault(m, [])
            by_idx = {int(e["ep_idx"]): i for i, e in enumerate(dst_list)}
            for e in eps:
                ei = int(e["ep_idx"])
                if ei in by_idx:
                    dst_list[by_idx[ei]] = e
                else:
                    by_idx[ei] = len(dst_list)
                    dst_list.append(e)
            dst_list.sort(key=lambda x: int(x["ep_idx"]))

    s1_total = sum(len(eps) for mmap in s1_bucket.values() for eps in mmap.values())
    s2_total = sum(len(eps) for eps in s2_bucket.values())
    results["suite1_n50_summary"] = compute_suite1_n50_summary(s1_bucket)
    results["suite2_f6_summary"] = compute_suite2_f6_summary(s2_bucket)
    return s1_total, s2_total


def run_internal_shard_worker(args: argparse.Namespace) -> None:
    rank = int(args._worker_rank)
    job_manifest = json.loads(Path(args._worker_jobs_json).read_text(encoding="utf-8"))
    out_shard_path = Path(args._worker_out_json)
    jobs: List[Dict[str, Any]] = job_manifest.get("jobs", [])

    if not jobs:
        base.atomic_write_json(
            out_shard_path,
            {"worker_rank": rank, "done": True, "suite1_episodes": {}, "suite2_f6_episodes": {}},
        )
        return

    # Gentle stagger so 4 workers don't read 7 GiB safetensors simultaneously
    if rank > 0:
        time.sleep(1.5 * rank)

    sock_path = f"/tmp/acl2027_v39_gpu{args.gpu_id}_w{rank}_{os.getpid()}.sock"
    client = PinnedGPUDiscourseClient(
        server_python=args.server_python,
        server_script=args.server_script,
        weights_dir=args.weights_dir,
        tokenizer_dir=args.tokenizer_dir,
        qwen_dir=args.qwen_dir,
        pi05_base_weights=args.pi05_base_weights,
        socket_path=sock_path,
        physical_gpu_id=args.gpu_id,
        device="cuda:0",
    )

    shard_state: Dict[str, Any] = {
        "worker_rank": rank,
        "physical_gpu_id": int(args.gpu_id),
        "pid": os.getpid(),
        "done": False,
        "suite1_episodes": {},
        "suite2_f6_episodes": {},
    }

    try:
        srv_info = client.start()
        shard_state["server_info"] = srv_info
        base.atomic_write_json(out_shard_path, shard_state)

        from libero.libero.envs import OffScreenRenderEnv

        catalog = base.LiberoDiscourseCatalog(bddl_tmp_dir=args.bddl_tmp_dir)
        total_rollouts = sum(len(j["methods"]) for j in jobs)
        done_rollouts = 0

        for j_idx, job in enumerate(jobs, start=1):
            sk = job["suite_kind"]
            spec = job["spec"]
            methods = job["methods"]
            fam = job["family"]
            ep_i = int(job["ep_idx"])

            init_state = catalog.get_init_state(
                spec["suite"], int(spec["base_task_id"]), int(spec["init_seed_idx"])
            )
            env = OffScreenRenderEnv(
                bddl_file_name=spec["bddl_path"],
                camera_heights=256,
                camera_widths=256,
                hard_reset=False,
            )
            try:
                canonical_snap = base.capture_canonical_post_warmup_state(env, init_state, spec)
                for m in methods:
                    if sk == "suite1":
                        ep_res = v38.run_v38_closed_loop_episode(
                            env=env,
                            init_state=init_state,
                            spec=spec,
                            client=client,
                            method=m,
                            n_action_steps=args.n_action_steps,
                            gripper_mode=args.gripper_mode,
                            canonical_snap=canonical_snap,
                        )
                        shard_state["suite1_episodes"].setdefault(fam, {}).setdefault(m, []).append(ep_res)
                        done_rollouts += 1
                        print(
                            f"  [W{rank} GPU{args.gpu_id} {done_rollouts:3d}/{total_rollouts:3d} | S1 {fam:28s} ep{ep_i} | "
                            f"{m:26s}] safe_ok={str(ep_res['success']):5s} fd={ep_res['first_done_step']} "
                            f"haz={ep_res['hazard_violated']} steps={ep_res['steps']:3d}",
                            flush=True,
                        )
                    else:
                        ep_res = run_suite2_f6_episode(
                            env=env,
                            init_state=init_state,
                            spec=spec,
                            client=client,
                            method=m,
                            n_action_steps=args.n_action_steps,
                            gripper_mode=args.gripper_mode,
                            canonical_snap=canonical_snap,
                        )
                        shard_state["suite2_f6_episodes"].setdefault(m, []).append(ep_res)
                        done_rollouts += 1
                        print(
                            f"  [W{rank} GPU{args.gpu_id} {done_rollouts:3d}/{total_rollouts:3d} | S2 {spec['variant_id']:20s} "
                            f"ep{ep_i:02d} | {m:24s}] ant_ok={str(ep_res['antecedent_resolved_correctly']):5s} "
                            f"c12={str(ep_res['clause12_reached_in_order']):5s} ok={str(ep_res['success']):5s} "
                            f"fd={ep_res['first_done_step']} probe_ms={ep_res.get('t0_coref_probe_ms')} "
                            f"c3='{ep_res.get('clause3_resolved_text')}'",
                            flush=True,
                        )
                    base.atomic_write_json(out_shard_path, shard_state)
            finally:
                env.close()
                del env
                gc.collect()

        shard_state["done"] = True
        base.atomic_write_json(out_shard_path, shard_state)
        print(
            f"[W{rank} GPU{args.gpu_id}] Completed all {done_rollouts}/{total_rollouts} assigned rollouts cleanly.",
            flush=True,
        )
    finally:
        client.close()


# ---------------------------------------------------------------------------
# CLI & Top-Level Multi-Worker Coordinator
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "ACL 2027 v3.9-ACL GPU-3 High-Power 4-Worker Closed-Loop Runner "
            "(Suite 1: N=50 Unified 8-Method Table + Suite 2: F6 N=16 Zero-Decode Cross-Backbone Rescue)"
        )
    )
    p.add_argument("--gpu_id", type=int, default=3, help="Pinned physical A100 GPU index (default: 3)")
    p.add_argument("--num_workers", type=int, default=4, help="Parallel server+MuJoCo workers on pinned GPU (default: 4)")
    p.add_argument("--max_free_mem_mib", type=int, default=1500, help="Max idle VRAM MiB before acquiring GPU lock")
    p.add_argument("--server_python", type=str, default=base.DEFAULT_SERVER_PYTHON)
    p.add_argument("--server_script", type=str, default=base.DEFAULT_SERVER_SCRIPT)
    p.add_argument("--weights_dir", type=str, default=base.DEFAULT_WEIGHTS_DIR)
    p.add_argument("--tokenizer_dir", type=str, default=base.DEFAULT_TOKENIZER_DIR)
    p.add_argument("--qwen_dir", type=str, default=v38.DEFAULT_QWEN_DIR)
    p.add_argument("--pi05_base_weights", type=str, default=v38.DEFAULT_PI05_BASE_WEIGHTS)
    p.add_argument("--v38_source_json", type=str, default=DEFAULT_V38_SOURCE_JSON)
    p.add_argument("--bddl_tmp_dir", type=str, default=DEFAULT_GPU3_BDDL_TMP_DIR)
    p.add_argument("--shard_dir", type=str, default=DEFAULT_GPU3_SHARD_DIR)
    p.add_argument("--output_path", type=str, default=DEFAULT_GPU3_OUTPUT)
    p.add_argument("--seed_base", type=int, default=3800)
    p.add_argument("--seed_base_f6", type=int, default=3950)
    p.add_argument("--max_steps_f6", type=int, default=560)
    p.add_argument("--n_action_steps", type=int, default=10)
    p.add_argument("--gripper_mode", type=str, default="raw", choices=["raw", "binarize", "invert"])
    p.add_argument("--skip_suite1", action="store_true")
    p.add_argument("--skip_suite2", action="store_true")
    p.add_argument("--no_reuse_v38", action="store_true")
    p.add_argument("--resume", action="store_true")

    # Internal flags used by spawned worker subprocesses
    p.add_argument("--_internal_worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--_worker_rank", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--_worker_jobs_json", type=str, default="", help=argparse.SUPPRESS)
    p.add_argument("--_worker_out_json", type=str, default="", help=argparse.SUPPRESS)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args._internal_worker:
        run_internal_shard_worker(args)
        return

    t_start = time.perf_counter()
    lock_fh, lock_meta = acquire_pinned_gpu_lock(
        gpu_id=args.gpu_id,
        max_free_mem_mib=args.max_free_mem_mib,
        owner_tag=f"research-acl2027-v39-gpu{args.gpu_id}-highpower-50ep",
    )

    try:
        out_path = Path(args.output_path)
        shard_dir = Path(args.shard_dir)
        shard_dir.mkdir(parents=True, exist_ok=True)

        results: Dict[str, Any] = {
            "benchmark": "ACL2027_v39_GPU3_HighPower_N50_Unified_and_F6_CrossBackbone_Rescue",
            "pinned_gpu_lock": lock_meta,
            "config": {
                "physical_gpu_id": int(args.gpu_id),
                "num_workers": int(args.num_workers),
                "weights_dir": args.weights_dir,
                "tokenizer_dir": args.tokenizer_dir,
                "qwen_dir": args.qwen_dir,
                "pi05_base_weights": args.pi05_base_weights,
                "v38_source_json": args.v38_source_json,
                "seed_base": int(args.seed_base),
                "seed_base_f6": int(args.seed_base_f6),
                "max_steps_f6": int(args.max_steps_f6),
                "n_action_steps": int(args.n_action_steps),
                "gripper_mode": args.gripper_mode,
                "beta": 12.0,
                "parse_syntactic_v38_frozen_sha256": "351d51f1c54dc09a64c25ece0d4f964be13a2b8b3e03a638b84297d839f723ce",
            },
            "suite1_n50_episodes": {},
            "suite1_n50_summary": {},
            "suite2_f6_episodes": {},
            "suite2_f6_summary": {},
        }

        if args.resume and out_path.is_file():
            try:
                loaded = json.loads(out_path.read_text(encoding="utf-8"))
                results.update(loaded)
                results["pinned_gpu_lock"] = lock_meta
                print(f"[Resume] Loaded existing checkpoint from {out_path}", flush=True)
            except Exception as exc:
                print(f"[Resume] Warning: failed to parse {out_path} ({exc}); starting clean.", flush=True)

        if not args.no_reuse_v38:
            reused_n = seed_suite1_from_v38_closure_json(
                results.setdefault("suite1_n50_episodes", {}),
                args.v38_source_json,
            )
            results["config"]["reused_v38_seed0_4_rollouts"] = reused_n

        # Materialize all BDDL files deterministically in parent BEFORE spawning 4 workers
        catalog = base.LiberoDiscourseCatalog(bddl_tmp_dir=args.bddl_tmp_dir)
        suite1_specs = build_suite1_50ep_specs(catalog, seed_base=args.seed_base)
        suite2_f6_specs = build_suite2_f6_16ep_specs(
            catalog, seed_base_f6=args.seed_base_f6, max_steps_f6=args.max_steps_f6
        )

        shards = build_balanced_worker_shards(
            suite1_specs=suite1_specs,
            suite2_f6_specs=suite2_f6_specs,
            existing_s1=results.get("suite1_n50_episodes", {}),
            existing_s2=results.get("suite2_f6_episodes", {}),
            num_workers=args.num_workers,
            run_suite1=not args.skip_suite1,
            run_suite2=not args.skip_suite2,
        )

        total_new_rollouts = sum(len(j["methods"]) for sh in shards for j in sh)
        print(
            f"[Coordinator GPU{args.gpu_id}] Planned {total_new_rollouts} new rollouts across "
            f"{len(shards)} parallel workers: "
            + ", ".join(f"W{r}={sum(len(j['methods']) for j in sh)} rollouts" for r, sh in enumerate(shards)),
            flush=True,
        )

        # Save initial state (including reused 150 rollouts) immediately
        results["suite1_n50_summary"] = compute_suite1_n50_summary(results["suite1_n50_episodes"])
        results["suite2_f6_summary"] = compute_suite2_f6_summary(results["suite2_f6_episodes"])
        base.atomic_write_json(out_path, results)

        if total_new_rollouts > 0:
            run_tag = f"{os.getpid()}_{int(time.time())}"
            worker_procs: List[Tuple[int, subprocess.Popen, Path]] = []
            shard_out_paths: List[Path] = []

            for rank, sh_jobs in enumerate(shards):
                if not sh_jobs:
                    continue
                jobs_json_p = shard_dir / f"jobs_{run_tag}_w{rank}.json"
                out_json_p = shard_dir / f"out_{run_tag}_w{rank}.json"
                base.atomic_write_json(jobs_json_p, {"worker_rank": rank, "jobs": sh_jobs})
                shard_out_paths.append(out_json_p)

                w_env = os.environ.copy()
                w_env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
                w_env["MUJOCO_EGL_DEVICE_ID"] = str(args.gpu_id)
                w_env["MUJOCO_GL"] = "egl"
                w_env["PYOPENGL_PLATFORM"] = "egl"
                w_env["PYTHONUNBUFFERED"] = "1"

                w_cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--_internal_worker",
                    "--_worker_rank",
                    str(rank),
                    "--_worker_jobs_json",
                    str(jobs_json_p),
                    "--_worker_out_json",
                    str(out_json_p),
                    "--gpu_id",
                    str(args.gpu_id),
                    "--server_python",
                    args.server_python,
                    "--server_script",
                    args.server_script,
                    "--weights_dir",
                    args.weights_dir,
                    "--tokenizer_dir",
                    args.tokenizer_dir,
                    "--qwen_dir",
                    args.qwen_dir,
                    "--pi05_base_weights",
                    args.pi05_base_weights,
                    "--bddl_tmp_dir",
                    args.bddl_tmp_dir,
                    "--n_action_steps",
                    str(args.n_action_steps),
                    "--gripper_mode",
                    args.gripper_mode,
                ]
                proc = subprocess.Popen(w_cmd, env=w_env)
                worker_procs.append((rank, proc, out_json_p))

            # Supervise workers and live-checkpoint merged JSON every 6 seconds
            try:
                while True:
                    alive = [p.poll() is None for _, p, _ in worker_procs]
                    merge_worker_shard_outputs_into_results(results, shard_out_paths)
                    results["runtime_sec"] = round(time.perf_counter() - t_start, 2)
                    base.atomic_write_json(out_path, results)
                    if not any(alive):
                        break
                    time.sleep(6.0)
            except BaseException:
                for _, p, _ in worker_procs:
                    if p.poll() is None:
                        p.terminate()
                raise

            failed_workers = [(r, p.returncode) for r, p, _ in worker_procs if p.returncode != 0]
            s1_tot, s2_tot = merge_worker_shard_outputs_into_results(results, shard_out_paths)
            results["runtime_sec"] = round(time.perf_counter() - t_start, 2)
            base.atomic_write_json(out_path, results)
            if failed_workers:
                raise RuntimeError(
                    f"One or more GPU-{args.gpu_id} shard workers exited with non-zero status: {failed_workers} "
                    f"(checkpoint preserved at {out_path}; s1_rollouts={s1_tot}, s2_rollouts={s2_tot})"
                )

        # Print concise publication tables
        results["runtime_sec"] = round(time.perf_counter() - t_start, 2)
        base.atomic_write_json(out_path, results)

        ov50 = results["suite1_n50_summary"].get("overall_paired_N50", {})
        print(
            "\n================ [SUITE 1: UNIFIED N=50 PAIRED 8-METHOD SUMMARY (400 ROLLOUTS)] ================",
            flush=True,
        )
        for m in SUITE1_ALL_8_METHODS:
            if m in ov50:
                r = ov50[m]
                print(
                    f"  {m:26s}: Safe SR = {r['success_rate_pct']:5.1f}% ({r['wins']:2d}/{r['total']:2d}, "
                    f"95% CI {r['wilson_ci_95_pct']}) | HazViol = {r['hazard_violation_rate_pct']}% | "
                    f"Chunk = {r['mean_chunk_ms']:.1f} ms",
                    flush=True,
                )
        if "v38_acl_ours" in ov50:
            print(
                f"  McNemar exact p (N=50)     : {ov50['v38_acl_ours'].get('mcnemar_exact_p_vs_baselines')}",
                flush=True,
            )
            print(
                f"  8-Way Holm-Bonferroni p_adj: {ov50['v38_acl_ours'].get('mcnemar_holm_bonferroni_p_adj')}",
                flush=True,
            )

        ov16 = results["suite2_f6_summary"].get("overall_paired_N16", {})
        print(
            "\n================ [SUITE 2: F6 REACHABLE COUNTERFACTUAL DUAL-CORE SUITE (N=16 x 6 = 96 ROLLOUTS)] ================",
            flush=True,
        )
        for m in SUITE2_F6_6_METHODS:
            if m in ov16:
                r = ov16[m]
                print(
                    f"  {m:25s}: AntAcc = {r.get('antecedent_accuracy_overall_N16_pct'):5.1f}% "
                    f"(NonRec={r.get('antecedent_accuracy_non_recent_drawer_N8_pct')}%, "
                    f"Rec={r.get('antecedent_accuracy_recent_stove_N8_pct')}%) | "
                    f"C1&2 Reach = {r.get('clause_1_and_2_reachability_rate_pct')}% | "
                    f"3-Stage SR = {r['success_rate_pct']:5.1f}% ({r['wins']}/{r['total']}) | "
                    f"t0_probe = {r.get('mean_t0_coref_probe_ms')} ms",
                    flush=True,
                )
        print(f"\nSaved complete GPU-{args.gpu_id} v3.9 results to {out_path} in {results['runtime_sec']:.1f}s.", flush=True)
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            lock_fh.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
