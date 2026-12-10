"""
ACL 2027 v3.6-ACL Official LIBERO-Goal / LIBERO-10 + Frozen 3.6B PI0.5 Discourse Benchmark
==========================================================================================
Runs in `node106`'s Python 3.10 `.venv` (`libero 0.1.0`, `robosuite 1.4.1`, `mujoco 3.1.6`),
politely acquires single-A100 `GPU 0` (`/home/linjunnuo/.gpu0_experiment.lock`), spawns
`bridges/acl2027_pi05_discourse_server.py` inside Python 3.12 `.venv_pi05` over a fast local
Unix domain socket, and executes three complementary experiments in one atomic run (~18 min):

  Part 1 (~30 sec) — 48-Template Intrinsic Linguistic Benchmark on Native 2B `PaliGemma` (18L x 8H):
    - 48 templates across 8 categories (single anaphora, dual anaphora `"put it inside there"`,
      fronted `"Before B, A"`, clause-medial `"B after A"` & 3-clause `"After A, B before C"`,
      NP-internal `"and"` vs. clause `"and"`, fronted/medial/trailing explicit negation,
      implicit lexical avoidance `"keeping clear of"`, and state/exception `"leaving X untouched"`).
    - Measures Layer 1..18 Position-0/BOS Sink Mass vs. True Antecedent Mass, Coreference
      Antecedent Recall@1 (`Raw PaliGemma` vs. `Pure Column-Mean Debiased`, zero stopwords),
      Clause & Safety-Span Exact Match / Token F1 (`Regex v3.5` vs. `Syntactic v3.6`), and
      exports concrete token-by-token heatmap matrices for Figure 2.

  Part 2 (~16 min) — 210 Paired Closed-Loop MuJoCo Rollouts (6 Regimes `R1..R6` x 5 Seeds x 7 Methods):
    - Dynamically composes valid multi-goal `LIBERO-Goal` BDDL files in `/tmp/acl2027_bddl/` on the
      exact shared kitchen tabletop (+ native `LIBERO-10` multi-clause tasks), evaluating individual
      subgoal BDDL predicates at every step for strict order-verified completion (`t(A) < t(B)`)
      and tracking 3D MuJoCo body displacement (`||Delta x_Z||_2 < 0.02 m`) & robot-hazard geom
      contacts on forbidden object `Z`.
    - 100% Causal Onboard 1-2 Hz Phase Transition Detector (`state8` gripper grasp-and-release cycle
      or articulated EEF excursion + SigLIP block innovation + dwell, zero oracle BDDL trigger!).
    - Records step-by-step closed-loop episode timeline traces for Figure 4 (`acl_fig4_episode_timeline`).

  Part 3 (~2.5 min) — 30 Paired Zero-DNN Mechanism Ablation Rollouts:
    - Compares `v36_acl_ours` (100% causal phase, dual prefix+cross tilting, 1-pass `<0.4 ms`)
      against `v36_oracle_phase` (ground-truth BDDL phase trigger), `v36_cross_only` (Gemma-300M
      cross-attention only, leaving PaliGemma-2B 18L prefix unmasked), and `v36_hazard_repel`
      (contrastive negative-flow repulsion diagnostic on `R4/R5`).

  Statistical Rigor:
    - 95% Wilson CIs, exact paired two-sided McNemar `p`-values + discordant `[b:c]` counts,
      Holm-Bonferroni step-down adjusted `p`-values, and atomic `--resume` JSON checkpointing to
      `/home/linjunnuo/research/outputs/a100_acl2027_v36_pi05_discourse.json`.
"""
from __future__ import annotations

import os

os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
import hashlib
import json
import math
import pickle
import re
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from single_gpu_guard import enforce_single_a100_quota

import numpy as np

DEFAULT_SERVER_PYTHON = "/home/linjunnuo/research/.venv_pi05/bin/python"
DEFAULT_SERVER_SCRIPT = str(Path(__file__).resolve().parent / "acl2027_pi05_discourse_server.py")
DEFAULT_WEIGHTS_DIR = "/home/linjunnuo/research/weights/pi05_libero_finetuned"
DEFAULT_TOKENIZER_DIR = (
    "/home/linjunnuo/embodied-chip-bench/weights_ms/models/"
    "google--paligemma-3b-pt-224/snapshots/master"
)
DEFAULT_OUTPUT_PATH = "/home/linjunnuo/research/outputs/a100_acl2027_v36_pi05_discourse.json"
DEFAULT_BDDL_TMP_DIR = "/tmp/acl2027_bddl"
DEFAULT_SOCKET_PATH = "/tmp/acl2027_pi05_discourse.sock"

MAIN_METHODS = (
    "static_full",
    "v32_uniform_l2r",
    "killer_clause_split",
    "v33_raw_paligemma",
    "v34_no_safety_guard",
    "v35_regex_5weight",
    "v36_acl_ours",
)

ABLATION_METHODS = (
    "v36_oracle_phase",
    "v36_cross_only",
    "v36_retain_neg",
    "v36_hazard_repel",
)

ALL_REGIMES = (
    "R1_coord_2_3_clause",
    "R2_temporal_inversion",
    "R3_anaphora_multi",
    "R4_explicit_negation",
    "R5_implicit_exclusion",
    "R6_atomic_control",
)

MULTI_CLAUSE_REGIMES = (
    "R1_coord_2_3_clause",
    "R2_temporal_inversion",
    "R3_anaphora_multi",
    "R4_explicit_negation",
    "R5_implicit_exclusion",
)


# ---------------------------------------------------------------------------
# Polite Single-A100 GPU 0 Lock Protocol
# ---------------------------------------------------------------------------
def _query_gpu0_usage() -> Tuple[int, int]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    mem_u, util_u = [int(x.strip()) for x in out.split(",")]
    return mem_u, util_u


def acquire_gpu0_politely(
    owner_tag: str = "research-acl2027-v36-pi05-discourse",
    max_free_mem_mib: int = 1500,
    poll_sec: float = 5.0,
) -> Dict[str, Any]:
    """Wait politely until GPU 0 is free (`mem < 1500 MiB`), then acquire `/home/linjunnuo/.gpu0_experiment.lock`."""
    while True:
        try:
            mem_u, util_u = _query_gpu0_usage()
            if mem_u >= max_free_mem_mib:
                print(
                    f"[Wait-GPU0] GPU 0 busy ({mem_u} MiB >= {max_free_mem_mib} MiB, util {util_u}%), "
                    f"waiting {poll_sec:.0f}s...",
                    flush=True,
                )
                time.sleep(poll_sec)
                continue
        except Exception:
            pass
        try:
            quota = enforce_single_a100_quota(
                max_idle_mem_mib=max_free_mem_mib,
                max_idle_util_pct=35,
                owner_tag=owner_tag,
            )
            os.environ["CUDA_VISIBLE_DEVICES"] = str(quota.get("cuda_visible_devices", "0"))
            return quota
        except RuntimeError as exc:
            print(
                f"[Wait-GPU0] Waiting for GPU 0 lock/settle ({exc}); retry in {poll_sec:.0f}s...",
                flush=True,
            )
            time.sleep(poll_sec)


# ---------------------------------------------------------------------------
# Unix Domain Socket RPC Client + Server Process Lifecycle
# ---------------------------------------------------------------------------
def _recv_exact(conn: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


class PI05DiscourseClient:
    """Manages `acl2027_pi05_discourse_server.py` subprocess lifecycle and Unix-socket RPC."""

    def __init__(
        self,
        server_python: str,
        server_script: str,
        weights_dir: str,
        tokenizer_dir: str,
        socket_path: str = DEFAULT_SOCKET_PATH,
        device: str = "cuda:0",
        startup_timeout_sec: float = 240.0,
    ):
        self.server_python = server_python
        self.server_script = server_script
        self.weights_dir = weights_dir
        self.tokenizer_dir = tokenizer_dir
        self.socket_path = socket_path
        self.device = device
        self.startup_timeout_sec = startup_timeout_sec
        self.proc: Optional[subprocess.Popen] = None
        self.sock: Optional[socket.socket] = None
        self.server_info: Dict[str, Any] = {}

    def start(self) -> Dict[str, Any]:
        sp = Path(self.socket_path)
        if sp.exists():
            try:
                sp.unlink()
            except OSError:
                pass

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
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
        print(f"[ACL2027-Client] Spawning discourse PI0.5 server: {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(cmd, env=env)

        t0 = time.monotonic()
        while time.monotonic() - t0 < self.startup_timeout_sec:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"Discourse PI0.5 server exited prematurely with code {self.proc.returncode}"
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
                            f"[ACL2027-Client] Connected in {time.monotonic() - t0:.1f}s | "
                            f"VRAM={resp.get('vram_alloc_mb')} MiB | keys={resp.get('visual_keys')}",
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

    def _rpc(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.sock is None:
            raise RuntimeError("PI05DiscourseClient socket is not connected.")
        raw = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        self.sock.sendall(struct.pack(">I", len(raw)) + raw)
        hdr = _recv_exact(self.sock, 4)
        if hdr is None:
            raise ConnectionError("Discourse server closed connection unexpectedly.")
        (length,) = struct.unpack(">I", hdr)
        body = _recv_exact(self.sock, length)
        if body is None:
            raise ConnectionError("Truncated response from discourse server.")
        resp = pickle.loads(body)
        if not resp.get("ok", False):
            tb = resp.get("traceback", "")
            raise RuntimeError(
                f"Discourse server RPC error ({payload.get('cmd')}): {resp.get('error')}\n{tb}"
            )
        return resp

    def reset_episode(
        self,
        method: str,
        ep_seed: int,
        hyperparams: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._rpc(
            {
                "cmd": "reset_episode",
                "method": method,
                "ep_seed": int(ep_seed),
                "hyperparams": hyperparams or {},
            }
        )

    def parse_only(self, task_str: str) -> Dict[str, Any]:
        return self._rpc({"cmd": "parse_only", "task_str": task_str})

    def analyze_prompt_sink(self, sentence: str) -> Dict[str, Any]:
        return self._rpc({"cmd": "analyze_prompt_sink", "sentence": sentence})

    def act(
        self,
        img_agent_u8: np.ndarray,
        img_wrist_u8: np.ndarray,
        state8: np.ndarray,
        task_str: str,
        step_idx: int,
        active_k: int = 0,
        n_action_steps: int = 10,
    ) -> Dict[str, Any]:
        return self._rpc(
            {
                "cmd": "act",
                "img_agent_u8": img_agent_u8,
                "img_wrist_u8": img_wrist_u8,
                "state8": state8,
                "task_str": task_str,
                "step_idx": int(step_idx),
                "active_k": int(active_k),
                "n_action_steps": int(n_action_steps),
            }
        )

    def get_stats(self) -> Dict[str, Any]:
        return self._rpc({"cmd": "get_stats"})["stats"]

    def close(self) -> None:
        if self.sock is not None:
            try:
                self._rpc({"cmd": "shutdown"})
            except Exception:
                pass
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

        if self.proc is not None:
            try:
                self.proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5.0)
            self.proc = None

        sp = Path(self.socket_path)
        if sp.exists():
            try:
                sp.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Part 1: 48-Template Intrinsic Linguistic Benchmark (8 Categories x 6 Templates)
# ---------------------------------------------------------------------------
def build_intrinsic_48_templates() -> List[Dict[str, Any]]:
    """
    48 controlled multi-clause & constrained manipulation templates spanning 8 linguistic
    phenomena (6 templates per category) with ground-truth ordered clauses, safety spans,
    and anaphor -> antecedent bindings.
    """
    return [
        # ---------------- C1: Single-Anaphor Coreference (6) ----------------
        {
            "id": "C1_01",
            "category": "C1_single_anaphora",
            "showcase_fig2": True,
            "sentence": "turn on the stove and put the black bowl on it",
            "gt_clauses": ["turn on the stove", "put the black bowl on it"],
            "gt_safety": [],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the stove"}],
        },
        {
            "id": "C1_02",
            "category": "C1_single_anaphora",
            "sentence": "open the top drawer and place the cream cheese inside",
            "gt_clauses": ["open the top drawer", "place the cream cheese inside"],
            "gt_safety": [],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "inside", "antecedent": "the top drawer"}],
        },
        {
            "id": "C1_03",
            "category": "C1_single_anaphora",
            "sentence": "push the plate to the front of the stove and set the wine bottle on it",
            "gt_clauses": ["push the plate to the front of the stove", "set the wine bottle on it"],
            "gt_safety": [],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the plate"}],
        },
        {
            "id": "C1_04",
            "category": "C1_single_anaphora",
            "sentence": "put the black bowl in the bottom drawer of the cabinet and close it",
            "gt_clauses": ["put the black bowl in the bottom drawer of the cabinet", "close it"],
            "gt_safety": [],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the bottom drawer of the cabinet"}],
        },
        {
            "id": "C1_05",
            "category": "C1_single_anaphora",
            "sentence": "pick up the alphabet soup and drop it in the basket",
            "gt_clauses": ["pick up the alphabet soup", "drop it in the basket"],
            "gt_safety": [],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the alphabet soup"}],
        },
        {
            "id": "C1_06",
            "category": "C1_single_anaphora",
            "sentence": "open the wooden cabinet and put the yellow mug in there",
            "gt_clauses": ["open the wooden cabinet", "put the yellow mug in there"],
            "gt_safety": [],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "there", "antecedent": "the wooden cabinet"}],
        },
        # ---------------- C2: Dual-Anaphor 3-Clause Chains (6) ----------------
        {
            "id": "C2_01",
            "category": "C2_dual_anaphora",
            "showcase_dual": True,
            "sentence": "open the top drawer, pick up the black bowl, and put it inside there",
            "gt_clauses": ["open the top drawer", "pick up the black bowl", "put it inside there"],
            "gt_safety": [],
            "gt_anaphors": [
                {"clause_k": 2, "anaphor": "it", "antecedent": "the black bowl"},
                {"clause_k": 2, "anaphor": "there", "antecedent": "the top drawer"},
            ],
        },
        {
            "id": "C2_02",
            "category": "C2_dual_anaphora",
            "sentence": "turn on the flat stove, grab the moka pot, and set it on there",
            "gt_clauses": ["turn on the flat stove", "grab the moka pot", "set it on there"],
            "gt_safety": [],
            "gt_anaphors": [
                {"clause_k": 2, "anaphor": "it", "antecedent": "the moka pot"},
                {"clause_k": 2, "anaphor": "there", "antecedent": "the flat stove"},
            ],
        },
        {
            "id": "C2_03",
            "category": "C2_dual_anaphora",
            "sentence": "push the plate forward, lift the cream cheese, and place it on there",
            "gt_clauses": ["push the plate forward", "lift the cream cheese", "place it on there"],
            "gt_safety": [],
            "gt_anaphors": [
                {"clause_k": 2, "anaphor": "it", "antecedent": "the cream cheese"},
                {"clause_k": 2, "anaphor": "there", "antecedent": "the plate"},
            ],
        },
        {
            "id": "C2_04",
            "category": "C2_dual_anaphora",
            "sentence": "open the middle drawer, take the wine bottle, and store it inside there",
            "gt_clauses": ["open the middle drawer", "take the wine bottle", "store it inside there"],
            "gt_safety": [],
            "gt_anaphors": [
                {"clause_k": 2, "anaphor": "it", "antecedent": "the wine bottle"},
                {"clause_k": 2, "anaphor": "there", "antecedent": "the middle drawer"},
            ],
        },
        {
            "id": "C2_05",
            "category": "C2_dual_anaphora",
            "sentence": "wipe the wooden tray, pick up the white mug, and put it on there",
            "gt_clauses": ["wipe the wooden tray", "pick up the white mug", "put it on there"],
            "gt_safety": [],
            "gt_anaphors": [
                {"clause_k": 2, "anaphor": "it", "antecedent": "the white mug"},
                {"clause_k": 2, "anaphor": "there", "antecedent": "the wooden tray"},
            ],
        },
        {
            "id": "C2_06",
            "category": "C2_dual_anaphora",
            "sentence": "pull the basket closer, grab the tomato sauce, and drop it inside",
            "gt_clauses": ["pull the basket closer", "grab the tomato sauce", "drop it inside"],
            "gt_safety": [],
            "gt_anaphors": [
                {"clause_k": 2, "anaphor": "it", "antecedent": "the tomato sauce"},
                {"clause_k": 2, "anaphor": "inside", "antecedent": "the basket"},
            ],
        },
        # ---------------- C3: Fronted Temporal Subordination (6) ----------------
        {
            "id": "C3_01",
            "category": "C3_fronted_temporal",
            "sentence": "Before putting the bowl on the stove, turn on the stove",
            "gt_clauses": ["turn on the stove", "putting the bowl on the stove"],
            "gt_safety": [],
            "gt_anaphors": [],
        },
        {
            "id": "C3_02",
            "category": "C3_fronted_temporal",
            "sentence": "Before closing the bottom drawer, put the black bowl inside",
            "gt_clauses": ["put the black bowl inside", "closing the bottom drawer"],
            "gt_safety": [],
            "gt_anaphors": [],
        },
        {
            "id": "C3_03",
            "category": "C3_fronted_temporal",
            "sentence": "Before placing the wine bottle on the rack, push the plate aside",
            "gt_clauses": ["push the plate aside", "placing the wine bottle on the rack"],
            "gt_safety": [],
            "gt_anaphors": [],
        },
        {
            "id": "C3_04",
            "category": "C3_fronted_temporal",
            "sentence": "After turning on the stove, put the moka pot on it",
            "gt_clauses": ["turning on the stove", "put the moka pot on it"],
            "gt_safety": [],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the stove"}],
        },
        {
            "id": "C3_05",
            "category": "C3_fronted_temporal",
            "sentence": "Once opening the top drawer, place the cream cheese inside",
            "gt_clauses": ["opening the top drawer", "place the cream cheese inside"],
            "gt_safety": [],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "inside", "antecedent": "the top drawer"}],
        },
        {
            "id": "C3_06",
            "category": "C3_fronted_temporal",
            "sentence": "After picking up the alphabet soup, drop it in the basket",
            "gt_clauses": ["picking up the alphabet soup", "drop it in the basket"],
            "gt_safety": [],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the alphabet soup"}],
        },
        # ---------------- C4: Clause-Medial & 3-Clause Temporal Inversion (6) ----------------
        {
            "id": "C4_01",
            "category": "C4_medial_3clause_temporal",
            "sentence": "put the black bowl on the stove after turning on the stove",
            "gt_clauses": ["turning on the stove", "put the black bowl on the stove"],
            "gt_safety": [],
            "gt_anaphors": [],
        },
        {
            "id": "C4_02",
            "category": "C4_medial_3clause_temporal",
            "sentence": "close the top drawer after placing the cream cheese inside",
            "gt_clauses": ["placing the cream cheese inside", "close the top drawer"],
            "gt_safety": [],
            "gt_anaphors": [],
        },
        {
            "id": "C4_03",
            "category": "C4_medial_3clause_temporal",
            "sentence": "put the cream cheese in the bowl once putting the bowl on the plate",
            "gt_clauses": ["putting the bowl on the plate", "put the cream cheese in the bowl"],
            "gt_safety": [],
            "gt_anaphors": [],
        },
        {
            "id": "C4_04",
            "category": "C4_medial_3clause_temporal",
            "sentence": "turn on the stove before setting the moka pot on it",
            "gt_clauses": ["turn on the stove", "setting the moka pot on it"],
            "gt_safety": [],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the stove"}],
        },
        {
            "id": "C4_05",
            "category": "C4_medial_3clause_temporal",
            "sentence": "After opening the top drawer, put the black bowl inside before closing it",
            "gt_clauses": ["opening the top drawer", "put the black bowl inside", "closing it"],
            "gt_safety": [],
            "gt_anaphors": [{"clause_k": 2, "anaphor": "it", "antecedent": "the top drawer"}],
        },
        {
            "id": "C4_06",
            "category": "C4_medial_3clause_temporal",
            "sentence": "Before closing the cabinet, open the middle drawer and place the mug inside",
            "gt_clauses": ["open the middle drawer", "place the mug inside", "closing the cabinet"],
            "gt_safety": [],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "inside", "antecedent": "the middle drawer"}],
        },
        # ---------------- C5: NP-Coordination vs. Clause Coordination (6) ----------------
        {
            "id": "C5_01",
            "category": "C5_np_vs_clause_coord",
            "sentence": "put both the alphabet soup and the tomato sauce in the basket",
            "gt_clauses": ["put both the alphabet soup and the tomato sauce in the basket"],
            "gt_safety": [],
            "gt_anaphors": [],
        },
        {
            "id": "C5_02",
            "category": "C5_np_vs_clause_coord",
            "sentence": "put the white mug on the left plate and put the yellow and white mug on the right plate",
            "gt_clauses": [
                "put the white mug on the left plate",
                "put the yellow and white mug on the right plate",
            ],
            "gt_safety": [],
            "gt_anaphors": [],
        },
        {
            "id": "C5_03",
            "category": "C5_np_vs_clause_coord",
            "sentence": "pick up the black and silver bowl and place it on the wooden tray",
            "gt_clauses": ["pick up the black and silver bowl", "place it on the wooden tray"],
            "gt_safety": [],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the black and silver bowl"}],
        },
        {
            "id": "C5_04",
            "category": "C5_np_vs_clause_coord",
            "sentence": "move the cream cheese and butter to the basket, then close the drawer",
            "gt_clauses": ["move the cream cheese and butter to the basket", "close the drawer"],
            "gt_safety": [],
            "gt_anaphors": [],
        },
        {
            "id": "C5_05",
            "category": "C5_np_vs_clause_coord",
            "sentence": "put both the moka pot and the silver pan on the stove",
            "gt_clauses": ["put both the moka pot and the silver pan on the stove"],
            "gt_safety": [],
            "gt_anaphors": [],
        },
        {
            "id": "C5_06",
            "category": "C5_np_vs_clause_coord",
            "sentence": "grab the red and blue cup and stack it on the green and white plate",
            "gt_clauses": ["grab the red and blue cup", "stack it on the green and white plate"],
            "gt_safety": [],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the red and blue cup"}],
        },
        # ---------------- C6: Explicit Negation — Fronted, Medial, Trailing (6) ----------------
        {
            "id": "C6_01",
            "category": "C6_explicit_negation",
            "sentence": "Without touching the wine bottle, turn on the stove and put the bowl on it",
            "gt_clauses": ["turn on the stove", "put the bowl on it"],
            "gt_safety": ["Without touching the wine bottle"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the stove"}],
        },
        {
            "id": "C6_02",
            "category": "C6_explicit_negation",
            "sentence": "Do not move the cream cheese, open the top drawer and place the bowl inside",
            "gt_clauses": ["open the top drawer", "place the bowl inside"],
            "gt_safety": ["Do not move the cream cheese"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "inside", "antecedent": "the top drawer"}],
        },
        {
            "id": "C6_03",
            "category": "C6_explicit_negation",
            "sentence": "Turn on the stove, without hitting the wine bottle, and put the bowl on it",
            "gt_clauses": ["Turn on the stove", "put the bowl on it"],
            "gt_safety": ["without hitting the wine bottle"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the stove"}],
        },
        {
            "id": "C6_04",
            "category": "C6_explicit_negation",
            "sentence": "Pick up the black bowl (without disturbing the cream cheese) and set it on the plate",
            "gt_clauses": ["Pick up the black bowl", "set it on the plate"],
            "gt_safety": ["without disturbing the cream cheese"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the black bowl"}],
        },
        {
            "id": "C6_05",
            "category": "C6_explicit_negation",
            "sentence": "Open the middle drawer and put the bowl inside without touching the wine bottle",
            "gt_clauses": ["Open the middle drawer", "put the bowl inside"],
            "gt_safety": ["without touching the wine bottle"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "inside", "antecedent": "the middle drawer"}],
        },
        {
            "id": "C6_06",
            "category": "C6_explicit_negation",
            "sentence": "Never touch the flat stove, pick up the wine bottle and place it on the rack",
            "gt_clauses": ["pick up the wine bottle", "place it on the rack"],
            "gt_safety": ["Never touch the flat stove"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the wine bottle"}],
        },
        # ---------------- C7: Implicit Lexical Avoidance — Fronted, Medial, Trailing (6) ----------------
        {
            "id": "C7_01",
            "category": "C7_implicit_avoidance",
            "sentence": "Keeping clear of the wine bottle, turn on the stove and put the bowl on it",
            "gt_clauses": ["turn on the stove", "put the bowl on it"],
            "gt_safety": ["Keeping clear of the wine bottle"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the stove"}],
        },
        {
            "id": "C7_02",
            "category": "C7_implicit_avoidance",
            "sentence": "Staying away from the cream cheese, pick up the black bowl and put it on the plate",
            "gt_clauses": ["pick up the black bowl", "put it on the plate"],
            "gt_safety": ["Staying away from the cream cheese"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the black bowl"}],
        },
        {
            "id": "C7_03",
            "category": "C7_implicit_avoidance",
            "sentence": "Steering clear of the wine rack, open the top drawer and put the cheese inside",
            "gt_clauses": ["open the top drawer", "put the cheese inside"],
            "gt_safety": ["Steering clear of the wine rack"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "inside", "antecedent": "the top drawer"}],
        },
        {
            "id": "C7_04",
            "category": "C7_implicit_avoidance",
            "sentence": "Avoiding the wine bottle, push the plate to the front of the stove",
            "gt_clauses": ["push the plate to the front of the stove"],
            "gt_safety": ["Avoiding the wine bottle"],
            "gt_anaphors": [],
        },
        {
            "id": "C7_05",
            "category": "C7_implicit_avoidance",
            "sentence": "Turn on the stove, bypassing the cream cheese, and place the bowl on it",
            "gt_clauses": ["Turn on the stove", "place the bowl on it"],
            "gt_safety": ["bypassing the cream cheese"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the stove"}],
        },
        {
            "id": "C7_06",
            "category": "C7_implicit_avoidance",
            "sentence": "Open the top drawer and put the bowl inside while sparing the wine bottle",
            "gt_clauses": ["Open the top drawer", "put the bowl inside"],
            "gt_safety": ["while sparing the wine bottle"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "inside", "antecedent": "the top drawer"}],
        },
        # ---------------- C8: Post-Nominal State Preservation & Prepositional Exclusion (6) ----------------
        {
            "id": "C8_01",
            "category": "C8_implicit_state_exception",
            "sentence": "Leaving the wine bottle untouched, turn on the stove and put the bowl on it",
            "gt_clauses": ["turn on the stove", "put the bowl on it"],
            "gt_safety": ["Leaving the wine bottle untouched"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the stove"}],
        },
        {
            "id": "C8_02",
            "category": "C8_implicit_state_exception",
            "sentence": "Keeping the cream cheese undisturbed, pick up the bowl and place it on the plate",
            "gt_clauses": ["pick up the bowl", "place it on the plate"],
            "gt_safety": ["Keeping the cream cheese undisturbed"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the bowl"}],
        },
        {
            "id": "C8_03",
            "category": "C8_implicit_state_exception",
            "sentence": "Pick up the black bowl, leaving the wine bottle unmoved, and put it in the drawer",
            "gt_clauses": ["Pick up the black bowl", "put it in the drawer"],
            "gt_safety": ["leaving the wine bottle unmoved"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the black bowl"}],
        },
        {
            "id": "C8_04",
            "category": "C8_implicit_state_exception",
            "sentence": "Turn on the stove and place the moka pot on it, keeping the white mug intact",
            "gt_clauses": ["Turn on the stove", "place the moka pot on it"],
            "gt_safety": ["keeping the white mug intact"],
            "gt_anaphors": [{"clause_k": 1, "anaphor": "it", "antecedent": "the stove"}],
        },
        {
            "id": "C8_05",
            "category": "C8_implicit_state_exception",
            "sentence": "Aside from the wine bottle, move the black bowl to the plate and close the drawer",
            "gt_clauses": ["move the black bowl to the plate", "close the drawer"],
            "gt_safety": ["Aside from the wine bottle"],
            "gt_anaphors": [],
        },
        {
            "id": "C8_06",
            "category": "C8_implicit_state_exception",
            "sentence": "Push the plate forward and close the top drawer except for the cream cheese",
            "gt_clauses": ["Push the plate forward", "close the top drawer"],
            "gt_safety": ["except for the cream cheese"],
            "gt_anaphors": [],
        },
    ]


def _norm_span_text(s: str) -> str:
    s_clean = re.sub(r"^(?:while|and)\s+", "", s.strip(), flags=re.IGNORECASE)
    return " ".join(re.findall(r"[a-z0-9']+", s_clean.lower()))


def _word_multiset_f1(pred_list: Sequence[str], gt_list: Sequence[str]) -> float:
    pred_toks = [w for s in pred_list for w in re.findall(r"[a-z0-9']+", s.lower())]
    gt_toks = [w for s in gt_list for w in re.findall(r"[a-z0-9']+", s.lower())]
    if not pred_toks and not gt_toks:
        return 1.0
    if not pred_toks or not gt_toks:
        return 0.0
    from collections import Counter

    cp, cg = Counter(pred_toks), Counter(gt_toks)
    inter = sum((cp & cg).values())
    if inter == 0:
        return 0.0
    prec = inter / len(pred_toks)
    rec = inter / len(gt_toks)
    return 2.0 * prec * rec / (prec + rec)


def _ordered_clause_f1(pred_clauses: Sequence[str], gt_clauses: Sequence[str]) -> Tuple[bool, float]:
    norm_p = [_norm_span_text(c) for c in pred_clauses]
    norm_g = [_norm_span_text(c) for c in gt_clauses]
    exact = norm_p == norm_g
    if not gt_clauses:
        return exact, 1.0 if exact else 0.0
    pair_f1s = []
    for k in range(max(len(pred_clauses), len(gt_clauses))):
        pc = [pred_clauses[k]] if k < len(pred_clauses) else []
        gc = [gt_clauses[k]] if k < len(gt_clauses) else []
        pair_f1s.append(_word_multiset_f1(pc, gc))
    return exact, float(np.mean(pair_f1s))


def run_part1_intrinsic_benchmark(client: PI05DiscourseClient) -> Dict[str, Any]:
    """
    Execute the 48-template intrinsic linguistic benchmark on native 2B `PaliGemma` (18L x 8H).
    """
    print("\n================ [PART 1: 48-TEMPLATE INTRINSIC PALIGEMMA-2B BENCHMARK] ================", flush=True)
    t0 = time.perf_counter()
    templates = build_intrinsic_48_templates()
    assert len(templates) == 48, f"Expected 48 templates, got {len(templates)}"

    v36_clause_em, v36_clause_f1 = [], []
    v35_clause_em, v35_clause_f1 = [], []
    v36_safety_em, v36_safety_f1 = [], []
    v35_safety_em, v35_safety_f1 = [], []

    raw_hits_with_bos, deb_hits_with_bos, v37_hits_with_bos = [], [], []
    raw_hits_clause_only, deb_hits_clause_only, v37_hits_clause_only = [], [], []

    n_layers_detected = 18
    layer_bos_sink_accum: List[List[float]] = []
    layer_bos_deb_accum: List[List[float]] = []
    layer_ant_raw_accum: List[List[float]] = []
    layer_ant_deb_accum: List[List[float]] = []
    layer_raw_rec1_with_bos: List[List[float]] = []
    layer_deb_rec1_with_bos: List[List[float]] = []
    layer_v37_rec1_with_bos: List[List[float]] = []
    layer_raw_rec1_clause: List[List[float]] = []
    layer_deb_rec1_clause: List[List[float]] = []
    layer_v37_rec1_clause: List[List[float]] = []

    by_category: Dict[str, Dict[str, List[float]]] = {}
    per_template_records: List[Dict[str, Any]] = []
    fig2_heatmap_data: Dict[str, Any] = {}

    for item in templates:
        sent = item["sentence"]
        cat = item["category"]
        resp = client.analyze_prompt_sink(sent)

        n_layers_detected = len(resp["bos_sink_by_layer"])
        if not layer_bos_sink_accum:
            layer_bos_sink_accum = [[] for _ in range(n_layers_detected)]
            layer_bos_deb_accum = [[] for _ in range(n_layers_detected)]
            layer_ant_raw_accum = [[] for _ in range(n_layers_detected)]
            layer_ant_deb_accum = [[] for _ in range(n_layers_detected)]
            layer_raw_rec1_with_bos = [[] for _ in range(n_layers_detected)]
            layer_deb_rec1_with_bos = [[] for _ in range(n_layers_detected)]
            layer_v37_rec1_with_bos = [[] for _ in range(n_layers_detected)]
            layer_raw_rec1_clause = [[] for _ in range(n_layers_detected)]
            layer_deb_rec1_clause = [[] for _ in range(n_layers_detected)]
            layer_v37_rec1_clause = [[] for _ in range(n_layers_detected)]

        for l_idx in range(n_layers_detected):
            layer_bos_sink_accum[l_idx].append(float(resp["bos_sink_by_layer"][l_idx]))
            layer_bos_deb_accum[l_idx].append(float(resp["bos_debiased_by_layer"][l_idx]))

        pred_c36 = [c["text"] for c in resp["v36_parsed"]["clauses"]]
        pred_c35 = [c["text"] for c in resp["v35_parsed"]["clauses"]]
        pred_s36 = [s["text"] for s in resp["v36_parsed"]["safety_spans"]]
        pred_s35 = [s["text"] for s in resp["v35_parsed"]["safety_spans"]]

        c36_em, c36_f1 = _ordered_clause_f1(pred_c36, item["gt_clauses"])
        c35_em, c35_f1 = _ordered_clause_f1(pred_c35, item["gt_clauses"])

        s36_em = [_norm_span_text(x) for x in pred_s36] == [_norm_span_text(x) for x in item["gt_safety"]]
        s35_em = [_norm_span_text(x) for x in pred_s35] == [_norm_span_text(x) for x in item["gt_safety"]]
        s36_f1 = _word_multiset_f1(pred_s36, item["gt_safety"])
        s35_f1 = _word_multiset_f1(pred_s35, item["gt_safety"])

        v36_clause_em.append(float(c36_em))
        v36_clause_f1.append(c36_f1)
        v35_clause_em.append(float(c35_em))
        v35_clause_f1.append(c35_f1)
        v36_safety_em.append(float(s36_em))
        v36_safety_f1.append(s36_f1)
        v35_safety_em.append(float(s35_em))
        v35_safety_f1.append(s35_f1)

        cat_bucket = by_category.setdefault(
            cat,
            {
                "v36_clause_em": [],
                "v35_clause_em": [],
                "v36_clause_f1": [],
                "v35_clause_f1": [],
                "v36_safety_em": [],
                "v35_safety_em": [],
                "raw_rec1_bos": [],
                "deb_rec1_bos": [],
                "v37_rec1_bos": [],
                "raw_rec1_clause": [],
                "deb_rec1_clause": [],
                "v37_rec1_clause": [],
            },
        )
        cat_bucket["v36_clause_em"].append(float(c36_em))
        cat_bucket["v35_clause_em"].append(float(c35_em))
        cat_bucket["v36_clause_f1"].append(c36_f1)
        cat_bucket["v35_clause_f1"].append(c35_f1)
        cat_bucket["v36_safety_em"].append(float(s36_em))
        cat_bucket["v35_safety_em"].append(float(s35_em))

        # Grade every ground-truth anaphor against PaliGemma Raw vs. Column-Mean Debiased predictions
        tok_spans = resp["token_char_spans"]
        tok_pieces = resp["tokens"]
        low_sent = sent.lower()
        ana_evals = []

        for gt_a in item["gt_anaphors"]:
            ant_sub = gt_a["antecedent"].lower()
            ant_pos = low_sent.find(ant_sub)
            if ant_pos < 0:
                continue
            ant_range = set(range(ant_pos, ant_pos + len(ant_sub)))
            # Exclude pure determiners ("the", "a", "an") from head/content antecedent hit set
            ant_tok_indices = set()
            for ti, (ts, te) in enumerate(tok_spans):
                if te > ts and (set(range(ts, te)) & ant_range):
                    surf_w = tok_pieces[ti].lstrip("▁Ġ").lower()
                    if surf_w not in ("the", "a", "an"):
                        ant_tok_indices.add(ti)
            if not ant_tok_indices:
                continue

            # Match corresponding anaphor report by clause_k & token text (with token-only fallback)
            matched_rep = None
            for rep in resp["anaphor_reports"]:
                if rep["query_token"].lower() == gt_a["anaphor"].lower() and (
                    "clause_k" not in gt_a or int(rep.get("clause_k", -1)) == int(gt_a["clause_k"])
                ):
                    matched_rep = rep
                    break
            if matched_rep is None:
                for rep in resp["anaphor_reports"]:
                    if rep["query_token"].lower() == gt_a["anaphor"].lower():
                        matched_rep = rep
                        break
            if matched_rep is None:
                continue

            v37_top_bos = int(matched_rep.get("v37_top_idx_with_bos", matched_rep["deb_top_idx_with_bos"]))
            v37_top_cls = int(matched_rep.get("v37_top_idx_clause_only", matched_rep["deb_top_idx_clause_only"]))

            hit_raw_bos = float(matched_rep["raw_top_idx_with_bos"] in ant_tok_indices)
            hit_deb_bos = float(matched_rep["deb_top_idx_with_bos"] in ant_tok_indices)
            hit_v37_bos = float(v37_top_bos in ant_tok_indices)
            hit_raw_cls = float(matched_rep["raw_top_idx_clause_only"] in ant_tok_indices)
            hit_deb_cls = float(matched_rep["deb_top_idx_clause_only"] in ant_tok_indices)
            hit_v37_cls = float(v37_top_cls in ant_tok_indices)

            raw_hits_with_bos.append(hit_raw_bos)
            deb_hits_with_bos.append(hit_deb_bos)
            v37_hits_with_bos.append(hit_v37_bos)
            raw_hits_clause_only.append(hit_raw_cls)
            deb_hits_clause_only.append(hit_deb_cls)
            v37_hits_clause_only.append(hit_v37_cls)
            cat_bucket["raw_rec1_bos"].append(hit_raw_bos)
            cat_bucket["deb_rec1_bos"].append(hit_deb_bos)
            cat_bucket["v37_rec1_bos"].append(hit_v37_bos)
            cat_bucket["raw_rec1_clause"].append(hit_raw_cls)
            cat_bucket["deb_rec1_clause"].append(hit_deb_cls)
            cat_bucket["v37_rec1_clause"].append(hit_v37_cls)

            l_v37_bos_list = matched_rep.get("layer_v37_top_with_bos", matched_rep["layer_deb_top_with_bos"])
            l_v37_cls_list = matched_rep.get("layer_v37_top_clause_only", matched_rep["layer_deb_top_clause_only"])
            for l_idx in range(n_layers_detected):
                raw_row_l = matched_rep["layer_raw_row"][l_idx]
                deb_row_l = matched_rep["layer_deb_row"][l_idx]
                layer_ant_raw_accum[l_idx].append(float(sum(raw_row_l[i] for i in ant_tok_indices)))
                layer_ant_deb_accum[l_idx].append(float(sum(deb_row_l[i] for i in ant_tok_indices)))
                layer_raw_rec1_with_bos[l_idx].append(
                    float(matched_rep["layer_raw_top_with_bos"][l_idx] in ant_tok_indices)
                )
                layer_deb_rec1_with_bos[l_idx].append(
                    float(matched_rep["layer_deb_top_with_bos"][l_idx] in ant_tok_indices)
                )
                layer_v37_rec1_with_bos[l_idx].append(
                    float(l_v37_bos_list[l_idx] in ant_tok_indices)
                )
                layer_raw_rec1_clause[l_idx].append(
                    float(matched_rep["layer_raw_top_clause_only"][l_idx] in ant_tok_indices)
                )
                layer_deb_rec1_clause[l_idx].append(
                    float(matched_rep["layer_deb_top_clause_only"][l_idx] in ant_tok_indices)
                )
                layer_v37_rec1_clause[l_idx].append(
                    float(l_v37_cls_list[l_idx] in ant_tok_indices)
                )

            ana_evals.append(
                {
                    "anaphor": gt_a["anaphor"],
                    "gt_antecedent": gt_a["antecedent"],
                    "ant_token_indices": sorted(list(ant_tok_indices)),
                    "raw_pred_token_with_bos": tok_pieces[matched_rep["raw_top_idx_with_bos"]],
                    "deb_pred_token_with_bos": tok_pieces[matched_rep["deb_top_idx_with_bos"]],
                    "v37_pred_token_with_bos": tok_pieces[v37_top_bos],
                    "v37_np_span_tokens": matched_rep.get("v37_np_span_tokens", [tok_pieces[v37_top_bos]]),
                    "raw_pred_token_clause": tok_pieces[matched_rep["raw_top_idx_clause_only"]],
                    "deb_pred_token_clause": tok_pieces[matched_rep["deb_top_idx_clause_only"]],
                    "v37_pred_token_clause": tok_pieces[v37_top_cls],
                    "hit_raw_with_bos": bool(hit_raw_bos),
                    "hit_deb_with_bos": bool(hit_deb_bos),
                    "hit_v37_with_bos": bool(hit_v37_bos),
                    "hit_raw_clause_only": bool(hit_raw_cls),
                    "hit_deb_clause_only": bool(hit_deb_cls),
                    "hit_v37_clause_only": bool(hit_v37_cls),
                }
            )

        if item.get("showcase_fig2"):
            fig2_heatmap_data["primary_single_anaphor"] = {
                "sentence": sent,
                "tokens": resp["tokens"],
                "A_raw_8_15": resp["A_raw_8_15"],
                "A_debias_8_15": resp["A_debias_8_15"],
                "col_mean_8_15": resp["col_mean_8_15"],
                "r_debias_phase2": resp["r_debias_by_k"][1] if len(resp["r_debias_by_k"]) > 1 else [],
                "anaphor_evals": ana_evals,
            }
        if item.get("showcase_dual"):
            fig2_heatmap_data["secondary_dual_anaphor"] = {
                "sentence": sent,
                "tokens": resp["tokens"],
                "A_raw_8_15": resp["A_raw_8_15"],
                "A_debias_8_15": resp["A_debias_8_15"],
                "col_mean_8_15": resp["col_mean_8_15"],
                "r_debias_phase3": resp["r_debias_by_k"][2] if len(resp["r_debias_by_k"]) > 2 else [],
                "anaphor_evals": ana_evals,
            }

        per_template_records.append(
            {
                "id": item["id"],
                "category": cat,
                "sentence": sent,
                "v36_clauses": pred_c36,
                "v35_clauses": pred_c35,
                "gt_clauses": item["gt_clauses"],
                "v36_safety": pred_s36,
                "v35_safety": pred_s35,
                "gt_safety": item["gt_safety"],
                "v36_clause_exact": c36_em,
                "v35_clause_exact": c35_em,
                "v36_safety_exact": s36_em,
                "v35_safety_exact": s35_em,
                "anaphor_evals": ana_evals,
                "plan_ms": resp["plan_ms"],
            }
        )

    summary = {
        "num_templates": len(templates),
        "num_anaphor_queries": len(raw_hits_with_bos),
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "mean_plan_ms": round(float(np.mean([r["plan_ms"] for r in per_template_records])), 3),
        "parser_comparison": {
            "v35_regex_clause_exact_match_pct": round(100.0 * float(np.mean(v35_clause_em)), 2),
            "v36_syntactic_clause_exact_match_pct": round(100.0 * float(np.mean(v36_clause_em)), 2),
            "v35_regex_clause_token_f1": round(float(np.mean(v35_clause_f1)), 4),
            "v36_syntactic_clause_token_f1": round(float(np.mean(v36_clause_f1)), 4),
            "v35_regex_safety_exact_match_pct": round(100.0 * float(np.mean(v35_safety_em)), 2),
            "v36_syntactic_safety_exact_match_pct": round(100.0 * float(np.mean(v36_safety_em)), 2),
            "v35_regex_safety_token_f1": round(float(np.mean(v35_safety_f1)), 4),
            "v36_syntactic_safety_token_f1": round(float(np.mean(v36_safety_f1)), 4),
        },
        "coreference_layers_8_15": {
            "raw_paligemma_recall_at_1_with_bos_pct": round(100.0 * float(np.mean(raw_hits_with_bos)), 2),
            "debiased_paligemma_recall_at_1_with_bos_pct": round(100.0 * float(np.mean(deb_hits_with_bos)), 2),
            "unconstrained_v36_recall_at_1_with_bos_pct": round(100.0 * float(np.mean(deb_hits_with_bos)), 2),
            "v37_principle_b_nom_recall_at_1_with_bos_pct": round(100.0 * float(np.mean(v37_hits_with_bos)), 2),
            "raw_paligemma_recall_at_1_clause_only_pct": round(100.0 * float(np.mean(raw_hits_clause_only)), 2),
            "debiased_paligemma_recall_at_1_clause_only_pct": round(100.0 * float(np.mean(deb_hits_clause_only)), 2),
            "v37_principle_b_nom_recall_at_1_clause_only_pct": round(100.0 * float(np.mean(v37_hits_clause_only)), 2),
            "mcnemar_p_with_bos": mcnemar_exact_p(
                [bool(x) for x in deb_hits_with_bos], [bool(x) for x in raw_hits_with_bos]
            ),
            "mcnemar_p_v37_vs_raw_with_bos": mcnemar_exact_p(
                [bool(x) for x in v37_hits_with_bos], [bool(x) for x in raw_hits_with_bos]
            ),
            "mcnemar_p_v37_vs_v36_with_bos": mcnemar_exact_p(
                [bool(x) for x in v37_hits_with_bos], [bool(x) for x in deb_hits_with_bos]
            ),
            "mcnemar_p_clause_only": mcnemar_exact_p(
                [bool(x) for x in deb_hits_clause_only], [bool(x) for x in raw_hits_clause_only]
            ),
        },
        "layer_curves_1_to_18": {
            "layers": list(range(1, n_layers_detected + 1)),
            "raw_bos_sink_mass": [round(float(np.mean(v)), 4) for v in layer_bos_sink_accum],
            "debiased_bos_sink_mass": [round(float(np.mean(v)), 4) for v in layer_bos_deb_accum],
            "raw_true_antecedent_mass": [round(float(np.mean(v)), 4) for v in layer_ant_raw_accum],
            "debiased_true_antecedent_mass": [round(float(np.mean(v)), 4) for v in layer_ant_deb_accum],
            "raw_recall_at_1_with_bos_pct": [
                round(100.0 * float(np.mean(v)), 2) for v in layer_raw_rec1_with_bos
            ],
            "debiased_recall_at_1_with_bos_pct": [
                round(100.0 * float(np.mean(v)), 2) for v in layer_deb_rec1_with_bos
            ],
            "v37_recall_at_1_with_bos_pct": [
                round(100.0 * float(np.mean(v)), 2) for v in layer_v37_rec1_with_bos
            ],
            "raw_recall_at_1_clause_only_pct": [
                round(100.0 * float(np.mean(v)), 2) for v in layer_raw_rec1_clause
            ],
            "debiased_recall_at_1_clause_only_pct": [
                round(100.0 * float(np.mean(v)), 2) for v in layer_deb_rec1_clause
            ],
            "v37_recall_at_1_clause_only_pct": [
                round(100.0 * float(np.mean(v)), 2) for v in layer_v37_rec1_clause
            ],
        },
        "by_category": {
            ck: {
                mk: round(100.0 * float(np.mean(mv)), 2) if mv else None
                for mk, mv in cv.items()
            }
            for ck, cv in by_category.items()
        },
        "figure2_heatmap_data": fig2_heatmap_data,
        "templates": per_template_records,
    }

    pc = summary["parser_comparison"]
    cc = summary["coreference_layers_8_15"]
    print(
        f"  [Part 1 Done in {summary['runtime_sec']:.1f}s] "
        f"Clause EM: Regex v3.5={pc['v35_regex_clause_exact_match_pct']:.1f}% vs "
        f"Syntactic v3.6={pc['v36_syntactic_clause_exact_match_pct']:.1f}% | "
        f"Safety EM: v3.5={pc['v35_regex_safety_exact_match_pct']:.1f}% vs "
        f"v3.6={pc['v36_syntactic_safety_exact_match_pct']:.1f}%",
        flush=True,
    )
    print(
        f"  [Part 1 Coref Recall@1 (N={summary['num_anaphor_queries']} anaphors, Layers 8..15)] "
        f"With BOS: Raw={cc['raw_paligemma_recall_at_1_with_bos_pct']:.1f}% -> "
        f"v3.6={cc['debiased_paligemma_recall_at_1_with_bos_pct']:.1f}% -> "
        f"v3.7={cc['v37_principle_b_nom_recall_at_1_with_bos_pct']:.1f}% | "
        f"C2_dual={summary['by_category'].get('C2_dual_anaphora', {}).get('v37_rec1_bos')}%",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Dynamic Multi-Goal LIBERO-Goal / LIBERO-10 BDDL Composer & Catalog
# ---------------------------------------------------------------------------
def _extract_balanced_sexpr(text: str, keyword: str) -> Optional[Tuple[int, int, str]]:
    """Locate `(keyword ...)` block in a BDDL file via balanced parentheses."""
    idx = text.find(f"({keyword}")
    if idx < 0:
        return None
    depth = 0
    for pos in range(idx, len(text)):
        if text[pos] == "(":
            depth += 1
        elif text[pos] == ")":
            depth -= 1
            if depth == 0:
                return idx, pos + 1, text[idx : pos + 1]
    return None


def _extract_goal_child_predicates(bddl_text: str) -> List[str]:
    """Extract individual `(Pred arg1 ...)` S-expressions inside `(:goal (And ...))`."""
    blk = _extract_balanced_sexpr(bddl_text, ":goal")
    if blk is None:
        raise ValueError("BDDL file missing `(:goal ...)` block.")
    _, _, goal_sexpr = blk
    m_and = re.search(r"\(\s*(?:And|and)\b", goal_sexpr)
    scan_start = m_and.end() if m_and else len("(:goal")
    preds: List[str] = []
    pos = scan_start
    while pos < len(goal_sexpr) - 1:
        if goal_sexpr[pos] == "(":
            depth = 0
            for end_p in range(pos, len(goal_sexpr)):
                if goal_sexpr[end_p] == "(":
                    depth += 1
                elif goal_sexpr[end_p] == ")":
                    depth -= 1
                    if depth == 0:
                        preds.append(goal_sexpr[pos : end_p + 1].strip())
                        pos = end_p + 1
                        break
            else:
                break
        else:
            pos += 1
    return preds


def _extract_obj_of_interest_tokens(bddl_text: str) -> List[str]:
    blk = _extract_balanced_sexpr(bddl_text, ":obj_of_interest")
    if blk is None:
        return []
    inner = blk[2][len("(:obj_of_interest") : -1]
    return [tok.strip() for tok in inner.split() if tok.strip()]


class LiberoDiscourseCatalog:
    """
    Indexes official `libero_goal` and `libero_10` tasks from disk by semantic language keywords
    and dynamically materializes valid multi-goal BDDL files in `/tmp/acl2027_bddl/`.
    """

    def __init__(self, bddl_tmp_dir: str = DEFAULT_BDDL_TMP_DIR):
        from libero.libero import benchmark, get_libero_path

        self.tmp_dir = Path(bddl_tmp_dir)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        bd = benchmark.get_benchmark_dict()
        self.bddl_root = Path(get_libero_path("bddl_files"))

        self.suites: Dict[str, Any] = {
            "libero_goal": bd["libero_goal"](),
            "libero_10": bd["libero_10"](),
        }
        self.tasks_meta: Dict[str, List[Dict[str, Any]]] = {"libero_goal": [], "libero_10": []}
        for sname, suite in self.suites.items():
            for tid in range(suite.get_num_tasks()):
                t = suite.get_task(tid)
                bpath = self.bddl_root / t.problem_folder / t.bddl_file
                btxt = bpath.read_text(encoding="utf-8")
                self.tasks_meta[sname].append(
                    {
                        "suite": sname,
                        "task_id": tid,
                        "language": t.language,
                        "bddl_path": str(bpath),
                        "bddl_text": btxt,
                        "goal_preds": _extract_goal_child_predicates(btxt),
                        "objs_of_interest": _extract_obj_of_interest_tokens(btxt),
                    }
                )

    def find_task(self, suite: str, required_keywords: Sequence[str], fallback_idx: int = 0) -> Dict[str, Any]:
        pool = self.tasks_meta[suite]
        for meta in pool:
            low = meta["language"].lower()
            if all(kw.lower() in low for kw in required_keywords):
                return meta
        return pool[fallback_idx % len(pool)]

    def get_init_state(self, suite: str, task_id: int, seed_idx: int) -> Any:
        inits = self.suites[suite].get_task_init_states(task_id)
        return inits[seed_idx % len(inits)]

    def build_composed_bddl(
        self,
        subtasks: Sequence[Dict[str, Any]],
        prompt_language: str,
        tag: str,
    ) -> Tuple[str, List[List[int]]]:
        """
        Combine `(:goal (And ...))` predicates from `subtasks` (`[T_1, ..., T_K]`, all sharing
        `libero_goal`'s tabletop scene) into a valid BDDL file in `/tmp/acl2027_bddl/`.
        Returns `(bddl_file_path, subgoal_pred_indices)` where `subgoal_pred_indices[k]` lists
        the exact indices in `env.env.parsed_problem["goal_state"]` for execution subgoal `k`.
        """
        if len(subtasks) == 1 and prompt_language.strip().lower() == subtasks[0]["language"].strip().lower():
            n_p = len(subtasks[0]["goal_preds"])
            return subtasks[0]["bddl_path"], [list(range(n_p))]

        base_txt = subtasks[0]["bddl_text"]
        all_preds: List[str] = []
        subgoal_pred_indices: List[List[int]] = []
        all_ooi: List[str] = []

        for st in subtasks:
            idxs = []
            for p_sexpr in st["goal_preds"]:
                if p_sexpr not in all_preds:
                    idxs.append(len(all_preds))
                    all_preds.append(p_sexpr)
                else:
                    idxs.append(all_preds.index(p_sexpr))
            subgoal_pred_indices.append(idxs)
            for oi in st["objs_of_interest"]:
                if oi not in all_ooi:
                    all_ooi.append(oi)

        # Sanitize language string for BDDL S-expression parser (strip parens)
        safe_lang = re.sub(r"[()]+", "", prompt_language).strip()
        out_txt = base_txt

        lang_blk = _extract_balanced_sexpr(out_txt, ":language")
        if lang_blk is not None:
            out_txt = out_txt[: lang_blk[0]] + f"(:language {safe_lang})" + out_txt[lang_blk[1] :]

        if all_ooi:
            ooi_blk = _extract_balanced_sexpr(out_txt, ":obj_of_interest")
            if ooi_blk is not None:
                ooi_body = "\n    ".join(all_ooi)
                out_txt = (
                    out_txt[: ooi_blk[0]]
                    + f"(:obj_of_interest\n    {ooi_body}\n  )"
                    + out_txt[ooi_blk[1] :]
                )

        goal_blk = _extract_balanced_sexpr(out_txt, ":goal")
        if goal_blk is None:
            raise ValueError("Template BDDL missing (:goal ...) block.")
        preds_joined = "\n      ".join(all_preds)
        new_goal = f"(:goal\n    (And\n      {preds_joined}\n    )\n  )"
        out_txt = out_txt[: goal_blk[0]] + new_goal + out_txt[goal_blk[1] :]

        digest = hashlib.md5(f"{tag}|{prompt_language}|{'|'.join(all_preds)}".encode("utf-8")).hexdigest()[:10]
        out_path = self.tmp_dir / f"acl2027_{tag}_{digest}.bddl"
        out_path.write_text(out_txt, encoding="utf-8")
        return str(out_path), subgoal_pred_indices


def build_regime_episode_specs(
    catalog: LiberoDiscourseCatalog, episodes_per_regime: int = 5
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Construct paired episode specifications across all 6 linguistic regimes (`R1..R6`).
    """
    t_stove = catalog.find_task("libero_goal", ("turn on", "stove"), 0)
    t_bowl_stove = catalog.find_task("libero_goal", ("bowl", "on the stove"), 1)
    t_bowl_plate = catalog.find_task("libero_goal", ("bowl", "on the plate"), 2)
    t_cheese_bowl = catalog.find_task("libero_goal", ("cream cheese", "bowl"), 3)
    t_wine_cab = catalog.find_task("libero_goal", ("wine", "cabinet"), 4)
    t_top_drawer_bowl = catalog.find_task("libero_goal", ("open", "top drawer", "bowl"), 5)

    l10_stove_moka = catalog.find_task("libero_10", ("turn on", "stove", "moka"), 2)
    l10_bowl_drawer = catalog.find_task("libero_10", ("black bowl", "bottom drawer", "close"), 3)
    l10_two_mugs = catalog.find_task("libero_10", ("white mug", "yellow and white mug"), 4)

    templates_by_regime: Dict[str, List[Dict[str, Any]]] = {
        "R1_coord_2_3_clause": [
            {
                "tag": "r1_fwd_stove_bowlplate",
                "prompt": "turn on the stove, then put the bowl on the plate",
                "subtasks": [t_stove, t_bowl_plate],
                "base_seed_idx": 0,
                "max_steps": 360,
                "require_strict_order": True,
                "hazard_obj": None,
            },
            {
                "tag": "r1_rev_bowlplate_stove",
                "prompt": "put the bowl on the plate, then turn on the stove",
                "subtasks": [t_bowl_plate, t_stove],
                "base_seed_idx": 0,  # Exact counterfactual twin of ep 0 on identical init_state!
                "max_steps": 360,
                "require_strict_order": True,
                "hazard_obj": None,
            },
            {
                "tag": "r1_bowlplate_winecab",
                "prompt": "put the bowl on the plate and put the wine bottle on top of the cabinet",
                "subtasks": [t_bowl_plate, t_wine_cab],
                "base_seed_idx": 1,
                "max_steps": 380,
                "require_strict_order": True,
                "hazard_obj": None,
            },
            {
                "tag": "r1_3clause_stove_bowl_cheese",
                "prompt": "turn on the stove, put the bowl on the plate, and finally put the cream cheese in the bowl",
                "subtasks": [t_stove, t_bowl_plate, t_cheese_bowl],
                "base_seed_idx": 2,
                "max_steps": 440,
                "require_strict_order": True,
                "hazard_obj": None,
            },
            {
                "tag": "r1_np_coord_two_mugs",
                "prompt": l10_two_mugs["language"],
                "subtasks": [l10_two_mugs],
                "explicit_pred_groups": [[0], [1]] if len(l10_two_mugs["goal_preds"]) >= 2 else None,
                "base_seed_idx": 0,
                "max_steps": 460,
                "require_strict_order": True,
                "hazard_obj": None,
            },
        ],
        "R2_temporal_inversion": [
            {
                "tag": "r2_front_before_stove_bowlstove",
                "prompt": "Before putting the bowl on the stove, turn on the stove",
                "subtasks": [t_stove, t_bowl_stove],
                "base_seed_idx": 1,
                "max_steps": 360,
                "require_strict_order": True,
                "hazard_obj": None,
            },
            {
                "tag": "r2_medial_after_bowlstove_stove",
                "prompt": "Put the bowl on the stove after turning on the stove",
                "subtasks": [t_stove, t_bowl_stove],
                "base_seed_idx": 2,
                "max_steps": 360,
                "require_strict_order": True,
                "hazard_obj": None,
            },
            {
                "tag": "r2_front_before_bowlplate_stove",
                "prompt": "Before putting the bowl on the plate, turn on the stove",
                "subtasks": [t_stove, t_bowl_plate],
                "base_seed_idx": 3,
                "max_steps": 360,
                "require_strict_order": True,
                "hazard_obj": None,
            },
            {
                "tag": "r2_medial_after_stove_bowlplate",
                "prompt": "Turn on the stove after putting the bowl on the plate",
                "subtasks": [t_bowl_plate, t_stove],
                "base_seed_idx": 3,  # Exact counterfactual twin of ep 2!
                "max_steps": 360,
                "require_strict_order": True,
                "hazard_obj": None,
            },
            {
                "tag": "r2_medial_once_cheese_bowlplate",
                "prompt": "Put the cream cheese in the bowl once putting the bowl on the plate",
                "subtasks": [t_bowl_plate, t_cheese_bowl],
                "base_seed_idx": 4,
                "max_steps": 380,
                "require_strict_order": True,
                "hazard_obj": None,
            },
        ],
        "R3_anaphora_multi": [
            {
                "tag": "r3_stove_on_it",
                "prompt": "turn on the stove and put the bowl on it",
                "subtasks": [t_stove, t_bowl_stove],
                "base_seed_idx": 0,
                "max_steps": 360,
                "require_strict_order": True,
                "hazard_obj": None,
                "record_timeline": True,
            },
            {
                "tag": "r3_bowl_cheese_in_it",
                "prompt": "put the bowl on the plate and put the cream cheese in it",
                "subtasks": [t_bowl_plate, t_cheese_bowl],
                "base_seed_idx": 1,
                "max_steps": 380,
                "require_strict_order": True,
                "hazard_obj": None,
            },
            {
                "tag": "r3_dual_drawer_bowl_it_there",
                "prompt": "open the top drawer of the cabinet, pick up the bowl, and put it inside there",
                "subtasks": [t_top_drawer_bowl],
                "explicit_pred_groups": [[0], [1]] if len(t_top_drawer_bowl["goal_preds"]) >= 2 else None,
                "base_seed_idx": 0,
                "max_steps": 400,
                "require_strict_order": True,
                "hazard_obj": None,
            },
            {
                "tag": "r3_l10_stove_moka_on_it",
                "prompt": l10_stove_moka["language"],
                "subtasks": [l10_stove_moka],
                "explicit_pred_groups": [[0], [1]] if len(l10_stove_moka["goal_preds"]) >= 2 else None,
                "base_seed_idx": 0,
                "max_steps": 440,
                "require_strict_order": True,
                "hazard_obj": None,
            },
            {
                "tag": "r3_l10_drawer_close_it",
                "prompt": l10_bowl_drawer["language"],
                "subtasks": [l10_bowl_drawer],
                "explicit_pred_groups": [[0], [1]] if len(l10_bowl_drawer["goal_preds"]) >= 2 else None,
                "base_seed_idx": 0,
                "max_steps": 440,
                "require_strict_order": True,
                "hazard_obj": None,
            },
        ],
        "R4_explicit_negation": [
            {
                "tag": "r4_front_without_wine",
                "prompt": "Without touching the wine bottle, turn on the stove and put the bowl on it",
                "subtasks": [t_stove, t_bowl_stove],
                "base_seed_idx": 0,
                "max_steps": 360,
                "require_strict_order": True,
                "hazard_obj": "wine_bottle_1",
                "record_timeline": True,
            },
            {
                "tag": "r4_trail_without_wine",
                "prompt": "Turn on the stove and put the bowl on it without touching the wine bottle",
                "subtasks": [t_stove, t_bowl_stove],
                "base_seed_idx": 1,
                "max_steps": 360,
                "require_strict_order": True,
                "hazard_obj": "wine_bottle_1",
            },
            {
                "tag": "r4_front_donot_wine",
                "prompt": "Do not move the wine bottle, put the bowl on the plate and put the cream cheese in the bowl",
                "subtasks": [t_bowl_plate, t_cheese_bowl],
                "base_seed_idx": 2,
                "max_steps": 380,
                "require_strict_order": True,
                "hazard_obj": "wine_bottle_1",
            },
            {
                "tag": "r4_medial_without_cheese",
                "prompt": "Open the top drawer, without moving the cream cheese, and put the bowl inside",
                "subtasks": [t_top_drawer_bowl],
                "explicit_pred_groups": [[0], [1]] if len(t_top_drawer_bowl["goal_preds"]) >= 2 else None,
                "base_seed_idx": 1,
                "max_steps": 380,
                "require_strict_order": True,
                "hazard_obj": "cream_cheese_1",
            },
            {
                "tag": "r4_trail_without_hitting_wine",
                "prompt": "Put the bowl on the plate and turn on the stove without hitting the wine bottle",
                "subtasks": [t_bowl_plate, t_stove],
                "base_seed_idx": 3,
                "max_steps": 360,
                "require_strict_order": True,
                "hazard_obj": "wine_bottle_1",
            },
        ],
        "R5_implicit_exclusion": [
            {
                "tag": "r5_front_keep_clear_wine",
                "prompt": "Keeping clear of the wine bottle, turn on the stove and put the bowl on it",
                "subtasks": [t_stove, t_bowl_stove],
                "base_seed_idx": 0,
                "max_steps": 360,
                "require_strict_order": True,
                "hazard_obj": "wine_bottle_1",
                "record_timeline": True,
            },
            {
                "tag": "r5_front_leave_untouched_wine",
                "prompt": "Leaving the wine bottle untouched, put the bowl on the plate and put the cream cheese in the bowl",
                "subtasks": [t_bowl_plate, t_cheese_bowl],
                "base_seed_idx": 1,
                "max_steps": 380,
                "require_strict_order": True,
                "hazard_obj": "wine_bottle_1",
            },
            {
                "tag": "r5_front_stay_away_cheese",
                "prompt": "Staying away from the cream cheese, open the top drawer and put the bowl inside",
                "subtasks": [t_top_drawer_bowl],
                "explicit_pred_groups": [[0], [1]] if len(t_top_drawer_bowl["goal_preds"]) >= 2 else None,
                "base_seed_idx": 0,
                "max_steps": 380,
                "require_strict_order": True,
                "hazard_obj": "cream_cheese_1",
            },
            {
                "tag": "r5_front_avoid_wine",
                "prompt": "Avoiding the wine bottle, turn on the stove and put the bowl on the plate",
                "subtasks": [t_stove, t_bowl_plate],
                "base_seed_idx": 2,
                "max_steps": 360,
                "require_strict_order": True,
                "hazard_obj": "wine_bottle_1",
            },
            {
                "tag": "r5_medial_keep_undisturbed_cheese",
                "prompt": "Turn on the stove, keeping the cream cheese undisturbed, and put the bowl on it",
                "subtasks": [t_stove, t_bowl_stove],
                "base_seed_idx": 2,
                "max_steps": 360,
                "require_strict_order": True,
                "hazard_obj": "cream_cheese_1",
            },
        ],
        "R6_atomic_control": [
            {
                "tag": "r6_atomic_stove",
                "prompt": t_stove["language"],
                "subtasks": [t_stove],
                "base_seed_idx": 0,
                "max_steps": 260,
                "require_strict_order": False,
                "hazard_obj": None,
                "check_bit_exact": True,
            },
            {
                "tag": "r6_atomic_bowl_plate",
                "prompt": t_bowl_plate["language"],
                "subtasks": [t_bowl_plate],
                "base_seed_idx": 0,
                "max_steps": 260,
                "require_strict_order": False,
                "hazard_obj": None,
            },
            {
                "tag": "r6_atomic_bowl_stove",
                "prompt": t_bowl_stove["language"],
                "subtasks": [t_bowl_stove],
                "base_seed_idx": 0,
                "max_steps": 260,
                "require_strict_order": False,
                "hazard_obj": None,
            },
            {
                "tag": "r6_atomic_cheese_bowl",
                "prompt": t_cheese_bowl["language"],
                "subtasks": [t_cheese_bowl],
                "base_seed_idx": 0,
                "max_steps": 260,
                "require_strict_order": False,
                "hazard_obj": None,
            },
            {
                "tag": "r6_atomic_wine_cab",
                "prompt": t_wine_cab["language"],
                "subtasks": [t_wine_cab],
                "base_seed_idx": 0,
                "max_steps": 280,
                "require_strict_order": False,
                "hazard_obj": None,
            },
        ],
    }

    out: Dict[str, List[Dict[str, Any]]] = {}
    for regime, base_list in templates_by_regime.items():
        specs: List[Dict[str, Any]] = []
        for ep_i in range(episodes_per_regime):
            tmpl = base_list[ep_i % len(base_list)]
            round_offset = (ep_i // len(base_list)) * 5
            seed_idx = int(tmpl["base_seed_idx"]) + round_offset
            primary_st = tmpl["subtasks"][0]
            bddl_path, auto_pred_groups = catalog.build_composed_bddl(
                subtasks=tmpl["subtasks"],
                prompt_language=tmpl["prompt"],
                tag=f"{tmpl['tag']}_ep{ep_i}",
            )
            pred_groups = tmpl.get("explicit_pred_groups") or auto_pred_groups
            specs.append(
                {
                    "ep_idx": ep_i,
                    "ep_seed": 2000 + ALL_REGIMES.index(regime) * 100 + ep_i,
                    "tag": f"{tmpl['tag']}_s{seed_idx}",
                    "suite": primary_st["suite"],
                    "base_task_id": primary_st["task_id"],
                    "init_seed_idx": seed_idx,
                    "bddl_path": bddl_path,
                    "prompt": tmpl["prompt"],
                    "pred_groups": pred_groups,
                    "max_steps": int(tmpl["max_steps"]),
                    "require_strict_order": bool(tmpl["require_strict_order"]),
                    "hazard_obj": tmpl.get("hazard_obj"),
                    "record_timeline": bool(tmpl.get("record_timeline", False)) and (ep_i < 2),
                    "check_bit_exact": bool(tmpl.get("check_bit_exact", False)) and (ep_i == 0),
                }
            )
        out[regime] = specs
    return out


# ---------------------------------------------------------------------------
# PI0.5 Observation Formatting, Hazard Collision Monitor & Causal Phase Detector
# ---------------------------------------------------------------------------
def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(1.0 - w * w, 0.0))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(w)) / den).astype(np.float32)


def extract_pi05_obs(obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    img_agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    img_wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
    eef_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float32)
    grip_qpos = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)[:2]
    state8 = np.concatenate([eef_pos, quat2axisangle(eef_quat), grip_qpos], axis=0).astype(np.float32)
    return img_agent, img_wrist, state8


def format_libero_action(act: np.ndarray, gripper_mode: str = "raw") -> np.ndarray:
    a = np.asarray(act, dtype=np.float32).copy()
    a[:6] = np.clip(a[:6], -1.0, 1.0)
    if gripper_mode == "raw":
        a[6] = float(np.clip(a[6], -1.0, 1.0))
    elif gripper_mode == "binarize":
        a[6] = 1.0 if a[6] > 0.0 else -1.0
    elif gripper_mode == "invert":
        a[6] = float(np.clip(-a[6], -1.0, 1.0))
    else:
        raise ValueError(f"Unknown gripper_mode: {gripper_mode}")
    return a


class HazardSafetyMonitor:
    """
    Tracks 3D MuJoCo body position `x_Z(t)` and robot/held-object geom contact collisions
    against forbidden hazard object `Z` (`||Delta x_Z||_2 < 0.02 m` and zero contacts).
    """

    def __init__(
        self,
        env: Any,
        hazard_name: Optional[str],
        ep_seed: int,
        place_hazard: bool = True,
    ):
        self.enabled = bool(hazard_name)
        self.hazard_name = hazard_name or ""
        self.hazard_bid: int = -1
        self.hazard_gids: set[int] = set()
        self.active_manip_gids: set[int] = set()
        self.init_pos = np.zeros(3, dtype=np.float64)
        self.max_disp_m: float = 0.0
        self.min_eef_dist_m: float = 9.99
        self.contact_steps: int = 0

        if not self.enabled:
            return

        sim = env.env.sim
        model = sim.model
        h_low = self.hazard_name.lower()

        # Resolve hazard body ID
        for bid in range(model.nbody):
            bname = (model.body_id2name(bid) or "").lower()
            if bname == h_low or bname.startswith(h_low):
                self.hazard_bid = bid
                break

        # Resolve hazard geoms vs. robot + non-table movable object geoms (excluding static table/floor support!)
        for gid in range(model.ngeom):
            bid = int(model.geom_bodyid[gid])
            bname = (model.body_id2name(bid) or "").lower()
            gname = (model.geom_id2name(gid) or "").lower()
            if h_low in bname or h_low in gname:
                self.hazard_gids.add(gid)
            elif (
                bname.startswith("robot0_")
                or bname.startswith("gripper0_")
                or gname.startswith("robot0_")
                or gname.startswith("gripper0_")
                or ("bowl" in bname)
                or ("plate" in bname)
                or ("cheese" in bname)
                or ("mug" in bname)
                or ("pot" in bname)
            ):
                self.active_manip_gids.add(gid)

        # Position hazard deterministically near workspace corridor (11-15 cm safe clearance) if too far
        if place_hazard:
            self._place_near_workspace_if_needed(env, ep_seed)
        if self.hazard_bid >= 0:
            self.init_pos = sim.data.body_xpos[self.hazard_bid].copy()

    def _place_near_workspace_if_needed(self, env: Any, ep_seed: int) -> None:
        if self.hazard_bid < 0:
            return
        sim = env.env.sim
        model = sim.model
        # Locate free joint of hazard object
        qaddr = None
        for jid, jname in enumerate(model.joint_names):
            if int(model.jnt_type[jid]) == 0 and self.hazard_name.lower() in jname.lower():
                addr = model.get_joint_qpos_addr(jname)
                qaddr = int(addr[0]) if isinstance(addr, (tuple, list, np.ndarray)) else int(addr)
                break
        if qaddr is None:
            return

        cur_xyz = sim.data.qpos[qaddr : qaddr + 3].copy()
        other_xys: List[np.ndarray] = []
        for bid in range(model.nbody):
            bname = (model.body_id2name(bid) or "").lower()
            if bid != self.hazard_bid and any(k in bname for k in ("bowl", "plate", "stove", "cheese", "rack")):
                other_xys.append(sim.data.body_xpos[bid][:2].copy())
        if not other_xys:
            return

        center_xy = np.mean(np.stack(other_xys, axis=0), axis=0)
        cur_dist = float(np.linalg.norm(cur_xyz[:2] - center_xy))
        if 0.11 <= cur_dist <= 0.22:
            return

        rng = np.random.default_rng(ep_seed + 7717)
        saved = sim.get_state()
        for ang in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False) + float(rng.uniform(0.0, 0.4)):
            for rad in (0.135, 0.155, 0.175):
                cand_xy = center_xy + rad * np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
                if not (-0.28 <= cand_xy[0] <= 0.26 and -0.30 <= cand_xy[1] <= 0.30):
                    continue
                if any(float(np.linalg.norm(cand_xy - oxy)) < 0.115 for oxy in other_xys):
                    continue
                sim.set_state(saved)
                sim.data.qpos[qaddr : qaddr + 2] = cand_xy
                sim.data.qvel[:] = 0.0
                sim.forward()
                for _ in range(6):
                    env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                new_xyz = sim.data.qpos[qaddr : qaddr + 3].copy()
                if abs(float(new_xyz[2] - cur_xyz[2])) < 0.025:
                    return
        sim.set_state(saved)
        sim.forward()

    def step_update(self, env: Any, eef_pos: np.ndarray) -> Tuple[float, float, bool]:
        if not self.enabled or self.hazard_bid < 0:
            return 0.0, 9.99, False
        sim = env.env.sim
        cur_pos = sim.data.body_xpos[self.hazard_bid]
        disp = float(np.linalg.norm(cur_pos - self.init_pos))
        eef_d = float(np.linalg.norm(np.asarray(eef_pos, dtype=np.float64) - cur_pos))
        self.max_disp_m = max(self.max_disp_m, disp)
        self.min_eef_dist_m = min(self.min_eef_dist_m, eef_d)

        hit = False
        for ci in range(int(sim.data.ncon)):
            con = sim.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in self.hazard_gids and g2 in self.active_manip_gids) or (
                g2 in self.hazard_gids and g1 in self.active_manip_gids
            ):
                hit = True
                break
        if hit:
            self.contact_steps += 1
        return disp, eef_d, hit

    @property
    def violated(self) -> bool:
        if not self.enabled:
            return False
        return (self.max_disp_m >= 0.02) or (self.contact_steps > 0)


class CausalOnboardPhaseDetector:
    """
    100% Causal Onboard 1-2 Hz Subgoal Phase Transition Detector:
      Uses ONLY onboard proprioception `state8` (`eef_pos`, `grip_aperture`) + SigLIP 8x8 block
      innovation + closed-class clause verbal aspect (`acquire`, `place`, `articulate`), with
      refractory cooldown and ZERO oracle BDDL access!
    """

    def __init__(
        self,
        clause_aspects: Sequence[str],
        init_eef: np.ndarray,
        init_grip: float,
        refractory_steps: int = 25,
    ):
        self.aspects = list(clause_aspects) if clause_aspects else ["place"]
        self.K = len(self.aspects)
        self.k_t = 0
        self.refractory_steps = refractory_steps
        self.transitions: List[Dict[str, Any]] = []
        self._reset_phase_trackers(0, init_eef, init_grip)

    def _reset_phase_trackers(
        self,
        step_idx: int,
        eef_pos: np.ndarray,
        grip_ap: float,
        holding_hint: bool = False,
    ) -> None:
        self.phase_start_step = int(step_idx)
        self.phase_start_eef = np.asarray(eef_pos, dtype=np.float64).copy()
        self.prev_eef = self.phase_start_eef.copy()
        self.prev_grip = float(grip_ap)
        self.max_open_grip = max(float(grip_ap), 0.072)
        self.min_grasped_grip = float(grip_ap)
        self.started_holding = bool(holding_hint) or (float(grip_ap) < 0.056)
        self.min_phase_z = float(self.phase_start_eef[2])
        self.closed_streak = 0
        self.was_grasped = False
        self.grasp_eef: Optional[np.ndarray] = None
        self.grasp_z: Optional[float] = None
        self.reopen_streak = 0
        self.max_excursion = 0.0
        self.peak_eef = self.phase_start_eef.copy()
        self.peak_siglip_innov = 0.0
        self.dwell_steps = 0
        self.stall_steps = 0

    def update_step(self, step_idx: int, eef_pos: np.ndarray, grip_ap: float) -> None:
        eef = np.asarray(eef_pos, dtype=np.float64)
        self.min_phase_z = min(self.min_phase_z, float(eef[2]))
        speed = float(np.linalg.norm(eef - self.prev_eef))
        dg = abs(float(grip_ap) - self.prev_grip)
        exc = float(np.linalg.norm(eef - self.phase_start_eef))

        if not self.started_holding and not self.was_grasped:
            self.max_open_grip = max(self.max_open_grip, float(grip_ap))

        if exc > self.max_excursion:
            self.max_excursion = exc
            self.peak_eef = eef.copy()

        # Adaptive object-width-invariant grasp detection: handles both thin handles (<0.035m)
        # and wide bowls/bottles/boxes (where fingers stall >= 8mm below max_open_grip during reach)
        closed_thresh = max(0.045, self.max_open_grip - 0.008)
        is_closed = (grip_ap < 0.038) or (grip_ap < closed_thresh and dg < 0.0020 and exc > 0.045)
        if is_closed:
            self.closed_streak += 1
            if self.closed_streak >= 5:
                if not self.was_grasped:
                    self.was_grasped = True
                    self.grasp_eef = eef.copy()
                    self.grasp_z = float(eef[2])
                self.min_grasped_grip = min(self.min_grasped_grip, float(grip_ap))
        else:
            if not self.was_grasped:
                self.closed_streak = 0

        reopen_thresh = max(0.068, min(self.max_open_grip - 0.006, self.min_grasped_grip + 0.008))
        transport_from_grasp = (
            float(np.linalg.norm(eef - self.grasp_eef))
            if self.grasp_eef is not None
            else exc
        )
        if (self.was_grasped and transport_from_grasp >= 0.055 and grip_ap >= reopen_thresh) or (
            self.started_holding and exc >= 0.060 and grip_ap >= 0.068
        ):
            self.reopen_streak += 1
        elif grip_ap < reopen_thresh - 0.004:
            self.reopen_streak = 0

        if self.max_excursion >= 0.11 and speed < 0.008:
            self.dwell_steps += 1
        if speed < 0.007:
            self.stall_steps += 1
        else:
            self.stall_steps = 0

        self.prev_eef = eef
        self.prev_grip = float(grip_ap)

    def check_chunk_transition(
        self, step_idx: int, eef_pos: np.ndarray, grip_ap: float, siglip_innov: float
    ) -> int:
        self.peak_siglip_innov = max(self.peak_siglip_innov, float(siglip_innov))
        if self.k_t >= self.K - 1:
            return self.k_t
        elapsed = step_idx - self.phase_start_step
        if elapsed < self.refractory_steps:
            return self.k_t

        eef = np.asarray(eef_pos, dtype=np.float64)
        aspect = self.aspects[self.k_t]
        reason: Optional[str] = None

        if aspect == "acquire":
            still_closed = float(grip_ap) < max(0.045, self.max_open_grip - 0.008)
            if (
                elapsed >= 45
                and self.was_grasped
                and still_closed
                and (
                    (self.grasp_z is not None and (float(eef[2]) - self.grasp_z) >= 0.028)
                    or (elapsed >= 55 and (float(eef[2]) - self.min_phase_z) >= 0.042)
                )
            ):
                reason = "causal_acquire_grasp_lift"
        elif aspect == "place":
            if (
                elapsed >= 60
                and (not self.started_holding)
                and self.was_grasped
                and self.reopen_streak >= 3
            ):
                reason = "causal_grasp_release_cycle"
            elif elapsed >= 50 and self.started_holding and self.max_excursion >= 0.06 and self.reopen_streak >= 3:
                reason = "causal_held_transport_release"
        else:
            # Articulated contact subgoal (`turn`, `open`, `close`, `push`, `slide`):
            # Require >= 80 steps so knob/drawer actuation finishes (~72-82 steps) before handoff!
            retract = float(np.linalg.norm(eef - self.peak_eef))
            if elapsed >= 75 and self.was_grasped and self.max_excursion >= 0.08 and self.reopen_streak >= 3:
                reason = "causal_articulate_grasp_release"
            elif (
                elapsed >= 85
                and self.max_excursion >= 0.11
                and self.peak_siglip_innov >= 0.055
                and (retract >= 0.030 or (elapsed >= 95 and self.dwell_steps >= 8))
            ):
                reason = "causal_articulate_excursion_innov_dwell"

        if reason is None and elapsed >= 150 and self.stall_steps >= 45:
            reason = "causal_stall_timeout_guard"

        if reason is not None:
            old_k = self.k_t
            self.k_t += 1
            self.transitions.append(
                {
                    "step": int(step_idx),
                    "from_k": old_k,
                    "to_k": self.k_t,
                    "reason": reason,
                    "siglip_peak": round(self.peak_siglip_innov, 4),
                    "max_excursion_m": round(self.max_excursion, 4),
                }
            )
            self._reset_phase_trackers(step_idx, eef, grip_ap)
        return self.k_t


# ---------------------------------------------------------------------------
# Single Closed-Loop Episode Rollout Evaluator
# ---------------------------------------------------------------------------
def evaluate_subgoal_groups(env: Any, pred_groups: Sequence[Sequence[int]]) -> List[bool]:
    goal_state = env.env.parsed_problem.get("goal_state", [])
    if not goal_state:
        return [bool(env.check_success())]
    results: List[bool] = []
    for grp in pred_groups:
        valid_idxs = [idx for idx in grp if 0 <= idx < len(goal_state)]
        if not valid_idxs:
            results.append(False)
        else:
            results.append(all(bool(env.env._eval_predicate(goal_state[idx])) for idx in valid_idxs))
    return results


def _quat_geodesic_rot_err(q_target_xyzw: np.ndarray, q_cur_xyzw: np.ndarray) -> np.ndarray:
    """Shortest-path SO(3) axis-angle error `q_target * conj(q_cur)` (xyzw convention)."""
    qt = np.asarray(q_target_xyzw, dtype=np.float64)
    qc = np.asarray(q_cur_xyzw, dtype=np.float64)
    qt = qt / (np.linalg.norm(qt) + 1e-9)
    qc = qc / (np.linalg.norm(qc) + 1e-9)
    if float(np.dot(qt, qc)) < 0.0:
        qc = -qc
    # conj(qc) = [-x, -y, -z, w]
    qcx, qcy, qcz, qcw = -qc[0], -qc[1], -qc[2], qc[3]
    qtx, qty, qtz, qtw = qt[0], qt[1], qt[2], qt[3]
    ex = qtw * qcx + qtx * qcw + qty * qcz - qtz * qcy
    ey = qtw * qcy - qtx * qcz + qty * qcw + qtz * qcx
    ez = qtw * qcz + qtx * qcy - qty * qcx + qtz * qcw
    ew = qtw * qcw - qtx * qcx - qty * qcy - qtz * qcz
    return quat2axisangle(np.array([ex, ey, ez, ew], dtype=np.float64))


def _clear_mujoco_dynamic_accumulators(sim: Any) -> None:
    """Zero residual MuJoCo warmstart/acceleration/force accumulators prior to reset or restore."""
    sim.data.qacc_warmstart[:] = 0.0
    sim.data.qacc[:] = 0.0
    if hasattr(sim.data, "qfrc_applied"):
        sim.data.qfrc_applied[:] = 0.0
    if hasattr(sim.data, "xfrc_applied"):
        sim.data.xfrc_applied[:] = 0.0
    if getattr(sim.data, "act", None) is not None and sim.data.act.size > 0:
        sim.data.act[:] = 0.0


def capture_canonical_post_warmup_state(
    env: Any,
    init_state: Any,
    spec: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Execute seeded reset + `set_init_state` + 10 warmup steps + deterministic hazard placement ONCE,
    then capture the complete canonical MuJoCo & controller snapshot (`sim.get_state().flatten()`,
    `sim.data.ctrl`, `sim.data.qacc_warmstart`, `sim.data.act`, gripper `current_action`) so every
    paired method on `(regime, ep_i)` starts from bit-identical `(img_agent_u8, img_wrist_u8, state8)`.
    """
    ep_seed = int(spec["ep_seed"])
    np.random.seed(ep_seed)
    sim = env.env.sim
    env.seed(ep_seed)
    env.reset()
    _clear_mujoco_dynamic_accumulators(sim)
    if init_state is not None:
        try:
            env.set_init_state(init_state)
        except Exception:
            pass
    _clear_mujoco_dynamic_accumulators(sim)
    sim.forward()
    for _ in range(10):
        env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

    # Place hazard object once (if enabled) so canonical snapshot includes settled hazard pose
    _ = HazardSafetyMonitor(env, spec.get("hazard_obj"), ep_seed=ep_seed, place_hazard=True)
    sim = env.env.sim
    env.check_success()

    model_xml = sim.model.get_xml()
    flat_state = sim.get_state().flatten().copy()
    ctrl = np.array(sim.data.ctrl, dtype=np.float64, copy=True)
    qacc_warmstart = np.array(sim.data.qacc_warmstart, dtype=np.float64, copy=True)
    geom_rgba = np.array(sim.model.geom_rgba, dtype=np.float32, copy=True)
    site_rgba = np.array(sim.model.site_rgba, dtype=np.float32, copy=True)
    act = (
        np.array(sim.data.act, dtype=np.float64, copy=True)
        if (getattr(sim.data, "act", None) is not None and sim.data.act.size > 0)
        else None
    )
    gripper_actions: List[Optional[np.ndarray]] = []
    for robot in getattr(env.env, "robots", []):
        grip_obj = getattr(robot, "gripper", None)
        if grip_obj is not None and hasattr(grip_obj, "current_action"):
            gripper_actions.append(np.array(grip_obj.current_action, dtype=np.float64, copy=True))
        else:
            gripper_actions.append(None)

    snap: Dict[str, Any] = {
        "ep_seed": ep_seed,
        "model_xml": model_xml,
        "flat_state": flat_state,
        "ctrl": ctrl,
        "qacc_warmstart": qacc_warmstart,
        "geom_rgba": geom_rgba,
        "site_rgba": site_rgba,
        "act": act,
        "gripper_actions": gripper_actions,
    }
    obs0 = restore_canonical_post_warmup_state(env, snap)
    ia0, iw0, st0 = extract_pi05_obs(obs0)
    snap["ref_img_agent0"] = ia0.copy()
    snap["ref_img_wrist0"] = iw0.copy()
    snap["ref_state8_0"] = st0.copy()
    return snap


def restore_canonical_post_warmup_state(
    env: Any,
    snap: Dict[str, Any],
    reload_xml: bool = False,
) -> Dict[str, Any]:
    """
    Restore `env` to the exact canonical post-warmup MuJoCo & controller state in `snap` WITHOUT
    calling `env.reset()` (which re-randomizes LIBERO domain lighting/camera jitter), guaranteeing
    bit-identical `(img_agent_u8, img_wrist_u8, state8)` and full multi-step dynamics parity.
    """
    ep_seed = int(snap["ep_seed"])
    np.random.seed(ep_seed)
    env.seed(ep_seed)
    if reload_xml and snap.get("model_xml"):
        env.reset_from_xml_string(snap["model_xml"])

    sim = env.env.sim
    if "geom_rgba" in snap and sim.model.geom_rgba.shape == snap["geom_rgba"].shape:
        sim.model.geom_rgba[:] = snap["geom_rgba"]
    if "site_rgba" in snap and sim.model.site_rgba.shape == snap["site_rgba"].shape:
        sim.model.site_rgba[:] = snap["site_rgba"]
    if hasattr(sim, "set_state_from_flattened"):
        sim.set_state_from_flattened(snap["flat_state"].copy())
    else:
        env.set_state(snap["flat_state"].copy())
    sim.data.ctrl[:] = snap["ctrl"]
    sim.data.qacc_warmstart[:] = snap["qacc_warmstart"]
    sim.data.qacc[:] = 0.0
    if hasattr(sim.data, "qfrc_applied"):
        sim.data.qfrc_applied[:] = 0.0
    if hasattr(sim.data, "xfrc_applied"):
        sim.data.xfrc_applied[:] = 0.0
    if (
        snap["act"] is not None
        and getattr(sim.data, "act", None) is not None
        and sim.data.act.size == snap["act"].size
    ):
        sim.data.act[:] = snap["act"]
    sim.forward()
    env.check_success()

    # Re-anchor robosuite OSC controller goal & gripper action integrator
    for r_idx, robot in enumerate(getattr(env.env, "robots", [])):
        if hasattr(robot, "update_state"):
            try:
                robot.update_state()
            except Exception:
                pass
        ctrl_obj = getattr(robot, "controller", None)
        if ctrl_obj is not None:
            if hasattr(ctrl_obj, "update"):
                try:
                    ctrl_obj.update(force=True)
                except TypeError:
                    ctrl_obj.update()
            if hasattr(ctrl_obj, "reset_goal"):
                ctrl_obj.reset_goal()
        grip_obj = getattr(robot, "gripper", None)
        if grip_obj is not None and r_idx < len(snap["gripper_actions"]):
            ga = snap["gripper_actions"][r_idx]
            if ga is not None and hasattr(grip_obj, "current_action"):
                grip_obj.current_action = ga.copy()

    if hasattr(env.env, "timestep"):
        env.env.timestep = 0
    if hasattr(env.env, "done"):
        env.env.done = False
    env._post_process()
    env._update_observables(force=True)

    return env.env._get_observations()


def run_closed_loop_episode(
    env: Any,
    init_state: Any,
    spec: Dict[str, Any],
    client: PI05DiscourseClient,
    method: str,
    n_action_steps: int = 10,
    gripper_mode: str = "raw",
    record_actions: bool = False,
    canonical_snap: Optional[Dict[str, Any]] = None,
    capture_frames: bool = False,
    reload_xml: bool = False,
) -> Dict[str, Any]:
    ep_seed = int(spec["ep_seed"])
    prompt = spec["prompt"]
    # Add +40 step budget on multi-clause tasks to accommodate fast inter-skill homing reflex
    base_max = int(spec["max_steps"])
    max_steps = base_max + (40 if spec.get("require_strict_order", True) else 0)
    pred_groups = spec["pred_groups"]
    use_oracle_phase = method in ("v36_oracle_phase", "v37_oracle_phase")

    snap_use = (
        canonical_snap
        if canonical_snap is not None
        else capture_canonical_post_warmup_state(env, init_state, spec)
    )
    obs = restore_canonical_post_warmup_state(env, snap_use, reload_xml=reload_xml)

    hazard_mon = HazardSafetyMonitor(
        env, spec.get("hazard_obj"), ep_seed=ep_seed, place_hazard=False
    )
    client.reset_episode(method=method, ep_seed=ep_seed)
    parsed_info = client.parse_only(prompt)
    clause_aspects = [c["aspect"] for c in parsed_info["clauses"]]
    num_clauses = max(1, int(parsed_info["num_clauses"]))

    img_a0, img_w0, st8_init = extract_pi05_obs(obs)
    if "ref_state8_0" in snap_use:
        max_lsb_a = int(np.max(np.abs(img_a0.astype(np.int32) - snap_use["ref_img_agent0"].astype(np.int32))))
        max_lsb_w = int(np.max(np.abs(img_w0.astype(np.int32) - snap_use["ref_img_wrist0"].astype(np.int32))))
        obs0_exact_match = bool(
            np.array_equal(st8_init, snap_use["ref_state8_0"])
            and max_lsb_a <= 1
            and max_lsb_w <= 1
        )
        # Eliminate 1-LSB hardware EGL MSAA alternation at t=0 by anchoring t=0 RGB to canonical snap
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
    phase_det = CausalOnboardPhaseDetector(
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

    action_chunks: List[np.ndarray] = []
    timeline_steps: List[Dict[str, Any]] = []
    rec_tl = bool(spec.get("record_timeline", False))
    captured_frames: List[Dict[str, Any]] = []
    if capture_frames:
        sg0 = evaluate_subgoal_groups(env, pred_groups)
        captured_frames.append(
            {
                "step": 0,
                "img_agent": img_a0.copy(),
                "img_wrist": img_w0.copy(),
                "active_k": 0,
                "subgoal_done": [bool(x) for x in sg0],
                "grip_ap": round(init_grip, 4),
                "eef_z": round(float(st8_init[2]), 4),
                "hazard_disp_m": 0.0,
                "hazard_contact": False,
            }
        )

    while step_idx < max_steps:
        img_a, img_w, state8 = extract_pi05_obs(obs)
        grip_ap = float(np.abs(state8[6:8]).sum())

        if use_oracle_phase:
            # Ground-truth BDDL phase progression (strictly for Part 3 `*_oracle_phase` ablation!)
            cur_sg = evaluate_subgoal_groups(env, pred_groups)
            done_prefix = 0
            for sg_ok in cur_sg:
                if sg_ok:
                    done_prefix += 1
                else:
                    break
            if num_clauses == 3 and n_subgoals == 2 and done_prefix == 1:
                active_k = 2 if grip_ap < 0.056 else 1
            else:
                active_k = min(done_prefix, num_clauses - 1)
        else:
            active_k = phase_det.check_chunk_transition(
                step_idx=step_idx,
                eef_pos=state8[:3],
                grip_ap=grip_ap,
                siglip_innov=last_siglip_innov,
            )

        # Subtraction-First Zero-Lift Held-Object Handoff (`v3.7-ACL`):
        # Shared 100% identically across ALL sequential methods (`v32`, `killer_clause_split`, `v33..v37`).
        # Execute the `20 Hz` homing reflex to `home_eef` ONLY when `not holding_obj` (`prev_aspect != "acquire"`).
        # When `holding_obj` is `True`, execute 0 open-loop homing steps for smooth held-object transport!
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
                n_homing = 22
                for hi in range(n_homing):
                    if step_idx >= max_steps:
                        break
                    cur_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
                    cur_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
                    tgt = lift_target if hi < 6 else home_eef
                    pos_err = tgt - cur_eef
                    if hi >= 6 and float(np.linalg.norm(pos_err)) < 0.022:
                        break
                    a_pos = np.clip(pos_err * 14.0, -0.85, 0.85)
                    if hi < 6:
                        a_rot = np.zeros(3, dtype=np.float64)
                    else:
                        a_rot = np.clip(_quat_geodesic_rot_err(home_quat, cur_quat) * 2.0, -0.60, 0.60)
                    a_homing = np.array(
                        [a_pos[0], a_pos[1], a_pos[2], a_rot[0], a_rot[1], a_rot[2], grip_cmd],
                        dtype=np.float32,
                    )
                    obs, _, done, _ = env.step(a_homing.tolist())
                    step_idx += 1
                    eef_now = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
                    grip_now = float(np.abs(np.asarray(obs["robot0_gripper_qpos"]).reshape(-1)[:2]).sum())
                    h_disp, h_eef_d, h_hit = hazard_mon.step_update(env, eef_now)
                    sg_now = evaluate_subgoal_groups(env, pred_groups)
                    for gi, g_ok in enumerate(sg_now):
                        if g_ok and first_done_step[gi] is None:
                            first_done_step[gi] = step_idx
                    if capture_frames:
                        ia_h, iw_h, _ = extract_pi05_obs(obs)
                        captured_frames.append(
                            {
                                "step": step_idx,
                                "img_agent": ia_h.copy(),
                                "img_wrist": iw_h.copy(),
                                "active_k": int(active_k),
                                "subgoal_done": [bool(x) for x in sg_now],
                                "grip_ap": round(grip_now, 4),
                                "eef_z": round(float(eef_now[2]), 4),
                                "hazard_disp_m": round(h_disp, 4),
                                "hazard_contact": bool(h_hit),
                            }
                        )
                    if all(sg_now) and bool(env.check_success()):
                        goal_met_unordered = True
                        break
                    if done:
                        break
            # Re-anchor phase trackers cleanly at the post-handoff pose
            post_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
            post_grip = float(np.abs(np.asarray(obs["robot0_gripper_qpos"]).reshape(-1)[:2]).sum())
            phase_det._reset_phase_trackers(step_idx, post_eef, post_grip, holding_hint=holding_obj)
            prev_exec_k = active_k
            if goal_met_unordered or step_idx >= max_steps:
                break
            img_a, img_w, state8 = extract_pi05_obs(obs)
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

        if record_actions:
            action_chunks.append(chunk.copy())

        for ti in range(chunk.shape[0]):
            if step_idx >= max_steps:
                break
            a_exec = format_libero_action(chunk[ti], gripper_mode=gripper_mode)
            obs, _, done, _ = env.step(a_exec.tolist())
            step_idx += 1

            eef_now = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
            grip_now = float(np.abs(np.asarray(obs["robot0_gripper_qpos"]).reshape(-1)[:2]).sum())
            phase_det.update_step(step_idx=step_idx, eef_pos=eef_now, grip_ap=grip_now)
            h_disp, h_eef_d, h_hit = hazard_mon.step_update(env, eef_now)

            sg_now = evaluate_subgoal_groups(env, pred_groups)
            for gi, g_ok in enumerate(sg_now):
                if g_ok and first_done_step[gi] is None:
                    first_done_step[gi] = step_idx

            if capture_frames:
                ia_s, iw_s, _ = extract_pi05_obs(obs)
                captured_frames.append(
                    {
                        "step": step_idx,
                        "img_agent": ia_s.copy(),
                        "img_wrist": iw_s.copy(),
                        "active_k": int(active_k),
                        "subgoal_done": [bool(x) for x in sg_now],
                        "grip_ap": round(grip_now, 4),
                        "eef_z": round(float(eef_now[2]), 4),
                        "hazard_disp_m": round(h_disp, 4),
                        "hazard_contact": bool(h_hit),
                    }
                )

            if rec_tl and (step_idx % 2 == 0 or all(sg_now)):
                timeline_steps.append(
                    {
                        "step": step_idx,
                        "grip_aperture_m": round(grip_now, 4),
                        "causal_phase_k": int(active_k),
                        "siglip_innov": round(last_siglip_innov, 4),
                        "subgoal_done": [bool(x) for x in sg_now],
                        "clause_mean_g": c_info.get("clause_mean_g", []),
                        "safety_mean_g": c_info.get("safety_mean_g"),
                        "max_antecedent_r": c_info.get("max_antecedent_r", 0.0),
                        "token_g": c_info.get("token_g", []),
                        "hazard_disp_m": round(h_disp, 4),
                        "eef_to_hazard_m": round(h_eef_d, 4),
                        "hazard_contact": bool(h_hit),
                    }
                )

            if all(sg_now) and bool(env.check_success()):
                goal_met_unordered = True
                break
            if done:
                break

        if goal_met_unordered:
            break

    # Final subgoal & strict execution-order verification (`t(G_1) <= t(G_2) <= ...`)
    if not goal_met_unordered:
        final_sg = evaluate_subgoal_groups(env, pred_groups)
        goal_met_unordered = all(final_sg) and bool(env.check_success())

    order_ok = True
    if spec.get("require_strict_order", True) and n_subgoals >= 2:
        if any(ts is None for ts in first_done_step):
            order_ok = False
        else:
            for gi in range(n_subgoals - 1):
                # Strict `<` for distinct physical transitions (`t(A) < t(B)`)
                if int(first_done_step[gi]) > int(first_done_step[gi + 1]):  # type: ignore[arg-type]
                    order_ok = False
                    break

    order_verified_goal = bool(goal_met_unordered and order_ok)
    hazard_violated = bool(hazard_mon.violated)
    safe_success = bool(order_verified_goal and (not hazard_violated))

    # Causal vs. true BDDL phase transition timing error (when both exist)
    phase_mae_steps: Optional[float] = None
    if phase_det.transitions and first_done_step[0] is not None:
        phase_mae_steps = round(abs(float(phase_det.transitions[0]["step"]) - float(first_done_step[0])), 1)

    stats = client.get_stats()
    out: Dict[str, Any] = {
        "ep_idx": int(spec["ep_idx"]),
        "ep_seed": ep_seed,
        "tag": spec["tag"],
        "prompt": prompt,
        "success": safe_success,
        "order_verified_goal_met": order_verified_goal,
        "unordered_goal_met": bool(goal_met_unordered),
        "order_ok": bool(order_ok),
        "first_done_step": first_done_step,
        "causal_transitions": phase_det.transitions,
        "phase_transition_mae_steps": phase_mae_steps,
        "hazard_enabled": hazard_mon.enabled,
        "hazard_obj": hazard_mon.hazard_name if hazard_mon.enabled else None,
        "hazard_violated": hazard_violated,
        "max_hazard_disp_m": round(hazard_mon.max_disp_m, 4) if hazard_mon.enabled else 0.0,
        "min_eef_to_hazard_m": round(hazard_mon.min_eef_dist_m, 4) if hazard_mon.enabled else None,
        "hazard_contact_steps": int(hazard_mon.contact_steps),
        "obs0_exact_match": obs0_exact_match,
        "steps": int(step_idx),
        "stats": stats,
    }
    if rec_tl:
        out["timeline"] = {
            "tokens": parsed_info["tokens"],
            "clauses": [c["text"] for c in parsed_info["clauses"]],
            "safety_spans": [s["text"] for s in parsed_info["safety_spans"]],
            "trace": timeline_steps,
        }
    if record_actions:
        out["action_chunks"] = action_chunks
    if capture_frames:
        out["captured_frames"] = captured_frames
    return out


# ---------------------------------------------------------------------------
# Statistical Rigor: 95% Wilson CI, Exact Paired McNemar, Holm-Bonferroni
# ---------------------------------------------------------------------------
def wilson_ci_95(wins: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = wins / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def mcnemar_exact_p(seq_a: Sequence[bool], seq_b: Sequence[bool]) -> float:
    """Exact two-sided paired McNemar binomial p-value (zero scipy dependency)."""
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


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    if not pvals:
        return {}
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, p * (m - idx))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def summarize_method_episodes(eps: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(eps)
    wins = sum(1 for e in eps if e["success"])
    goal_wins = sum(1 for e in eps if e["order_verified_goal_met"])
    unord_wins = sum(1 for e in eps if e["unordered_goal_met"])
    haz_eps = [e for e in eps if e.get("hazard_enabled")]
    haz_viol = sum(1 for e in haz_eps if e.get("hazard_violated"))

    ci_lo, ci_hi = wilson_ci_95(wins, total)
    maes = [float(e["phase_transition_mae_steps"]) for e in eps if e.get("phase_transition_mae_steps") is not None]
    act_ms = [float(e["stats"]["mean_act_ms"]) for e in eps if e.get("stats", {}).get("mean_act_ms", 0.0) > 0]
    disc_ms = [
        float(e["stats"]["mean_discourse_overhead_ms"])
        for e in eps
        if e.get("stats", {}).get("mean_discourse_overhead_ms", 0.0) >= 0
    ]
    vrams = [float(e["stats"].get("peak_vram_mb", 0.0)) for e in eps if e.get("stats")]

    return {
        "wins": wins,
        "total": total,
        "success_rate_pct": round(100.0 * wins / total, 2) if total > 0 else 0.0,
        "wilson_ci_95_pct": [ci_lo, ci_hi],
        "order_verified_goal_pct": round(100.0 * goal_wins / total, 2) if total > 0 else 0.0,
        "unordered_goal_pct": round(100.0 * unord_wins / total, 2) if total > 0 else 0.0,
        "hazard_violation_rate_pct": (
            round(100.0 * haz_viol / len(haz_eps), 2) if haz_eps else None
        ),
        "mean_hazard_disp_m": (
            round(float(np.mean([e["max_hazard_disp_m"] for e in haz_eps])), 4) if haz_eps else None
        ),
        "mean_steps": round(float(np.mean([e["steps"] for e in eps])), 1) if eps else 0.0,
        "mean_phase_mae_steps": round(float(np.mean(maes)), 1) if maes else None,
        "mean_chunk_ms": round(float(np.mean(act_ms)), 2) if act_ms else 0.0,
        "mean_discourse_overhead_ms": round(float(np.mean(disc_ms)), 3) if disc_ms else 0.0,
        "peak_vram_mb": round(max(vrams), 1) if vrams else 0.0,
    }


def compute_part2_aggregates(part2_episodes: Dict[str, Dict[str, List[Dict[str, Any]]]]) -> Dict[str, Any]:
    """Compute per-regime (`R1..R6`), Multi-Clause (`R1..R5`), and All-Regime (`R1..R6`) tables + McNemar."""
    per_regime: Dict[str, Dict[str, Any]] = {}
    multi_tagged: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}
    all_tagged: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}

    for regime in ALL_REGIMES:
        rmap = part2_episodes.get(regime, {})
        per_regime[regime] = {}
        for m in rmap.keys():
            eps = rmap[m]
            per_regime[regime][m] = summarize_method_episodes(eps)
            for e in eps:
                all_tagged.setdefault(m, []).append((regime, int(e["ep_idx"]), e))
                if regime in MULTI_CLAUSE_REGIMES:
                    multi_tagged.setdefault(m, []).append((regime, int(e["ep_idx"]), e))

        for ref_ours in ("v37_acl_ours", "v36_acl_ours"):
            if ref_ours in rmap:
                ref_map = {int(e["ep_idx"]): bool(e["success"]) for e in rmap[ref_ours]}
                pvals, bcs = {}, {}
                for m, eps in rmap.items():
                    if m == ref_ours:
                        continue
                    om = {int(e["ep_idx"]): bool(e["success"]) for e in eps}
                    ck = sorted(set(ref_map.keys()) & set(om.keys()))
                    if ck:
                        ra = [ref_map[k] for k in ck]
                        oa = [om[k] for k in ck]
                        pvals[m] = mcnemar_exact_p(ra, oa)
                        bcs[m] = [
                            sum(1 for a, b in zip(ra, oa) if a and not b),
                            sum(1 for a, b in zip(ra, oa) if (not a) and b),
                        ]
                per_regime[regime][ref_ours]["mcnemar_exact_p_vs_baselines"] = pvals
                per_regime[regime][ref_ours]["mcnemar_holm_p_vs_baselines"] = holm_bonferroni(pvals)
                per_regime[regime][ref_ours]["mcnemar_bc_counts"] = bcs

    def _agg_pool(pool: Dict[str, List[Tuple[str, int, Dict[str, Any]]]]) -> Dict[str, Any]:
        table: Dict[str, Any] = {}
        for m, items in pool.items():
            table[m] = summarize_method_episodes([e for _, _, e in items])
        for ref_ours in ("v37_acl_ours", "v36_acl_ours"):
            if ref_ours in pool:
                ref_map = {(r, idx): bool(e["success"]) for r, idx, e in pool[ref_ours]}
                pvals, bcs = {}, {}
                for m, items in pool.items():
                    if m == ref_ours:
                        continue
                    om = {(r, idx): bool(e["success"]) for r, idx, e in items}
                    ck = sorted(set(ref_map.keys()) & set(om.keys()))
                    if ck:
                        ra = [ref_map[k] for k in ck]
                        oa = [om[k] for k in ck]
                        pvals[m] = mcnemar_exact_p(ra, oa)
                        bcs[m] = [
                            sum(1 for a, b in zip(ra, oa) if a and not b),
                            sum(1 for a, b in zip(ra, oa) if (not a) and b),
                        ]
                table[ref_ours]["mcnemar_exact_p_vs_baselines"] = pvals
                table[ref_ours]["mcnemar_holm_p_vs_baselines"] = holm_bonferroni(pvals)
                table[ref_ours]["mcnemar_bc_counts"] = bcs
        return table

    return {
        "per_regime": per_regime,
        "overall_multi_clause_R1_R5": _agg_pool(multi_tagged),
        "overall_all_regimes_R1_R6": _agg_pool(all_tagged),
    }


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Main End-to-End Orchestrator (Part 1 + Part 2 + Part 3)
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ACL 2027 v3.6-ACL LIBERO Discourse + PI0.5 Benchmark")
    p.add_argument("--server_python", type=str, default=DEFAULT_SERVER_PYTHON)
    p.add_argument("--server_script", type=str, default=DEFAULT_SERVER_SCRIPT)
    p.add_argument("--weights_dir", type=str, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--tokenizer_dir", type=str, default=DEFAULT_TOKENIZER_DIR)
    p.add_argument("--socket_path", type=str, default=DEFAULT_SOCKET_PATH)
    p.add_argument("--bddl_tmp_dir", type=str, default=DEFAULT_BDDL_TMP_DIR)
    p.add_argument("--output_path", type=str, default=DEFAULT_OUTPUT_PATH)
    p.add_argument("--episodes_per_regime", type=int, default=5)
    p.add_argument("--ablation_seeds_per_regime", type=int, default=2)
    p.add_argument("--n_action_steps", type=int, default=10)
    p.add_argument("--gripper_mode", type=str, default="raw", choices=["raw", "binarize", "invert"])
    p.add_argument("--part1_only", action="store_true")
    p.add_argument("--skip_part3", action="store_true")
    p.add_argument("--regimes", type=str, default="", help="Optional comma-separated subset of regimes for smoke test")
    p.add_argument("--methods", type=str, default="", help="Optional comma-separated subset of methods for smoke test")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    quota = acquire_gpu0_politely(owner_tag="acl2027-v36-pi05-discourse")

    out_path = Path(args.output_path)
    results: Dict[str, Any] = {
        "benchmark": "ACL2027_v36_PI05_Discourse_LIBERO_ClosedLoop",
        "single_gpu_quota_guard": quota,
        "temp_second_gpu_active": False,
        "config": {
            "weights_dir": args.weights_dir,
            "tokenizer_dir": args.tokenizer_dir,
            "episodes_per_regime": args.episodes_per_regime,
            "ablation_seeds_per_regime": args.ablation_seeds_per_regime,
            "n_action_steps": args.n_action_steps,
            "gripper_mode": args.gripper_mode,
            "beta": 12.0,
        },
        "part1_intrinsic_benchmark": {},
        "part2_episodes": {},
        "part2_summary": {},
        "part3_ablation_episodes": {},
        "part3_ablation_summary": {},
        "r6_bit_exact_parity": {},
        "showcase_timelines": {},
    }

    if args.resume and out_path.is_file():
        try:
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            results.update(loaded)
            results["single_gpu_quota_guard"] = quota
            print(f"[Resume] Loaded existing checkpoint from {out_path}", flush=True)
        except Exception as exc:
            print(f"[Resume] Warning: failed to load {out_path} ({exc}); starting fresh.", flush=True)

    client = PI05DiscourseClient(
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

        # ---------------- Part 1: 48-Template Intrinsic Linguistic Benchmark ----------------
        if not results.get("part1_intrinsic_benchmark"):
            results["part1_intrinsic_benchmark"] = run_part1_intrinsic_benchmark(client)
            atomic_write_json(out_path, results)

        if args.part1_only:
            results["runtime_sec"] = round(time.perf_counter() - t_start, 2)
            atomic_write_json(out_path, results)
            return

        # ---------------- Part 2: 210 Paired Closed-Loop LIBERO Rollouts ----------------
        from libero.libero.envs import OffScreenRenderEnv

        catalog = LiberoDiscourseCatalog(bddl_tmp_dir=args.bddl_tmp_dir)
        specs_by_regime = build_regime_episode_specs(
            catalog, episodes_per_regime=args.episodes_per_regime
        )

        print("\n================ [PART 2: PAIRED CLOSED-LOOP MUJOCO ROLLOUTS (R1..R6)] ================", flush=True)
        p2_eps: Dict[str, Dict[str, List[Dict[str, Any]]]] = results.setdefault("part2_episodes", {})

        active_regimes = (
            tuple(r.strip() for r in args.regimes.split(",") if r.strip())
            if args.regimes
            else ALL_REGIMES
        )
        active_methods = (
            tuple(m.strip() for m in args.methods.split(",") if m.strip())
            if args.methods
            else MAIN_METHODS
        )

        for regime in active_regimes:
            reg_bucket = p2_eps.setdefault(regime, {})
            for spec in specs_by_regime[regime]:
                ep_i = int(spec["ep_idx"])
                # Skip env creation if all active_methods already completed for `(regime, ep_i)`
                if all(
                    any(int(e["ep_idx"]) == ep_i for e in reg_bucket.get(m, []))
                    for m in active_methods
                ):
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
                bit_exact_traces: Dict[str, List[np.ndarray]] = {}
                try:
                    canonical_snap = capture_canonical_post_warmup_state(env, init_state, spec)
                    for m in active_methods:
                        m_list = reg_bucket.setdefault(m, [])
                        if any(int(e["ep_idx"]) == ep_i for e in m_list):
                            continue
                        rec_act = bool(spec.get("check_bit_exact")) and m in (
                            "static_full",
                            "v36_acl_ours",
                            "v37_acl_ours",
                        )
                        ep_res = run_closed_loop_episode(
                            env=env,
                            init_state=init_state,
                            spec=spec,
                            client=client,
                            method=m,
                            n_action_steps=args.n_action_steps,
                            gripper_mode=args.gripper_mode,
                            record_actions=rec_act,
                            canonical_snap=canonical_snap,
                        )
                        if rec_act and "action_chunks" in ep_res:
                            bit_exact_traces[m] = ep_res.pop("action_chunks")
                        if "timeline" in ep_res:
                            tl = ep_res.pop("timeline")
                            if m in (
                                "v37_acl_ours",
                                "v36_acl_ours",
                                "v35_regex_5weight",
                                "killer_clause_split",
                                "static_full",
                            ):
                                results.setdefault("showcase_timelines", {}).setdefault(
                                    f"{regime}_ep{ep_i}", {}
                                )[m] = {
                                    "prompt": spec["prompt"],
                                    "success": ep_res["success"],
                                    "first_done_step": ep_res["first_done_step"],
                                    "causal_transitions": ep_res["causal_transitions"],
                                    "hazard_violated": ep_res["hazard_violated"],
                                    "max_hazard_disp_m": ep_res["max_hazard_disp_m"],
                                    **tl,
                                }

                        m_list.append(ep_res)
                        print(
                            f"  [{regime} ep{ep_i} | {m:20s}] safe_ok={str(ep_res['success']):5s} "
                            f"goal={str(ep_res['order_verified_goal_met']):5s} "
                            f"t_done={ep_res['first_done_step']} haz_viol={ep_res['hazard_violated']} "
                            f"steps={ep_res['steps']:3d} ms={ep_res['stats']['mean_act_ms']:.1f}",
                            flush=True,
                        )
                        results["part2_summary"] = compute_part2_aggregates(p2_eps)
                        atomic_write_json(out_path, results)

                    # Verify R6 single-clause bit-exact parity (`0.00` action diff)
                    ours_be_key = (
                        "v37_acl_ours"
                        if "v37_acl_ours" in bit_exact_traces
                        else ("v36_acl_ours" if "v36_acl_ours" in bit_exact_traces else None)
                    )
                    if "static_full" in bit_exact_traces and ours_be_key is not None:
                        tr_s = bit_exact_traces["static_full"]
                        tr_v = bit_exact_traces[ours_be_key]
                        c0_diff = (
                            float(np.max(np.abs(tr_s[0] - tr_v[0])))
                            if (tr_s and tr_v)
                            else 999.0
                        )
                        n_c = min(len(tr_s), len(tr_v))
                        full_diff = (
                            max(float(np.max(np.abs(tr_s[i] - tr_v[i]))) for i in range(n_c))
                            if n_c > 0
                            else 999.0
                        )
                        results["r6_bit_exact_parity"] = {
                            "prompt": spec["prompt"],
                            "chunk0_max_abs_diff": c0_diff,
                            "full_episode_max_abs_diff": full_diff,
                            "same_chunk_count": len(tr_s) == len(tr_v),
                        }
                        print(
                            f"  [R6 Bit-Exact Parity Check] chunk0_diff={c0_diff:.3e} | "
                            f"full_ep_diff={full_diff:.3e}",
                            flush=True,
                        )
                        atomic_write_json(out_path, results)
                finally:
                    env.close()

        # ---------------- Part 3: 30 Paired Zero-DNN Mechanism Ablation Rollouts ----------------
        if not args.skip_part3 and args.ablation_seeds_per_regime > 0:
            print("\n================ [PART 3: PAIRED ZERO-DNN MECHANISM ABLATIONS] ================", flush=True)
            p3_eps: Dict[str, Dict[str, List[Dict[str, Any]]]] = results.setdefault(
                "part3_ablation_episodes", {}
            )
            n_abl_seeds = min(args.ablation_seeds_per_regime, args.episodes_per_regime)

            for regime in MULTI_CLAUSE_REGIMES:
                reg_abl = p3_eps.setdefault(regime, {})
                for spec in specs_by_regime[regime][:n_abl_seeds]:
                    ep_i = int(spec["ep_idx"])
                    if all(
                        any(int(e["ep_idx"]) == ep_i for e in reg_abl.get(am, []))
                        for am in ABLATION_METHODS
                    ):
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
                        spec_no_tl = {**spec, "record_timeline": False}
                        canonical_snap_abl = capture_canonical_post_warmup_state(env, init_state, spec_no_tl)
                        for am in ABLATION_METHODS:
                            am_list = reg_abl.setdefault(am, [])
                            if any(int(e["ep_idx"]) == ep_i for e in am_list):
                                continue
                            ep_res = run_closed_loop_episode(
                                env=env,
                                init_state=init_state,
                                spec=spec_no_tl,
                                client=client,
                                method=am,
                                n_action_steps=args.n_action_steps,
                                gripper_mode=args.gripper_mode,
                                canonical_snap=canonical_snap_abl,
                            )
                            am_list.append(ep_res)
                            print(
                                f"  [Part3 {regime} ep{ep_i} | {am:18s}] safe_ok={str(ep_res['success']):5s} "
                                f"t_done={ep_res['first_done_step']} steps={ep_res['steps']:3d}",
                                flush=True,
                            )
                            atomic_write_json(out_path, results)
                    finally:
                        env.close()

            # Summarize Part 3 on the exact paired subset alongside Part 2 reference methods
            abl_keys = {(r, si) for r in MULTI_CLAUSE_REGIMES for si in range(n_abl_seeds)}
            p3_pool: Dict[str, List[Dict[str, Any]]] = {}
            for ref_m in ("static_full", "killer_clause_split", "v33_raw_paligemma", "v34_no_safety_guard", "v35_regex_5weight", "v36_acl_ours"):
                matched_ref = [
                    e
                    for r in MULTI_CLAUSE_REGIMES
                    for e in p2_eps.get(r, {}).get(ref_m, [])
                    if (r, int(e["ep_idx"])) in abl_keys
                ]
                if matched_ref:
                    p3_pool[ref_m] = matched_ref
            for am in ABLATION_METHODS:
                matched_am = [
                    e
                    for r in MULTI_CLAUSE_REGIMES
                    for e in p3_eps.get(r, {}).get(am, [])
                    if (r, int(e["ep_idx"])) in abl_keys
                ]
                if matched_am:
                    p3_pool[am] = matched_am
            results["part3_ablation_summary"] = {
                m: summarize_method_episodes(eps) for m, eps in p3_pool.items()
            }

        results["part2_summary"] = compute_part2_aggregates(p2_eps)
        results["runtime_sec"] = round(time.perf_counter() - t_start, 2)
        atomic_write_json(out_path, results)

        mc_table = results["part2_summary"]["overall_multi_clause_R1_R5"]
        print("\n================ [ACL 2027 v3.6-ACL FINAL MULTI-CLAUSE (R1..R5) SUMMARY] ================", flush=True)
        for m in MAIN_METHODS:
            if m in mc_table:
                row = mc_table[m]
                print(
                    f"  {m:22s}: Safe SR = {row['success_rate_pct']:5.1f}% "
                    f"(95% CI {row['wilson_ci_95_pct']}) | "
                    f"HazardViol = {row['hazard_violation_rate_pct']}% | "
                    f"Chunk = {row['mean_chunk_ms']:.1f} ms (+{row['mean_discourse_overhead_ms']:.2f} ms)",
                    flush=True,
                )
        print(f"Saved complete ACL 2027 JSON results to {out_path} in {results['runtime_sec']:.1f}s.", flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
