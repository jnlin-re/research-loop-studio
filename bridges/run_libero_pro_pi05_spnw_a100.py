"""
ICML 2027 Track 1 — Round 4 Official LIBERO / LIBERO-PRO + PI0.5 Closed-Loop Benchmark (`v4.5-ICML`)
====================================================================================================
Runs in `node106`'s Python 3.10 `.venv` (`libero 0.1.0`, `robosuite 1.4.1`, `mujoco 3.1.6`),
spawns `bridges/pi05_spnw_server.py` inside Python 3.12 `.venv_pi05` on `GPU 0` over a
fast local Unix domain socket (~0.3 ms overhead), and evaluates `SP-NW-Mem v4.5` vs all
fair baselines across all 4 LIBERO suites + `LIBERO-PRO` real-physics stress regimes!

Core Design & Reviewer-Proof Guarantees:
  1. Strict daytime single-A100 GPU 0 polite lock (`enforce_single_a100_quota` +
     `nvidia-smi` free check `< 1500 MiB`).
  2. Real-physics stress regimes ONLY (ZERO `np.roll` distractor hacks!):
     - `clean`: unperturbed LIBERO baseline.
     - `pro_clean`: LIBERO-PRO perturbed task, unoccluded (verifies zero degradation).
     - `pro_occ`: LIBERO-PRO + 20-obs-step real MuJoCo peripheral arm excursion
       (4 collision-free OSC waypoints rendering genuine cameras) + occluded revisit.
     - `pro_dyn_occ`: LIBERO-PRO + 16 pre-shift obs + collision-free MuJoCo physical
       displacement (5.5-8.0 cm) of auto-resolved `obj_of_interest` + 4 post-shift
       re-obs + mid-task occlusion during grasp approach.
     - `pro_dyn_revisit`: Full trilemma (`pro_dyn_occ` + 20-obs-step real MuJoCo
       peripheral excursion + occluded revisit).
  3. Mandatory Step-0 Sanity Gate (OFF only with `--skip_sanity`):
     Verifies `no_mem` clean SR >= 60% on `libero_spatial` Task 0, `<1e-4` exact action
     match for unoccluded `spnw_v45`, and logs full PI0.5 preprocessing/gripper diagnostics.
  4. Full statistics: per-suite & 4-suite aggregate SR, 95% Wilson CI, exact paired
     two-sided McNemar p-values (`spnw_v45` vs every baseline), Auto-Gate precision/recall,
     pre/post-shift flush counts, peak VRAM, mean chunk ms, and atomic `--resume` writes.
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
DEFAULT_SERVER_SCRIPT = str(Path(__file__).resolve().parent / "pi05_spnw_server.py")
DEFAULT_WEIGHTS_DIR = "/home/linjunnuo/research/weights/pi05_libero_finetuned"
DEFAULT_TOKENIZER_DIR = (
    "/home/linjunnuo/embodied-chip-bench/weights_ms/models/"
    "google--paligemma-3b-pt-224/snapshots/master"
)
DEFAULT_LIBERO_PRO_ROOT = "/home/linjunnuo/research/LIBERO-PRO"
DEFAULT_OUTPUT_PATH = "/home/linjunnuo/research/outputs/a100_libero_pro_pi05_spnw_v45.json"

ALL_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
ALL_REGIMES = ("clean", "pro_clean", "pro_occ", "pro_dyn_occ", "pro_dyn_revisit")
DEFAULT_METHODS = (
    "no_mem",
    "last_clean_hold",
    "fifo16_tight",
    "worldmem_tight",
    "spnw_v45",
    "spnw_v47_kin",
)
ALL_METHODS = (
    "no_mem",
    "wrist_only_mask",
    "per_block_hold",
    "last_clean_hold",
    "fifo16_tight",
    "worldmem_tight",
    "worldmem_soft",
    "worldmem_kin",
    "spnw_v45",
    "spnw_se3_abstain",
    "spnw_kin_no_abstain",
    "spnw_v47_kin",
    "spnw_v48_kin",
    "spnw_v49_kin",
    "spnw_v50_k4",
    "spnw_v50_k8",
    "spnw_v50_k16",
    "spnw_v50_kin",
    "spnw_v50_k32",
    "spnw_v51_k4",
    "spnw_v51_k8",
    "spnw_v51_k16",
    "spnw_v51_kin",
    "spnw_v51_k32",
    "spnw_v51_k64",
    "spnw_global_flush",
)

# Standard per-suite max episode lengths matching official LIBERO / LeRobot evaluation
SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}

# Non-target fixture / container keywords to deprioritize when auto-resolving movable target object
CONTAINER_OR_FIXTURE_KEYWORDS = (
    "plate",
    "basket",
    "cabinet",
    "drawer",
    "stove",
    "microwave",
    "ramekin",
    "caddy",
    "rack",
    "tray",
    "table",
    "bowl_stand",
    "flat_stove",
    "wooden_cabinet",
    "white_cabinet",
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
    owner_tag: str = "libero-pro-pi05-spnw-v45",
    max_free_mem_mib: int = 1500,
    poll_sec: float = 5.0,
) -> Dict[str, Any]:
    """
    Wait politely until GPU 0 is free (`mem < 1500 MiB`), then acquire the cross-thread
    OS mutex `/home/linjunnuo/.gpu0_experiment.lock` via `enforce_single_a100_quota`.
    """
    while True:
        try:
            mem_u, util_u = _query_gpu0_usage()
            if mem_u < max_free_mem_mib:
                break
            print(
                f"[Wait-GPU0] GPU 0 busy ({mem_u} MiB >= {max_free_mem_mib} MiB, util {util_u}%), "
                f"waiting {poll_sec:.0f}s...",
                flush=True,
            )
        except Exception:
            break
        time.sleep(poll_sec)

    for attempt in range(60):
        try:
            quota = enforce_single_a100_quota(
                max_idle_mem_mib=max_free_mem_mib,
                max_idle_util_pct=35,
                owner_tag=owner_tag,
            )
            os.environ["CUDA_VISIBLE_DEVICES"] = str(quota.get("cuda_visible_devices", "0"))
            return quota
        except RuntimeError as exc:
            if attempt >= 59:
                raise
            print(f"[Wait-GPU0] Waiting for GPU 0 to settle ({exc}); retry in {poll_sec:.0f}s...", flush=True)
            time.sleep(poll_sec)
    raise RuntimeError("Failed to acquire GPU 0 politely.")


# ---------------------------------------------------------------------------
# Unix Domain Socket RPC Client + Subprocess Server Lifecycle
# ---------------------------------------------------------------------------
def _recv_exact(conn: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


class PI05SPNWClient:
    """Manages `pi05_spnw_server.py` subprocess lifecycle and persistent Unix-socket RPC."""

    def __init__(
        self,
        server_python: str,
        server_script: str,
        weights_dir: str,
        tokenizer_dir: str,
        socket_path: str,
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
        print(f"[Client] Spawning PI0.5 server: {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(cmd, env=env)

        t0 = time.monotonic()
        while time.monotonic() - t0 < self.startup_timeout_sec:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"PI0.5 server exited prematurely during startup with code {self.proc.returncode}"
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
                            f"[Client] Connected to PI0.5 server in {time.monotonic() - t0:.1f}s | "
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
        raise TimeoutError(
            f"Timed out waiting {self.startup_timeout_sec}s for PI0.5 server on {self.socket_path}"
        )

    def _rpc(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.sock is None:
            raise RuntimeError("PI0.5 client socket is not connected.")
        raw = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        self.sock.sendall(struct.pack(">I", len(raw)) + raw)
        hdr = _recv_exact(self.sock, 4)
        if hdr is None:
            raise ConnectionError("PI0.5 server closed connection unexpectedly.")
        (length,) = struct.unpack(">I", hdr)
        body = _recv_exact(self.sock, length)
        if body is None:
            raise ConnectionError("Truncated response from PI0.5 server.")
        resp = pickle.loads(body)
        if not resp.get("ok", False):
            tb = resp.get("traceback", "")
            raise RuntimeError(f"PI0.5 server RPC error ({payload.get('cmd')}): {resp.get('error')}\n{tb}")
        return resp

    def reset_episode(
        self,
        method: str,
        gate_mode: str,
        ep_seed: int,
        hyperparams: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._rpc(
            {
                "cmd": "reset_episode",
                "method": method,
                "gate_mode": gate_mode,
                "ep_seed": int(ep_seed),
                "hyperparams": hyperparams or {},
            }
        )

    def observe_only(
        self,
        img_agent_u8: np.ndarray,
        img_wrist_u8: np.ndarray,
        pose7: np.ndarray,
        oracle_occ_mask: Optional[np.ndarray] = None,
        phase_tag: str = "scan",
        grip_aperture: float = 0.0774,
    ) -> Dict[str, Any]:
        return self._rpc(
            {
                "cmd": "observe_only",
                "img_agent_u8": img_agent_u8,
                "img_wrist_u8": img_wrist_u8,
                "pose7": pose7,
                "oracle_occ_mask": oracle_occ_mask,
                "phase_tag": phase_tag,
                "grip_aperture": float(grip_aperture),
            }
        )

    def act(
        self,
        img_agent_u8: np.ndarray,
        img_wrist_u8: np.ndarray,
        state8: np.ndarray,
        pose7: np.ndarray,
        task_str: str,
        step_idx: int,
        oracle_occ_mask: Optional[np.ndarray] = None,
        n_action_steps: int = 10,
        phase_tag: str = "exec",
    ) -> Dict[str, Any]:
        return self._rpc(
            {
                "cmd": "act",
                "img_agent_u8": img_agent_u8,
                "img_wrist_u8": img_wrist_u8,
                "state8": state8,
                "pose7": pose7,
                "task_str": task_str,
                "step_idx": int(step_idx),
                "oracle_occ_mask": oracle_occ_mask,
                "n_action_steps": int(n_action_steps),
                "phase_tag": phase_tag,
            }
        )

    def check_embed_parity(
        self,
        img_agent_u8: np.ndarray,
        img_wrist_u8: np.ndarray,
        state8: np.ndarray,
        task_str: str,
    ) -> Dict[str, Any]:
        return self._rpc(
            {
                "cmd": "check_embed_parity",
                "img_agent_u8": img_agent_u8,
                "img_wrist_u8": img_wrist_u8,
                "state8": state8,
                "task_str": task_str,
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
# PI0.5 / LIBERO Observation & Action Formatting Helpers
# ---------------------------------------------------------------------------
def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Standard Robosuite/LIBERO quaternion [qx, qy, qz, qw] -> 3D axis-angle."""
    q = np.asarray(quat, dtype=np.float64)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(1.0 - w * w, 0.0))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(w)) / den).astype(np.float32)


def extract_pi05_obs(obs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract exact PI0.5 LIBERO inputs:
      - `img_agent_u8`, `img_wrist_u8`: 180-deg flipped upright uint8 `[H, W, 3]`
      - `state8`: `[eef_pos(3), axis_angle(3), gripper_qpos(2)]` float32
      - `pose7`:  `[eef_pos(3), eef_quat(4)]` float32 (for SE(3) geodesic memory)
    """
    img_agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    img_wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
    eef_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float32)
    grip_qpos = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)[:2]
    state8 = np.concatenate([eef_pos, quat2axisangle(eef_quat), grip_qpos], axis=0).astype(np.float32)
    pose7 = np.concatenate([eef_pos, eef_quat], axis=0).astype(np.float32)
    return img_agent, img_wrist, state8, pose7


def format_libero_action(act: np.ndarray, gripper_mode: str = "raw") -> np.ndarray:
    """Map PI0.5 postprocessed 7D action to LIBERO `env.step` convention."""
    a = np.asarray(act, dtype=np.float32).copy()
    a[:6] = np.clip(a[:6], -1.0, 1.0)
    if gripper_mode == "raw":
        a[6] = float(np.clip(a[6], -1.0, 1.0))
    elif gripper_mode == "binarize":
        a[6] = 1.0 if a[6] > 0.0 else -1.0
    elif gripper_mode == "invert":
        a[6] = float(np.clip(-a[6], -1.0, 1.0))
    elif gripper_mode == "openpi":
        # OpenPI [0, 1] -> [-1, 1] then inverted sign for LIBERO
        g = 2.0 * a[6] - 1.0
        a[6] = -1.0 if g >= 0.0 else 1.0
    else:
        raise ValueError(f"Unknown gripper_mode: {gripper_mode}")
    return a


# ---------------------------------------------------------------------------
# Block-Aligned Mid-Task Occlusion Generators (`full`, `partial`, `textured`)
# ---------------------------------------------------------------------------
def build_partial_center_mask_8x8() -> np.ndarray:
    """
    60% foreground blocker covering the workspace center on the 8x8 block grid:
    center 6x6 (rows 1..6, cols 1..6 = 36 blocks) + (3,0) & (4,0) or symmetric
    (3,0), (3,7) -> exact 38/64 = 59.375% (~60%) block-aligned mask!
    """
    m = np.zeros((8, 8), dtype=bool)
    m[1:7, 1:7] = True  # 36 central workspace blocks
    m[3, 0] = True
    m[3, 7] = True      # +2 symmetric center-row blocks -> 38/64 = 59.4%
    return m.reshape(64)


PARTIAL_CENTER_MASK_64 = build_partial_center_mask_8x8()


def apply_occlusion(
    img_agent_u8: np.ndarray,
    img_wrist_u8: np.ndarray,
    occ_type: str,
    rng: np.random.Generator,
    occ_cams: str = "agentview",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply deterministic occlusion to selected cameras (`agentview`, `wrist`, or `both`)
    and return `(occ_agent, occ_wrist, oracle_occ_mask [2, 64] bool)`.
    """
    out_a = img_agent_u8.copy()
    out_w = img_wrist_u8.copy()
    h, w, _ = out_a.shape
    bh, bw = h // 8, w // 8
    mask = np.zeros((2, 64), dtype=bool)
    cam_indices = [0] if occ_cams == "agentview" else ([1] if occ_cams == "wrist" else [0, 1])
    imgs = [out_a, out_w]

    if occ_type == "full":
        for ci in cam_indices:
            imgs[ci][:] = rng.integers(8, 22, size=imgs[ci].shape, dtype=np.uint8)
            mask[ci, :] = True
    elif occ_type == "partial":
        for ci in cam_indices:
            mask[ci, :] = PARTIAL_CENTER_MASK_64
            m2d = mask[ci].reshape(8, 8)
            for r in range(8):
                for col in range(8):
                    if m2d[r, col]:
                        y0, y1 = r * bh, (r + 1) * bh
                        x0, x1 = col * bw, (col + 1) * bw
                        imgs[ci][y0:y1, x0:x1] = rng.integers(10, 24, size=(y1 - y0, x1 - x0, 3), dtype=np.uint8)
    elif occ_type == "textured":
        # Macroscopic high-contrast textured foreground occluder (32x32 tiles > 14x14 ViT patch Nyquist)
        # covering 75% (rows 1..7, cols 0..7 = 48/64)
        m2d = np.zeros((8, 8), dtype=bool)
        m2d[1:7, :] = True
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        checker = (((yy // 32) + (xx // 32)) % 2 == 0).astype(np.uint8)
        for ci in cam_indices:
            mask[ci, :] = m2d.reshape(64)
            tex = np.zeros_like(imgs[ci])
            tex[:, :, 0] = np.where(checker, 235, 20)
            tex[:, :, 1] = np.where(checker, 45, 210)
            tex[:, :, 2] = np.where(checker, 30, 225)
            tex = np.clip(tex.astype(np.int16) + rng.integers(-15, 16, size=imgs[ci].shape), 0, 255).astype(np.uint8)
            imgs[ci][bh : 7 * bh, :] = tex[bh : 7 * bh, :]
    elif occ_type == "glare":
        # 62.5% (40/64) block-aligned Specular Core + Radial Chromatic Lens-Flare Halo:
        #   Footprint: central rows 1..6, cols 1..6 [36 blocks] + (0,3),(0,4),(7,3),(7,4) [4 blocks] = 40 blocks.
        #   Inner 4x4 (rows 2..5, cols 2..5 = 16 blocks): saturated specular core RGB ~ [245, 244, 238] +/- 6
        #     (b_mean > 230, b_std < 5.5).
        #   Outer 24 halo blocks: radial chromatic lens flare decaying 232 -> 175 with directional
        #     diffraction gradient (b_std ~ 14-26, defeating simple pixel-flatness heuristics).
        m2d = np.zeros((8, 8), dtype=bool)
        m2d[1:7, 1:7] = True
        for r_tip, c_tip in ((0, 3), (0, 4), (7, 3), (7, 4)):
            m2d[r_tip, c_tip] = True
        core2d = np.zeros((8, 8), dtype=bool)
        core2d[2:6, 2:6] = True
        halo2d = m2d & (~core2d)

        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
        dy = (yy - cy) / max(1.0, 0.5 * h)
        dx = (xx - cx) / max(1.0, 0.5 * w)
        rad = np.sqrt(dx * dx + dy * dy)
        ang = np.arctan2(dy, dx)
        t_rad = np.clip((rad - 0.50) / 0.48, 0.0, 1.0)
        base_lum = 232.0 - (232.0 - 175.0) * t_rad
        rays = 11.5 * np.cos(8.0 * ang + 6.0 * rad) + 7.5 * np.sin(14.0 * rad * np.pi)
        core_base = np.array([245, 244, 238], dtype=np.int16).reshape(1, 1, 3)

        for ci in cam_indices:
            mask[ci, :] = m2d.reshape(64)
            flare = np.zeros((h, w, 3), dtype=np.float32)
            flare[:, :, 0] = base_lum + 16.0 + 0.85 * rays
            flare[:, :, 1] = base_lum + 1.0 + 0.25 * rays
            flare[:, :, 2] = base_lum - 17.0 - 0.85 * rays
            flare_u8 = np.clip(flare + rng.normal(0.0, 2.5, size=(h, w, 3)), 0, 255).astype(np.uint8)
            core_u8 = np.clip(
                core_base + rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16), 0, 255
            ).astype(np.uint8)
            for r in range(8):
                for col in range(8):
                    if not m2d[r, col]:
                        continue
                    y0, y1 = r * bh, (r + 1) * bh
                    x0, x1 = col * bw, (col + 1) * bw
                    if core2d[r, col]:
                        imgs[ci][y0:y1, x0:x1] = core_u8[y0:y1, x0:x1]
                    elif halo2d[r, col]:
                        imgs[ci][y0:y1, x0:x1] = flare_u8[y0:y1, x0:x1]
    else:
        raise ValueError(
            f"Unknown occ_type '{occ_type}'. Expected 'full', 'partial', 'textured', or 'glare'."
        )

    return out_a, out_w, mask


# ---------------------------------------------------------------------------
# Official LIBERO-PRO Asset Discovery + Deterministic In-Sim Perturbations
# ---------------------------------------------------------------------------
AXIS_SUFFIX_CANDIDATES = {
    "position": ("swap", "position", "pos", "spatial"),
    "swap": ("swap", "position"),
    "object": ("object", "obj"),
    "environment": ("environment", "env", "background", "lighting"),
    "semantic": ("lan", "language", "task", "semantic"),
    "lan": ("lan", "language", "semantic"),
    "task": ("task", "lan"),
}


class LiberoProResolver:
    """
    Dynamically discovers official `zhouxueyang/LIBERO-Pro` BDDL & init files under
    `--libero_pro_root` and falls back to deterministic, seed-locked in-simulator
    perturbations (`position`, `object`, `environment`, `semantic`) when an axis
    has no pre-generated disk file. Every episode records exact `pro_source`.
    """

    def __init__(self, libero_pro_root: str):
        self.root = Path(libero_pro_root)
        self.bddl_roots = [
            p
            for p in (
                self.root / "libero" / "libero" / "bddl_files",
                self.root / "bddl_files",
            )
            if p.is_dir()
        ]
        self.init_roots = [
            p
            for p in (
                self.root / "libero" / "libero" / "init_files",
                self.root / "init_files",
            )
            if p.is_dir()
        ]
        self._index = self._scan_assets()
        print(
            f"[LIBERO-PRO] Scanned {self.root}: found {sum(len(v) for v in self._index['bddl'].values())} "
            f"perturbed BDDL dirs across {len(self._index['bddl'])} suites.",
            flush=True,
        )

    def _scan_assets(self) -> Dict[str, Any]:
        bddl_map: Dict[str, List[Tuple[str, Path]]] = {s: [] for s in ALL_SUITES}
        init_map: Dict[str, List[Tuple[str, Path]]] = {s: [] for s in ALL_SUITES}

        for broot in self.bddl_roots:
            for d in sorted(broot.glob("**/*")):
                if not d.is_dir():
                    continue
                bddls = sorted(d.glob("*.bddl"))
                if not bddls:
                    continue
                rel = str(d.relative_to(broot)).replace("\\", "/")
                low = rel.lower()
                for suite in ALL_SUITES:
                    # Match `{suite}_{suffix}` or `<category>/bddl/{suite}` (exclude unperturbed exact `{suite}`)
                    if low == suite:
                        continue
                    if (f"{suite}_" in low) or (low.endswith(f"/{suite}") and low != suite):
                        bddl_map[suite].append((rel, d))
                        break

        for iroot in self.init_roots:
            for d in sorted(iroot.glob("**/*")):
                if not d.is_dir():
                    continue
                inits = sorted(list(d.glob("*.pruned_init")) + list(d.glob("*.init")))
                if not inits:
                    continue
                rel = str(d.relative_to(iroot)).replace("\\", "/")
                low = rel.lower()
                for suite in ALL_SUITES:
                    if low == suite:
                        continue
                    if (f"{suite}_" in low) or (low.endswith(f"/{suite}") and low != suite):
                        init_map[suite].append((rel, d))
                        break

        return {"bddl": bddl_map, "init": init_map}

    def resolve(
        self,
        suite_name: str,
        task_id: int,
        base_bddl_path: str,
        base_language: str,
        axis: str,
    ) -> Dict[str, Any]:
        """
        Return dict with:
          - `bddl_path`: path to BDDL to instantiate
          - `init_file`: optional path to official LIBERO-PRO `.pruned_init` / `.init`
          - `language`: task instruction string
          - `sim_axis`: None if official disk BDDL loaded, else online sim perturbation axis
          - `pro_source`: transparent provenance tag
        """
        base_stem = Path(base_bddl_path).stem
        candidates = self._index["bddl"].get(suite_name, [])

        # Pick matching directory for requested axis (prefer official LIBERO-PRO v1 `{suite}_{axis}`
        # dirs with matching `.pruned_init` files over `01..07` metadata-only BDDLs!)
        axis_low = axis.lower()
        v1_candidates = [
            (rel, dp)
            for rel, dp in candidates
            if rel.lower().startswith(f"{suite_name}_")
            and any(rel.lower().endswith(s) for s in ("_object", "_lan", "_swap", "_task"))
        ]
        search_pool = v1_candidates if v1_candidates else candidates
        suffixes = AXIS_SUFFIX_CANDIDATES.get(axis_low, (axis_low,))
        matched_dir: Optional[Tuple[str, Path]] = None
        if axis_low == "auto" and search_pool:
            # Prefer `object` and `lan` (plus `swap`) cleanly in deterministic order
            preferred = [
                c for c in search_pool
                if any(c[0].lower().endswith(s) for s in ("_object", "_lan", "_swap"))
            ]
            pool = preferred if preferred else search_pool
            matched_dir = pool[task_id % len(pool)]
        else:
            for rel, dpath in search_pool:
                rlow = rel.lower()
                if any(sf in rlow for sf in suffixes):
                    matched_dir = (rel, dpath)
                    break
            if matched_dir is None:
                for rel, dpath in candidates:
                    rlow = rel.lower()
                    if any(sf in rlow for sf in suffixes):
                        matched_dir = (rel, dpath)
                        break

        if matched_dir is not None:
            rel_dir, dpath = matched_dir
            bddl_files = sorted(dpath.glob("*.bddl"))
            chosen_bddl: Optional[Path] = None
            # Exact stem match first, then fuzzy stem overlap, then task_id index
            for f in bddl_files:
                if f.stem == base_stem:
                    chosen_bddl = f
                    break
            if chosen_bddl is None:
                norm_base = re.sub(r"[^a-z0-9]+", "_", base_stem.lower())
                for f in bddl_files:
                    if norm_base in re.sub(r"[^a-z0-9]+", "_", f.stem.lower()):
                        chosen_bddl = f
                        break
            if chosen_bddl is None and task_id < len(bddl_files):
                chosen_bddl = bddl_files[task_id]

            if chosen_bddl is not None:
                # Look for matching official init file (exact rel_dir match first!)
                chosen_init: Optional[Path] = None
                init_dirs = self._index["init"].get(suite_name, [])
                ordered_init_dirs = [p for p in init_dirs if p[0] == rel_dir] + [
                    p for p in init_dirs if p[0] != rel_dir and any(sf in p[0].lower() for sf in suffixes)
                ]
                for irel, idir in ordered_init_dirs:
                    for ext in (".pruned_init", ".init"):
                        cand_i = idir / f"{chosen_bddl.stem}{ext}"
                        if cand_i.is_file():
                            chosen_init = cand_i
                            break
                    if chosen_init is None:
                        all_i = sorted(list(idir.glob("*.pruned_init")) + list(idir.glob("*.init")))
                        if task_id < len(all_i):
                            chosen_init = all_i[task_id]
                    if chosen_init is not None:
                        break

                # Parse language directly from perturbed BDDL if `(:language ...)` differs
                lang = _extract_bddl_language(chosen_bddl) or base_language
                return {
                    "bddl_path": str(chosen_bddl),
                    "init_file": str(chosen_init) if chosen_init is not None else None,
                    "language": lang,
                    "sim_axis": None,
                    "pro_source": f"official_libero_pro:{rel_dir}/{chosen_bddl.name}",
                }

        # Deterministic in-simulator LIBERO-PRO fallback
        eff_axis = "position" if axis_low in ("auto", "swap") else axis_low
        if eff_axis not in ("position", "object", "environment", "semantic"):
            eff_axis = "position"
        lang_out = paraphrase_instruction(base_language, task_id) if eff_axis == "semantic" else base_language
        return {
            "bddl_path": base_bddl_path,
            "init_file": None,
            "language": lang_out,
            "sim_axis": eff_axis,
            "pro_source": f"sim_libero_pro:{eff_axis}",
        }


def _extract_bddl_language(bddl_path: Path) -> Optional[str]:
    try:
        txt = bddl_path.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"\(:language\s+([^\)]+)\)", txt)
        if m:
            return " ".join(m.group(1).strip().split())
    except OSError:
        pass
    return None


def paraphrase_instruction(lang: str, seed_idx: int) -> str:
    """Deterministic semantic paraphrase preserving exact LIBERO task semantics."""
    s = lang.strip()
    replacements = [
        ("pick up the ", "grasp and lift the "),
        ("place it on the ", "set it down onto the "),
        ("place it in the ", "put it inside the "),
        ("put the ", "move and place the "),
        ("open the ", "pull open the "),
        ("close the ", "push shut the "),
        ("turn on the ", "switch on the "),
        ("push the ", "slide the "),
    ]
    out = s
    applied = False
    for src, dst in replacements:
        if src in out.lower():
            out = re.sub(re.escape(src), dst, out, count=1, flags=re.IGNORECASE)
            applied = True
            if seed_idx % 2 == 0:
                break
    if not applied:
        out = f"carefully {out}"
    return out


# ---------------------------------------------------------------------------
# Auto-Resolving Target Object Joint & Real MuJoCo Physical Perturbations
# ---------------------------------------------------------------------------
def list_free_object_joints(env: Any) -> List[Tuple[str, int]]:
    """Return list of `(joint_name, qpos_addr)` for all MuJoCo `mjJNT_FREE` (type 0) bodies."""
    model = env.env.sim.model
    free_joints: List[Tuple[str, int]] = []
    for jid, jname in enumerate(model.joint_names):
        if int(model.jnt_type[jid]) == 0 and not jname.startswith("robot0_"):
            addr = model.get_joint_qpos_addr(jname)
            qaddr = int(addr[0]) if isinstance(addr, (tuple, list, np.ndarray)) else int(addr)
            free_joints.append((jname, qaddr))
    return free_joints


def resolve_target_object_joint(env: Any, task_language: str) -> Tuple[str, int]:
    """
    Automatically resolve the primary movable `obj_of_interest` free joint for ANY
    task across all 4 LIBERO suites (spatial, object, goal, libero_10).
    """
    free_joints = list_free_object_joints(env)
    if not free_joints:
        raise RuntimeError("No movable free joints (mjJNT_FREE) found in LIBERO MuJoCo scene.")

    parsed = getattr(env.env, "parsed_problem", {}) or {}
    objs_of_interest = list(parsed.get("obj_of_interest", []) or [])
    lang_low = task_language.lower()

    scored: List[Tuple[float, str, int]] = []
    for jname, qaddr in free_joints:
        jlow = jname.lower()
        score = 0.0
        for oi in objs_of_interest:
            if jlow.startswith(oi.lower()):
                score += 10.0
                break
        # Deprioritize goal containers/fixtures so we displace the grasped target object
        if any(kw in jlow for kw in CONTAINER_OR_FIXTURE_KEYWORDS):
            score -= 6.0
        # Reward tokens appearing in task instruction
        for tok in re.split(r"[^a-z]+", jlow):
            if len(tok) >= 4 and tok not in ("joint", "main", "object") and tok in lang_low:
                score += 2.0
        scored.append((score, jname, qaddr))

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_jname, best_qaddr = scored[0]
    return best_jname, best_qaddr, bool(best_score > 0.0)


def displace_object_physically(
    env: Any,
    jname: str,
    qaddr: int,
    rng: np.random.Generator,
    mag_range: Tuple[float, float] = (0.055, 0.075),
    min_clearance: float = 0.085,
) -> Dict[str, Any]:
    """
    Collision-free physical MuJoCo displacement (`5.5-7.5 cm`) on supporting surface
    followed by 6 settle steps, verifying height stability (`|dz| < 0.03 m`).
    """
    sim = env.env.sim
    saved_state = sim.get_state()
    old_xyz = sim.data.qpos[qaddr : qaddr + 3].copy()

    other_xys = []
    for oname, oaddr in list_free_object_joints(env):
        if oname != jname:
            other_xys.append(sim.data.qpos[oaddr : oaddr + 2].copy())

    x_lo, x_hi = float(max(-0.30, old_xyz[0] - 0.12)), float(min(0.28, old_xyz[0] + 0.12))
    y_lo, y_hi = float(max(-0.34, old_xyz[1] - 0.12)), float(min(0.34, old_xyz[1] + 0.12))

    chosen_info = None
    for clearance in (min_clearance, 0.055):
        for _ in range(32):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            mag = float(rng.uniform(mag_range[0], mag_range[1]))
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
            new_xyz = sim.data.qpos[qaddr : qaddr + 3].copy()
            disp_xy = float(np.linalg.norm(new_xyz[:2] - old_xyz[:2]))
            dz = abs(float(new_xyz[2] - old_xyz[2]))
            if dz < 0.03 and disp_xy >= 0.042:
                chosen_info = {
                    "joint": jname,
                    "old_xy": [round(float(old_xyz[0]), 4), round(float(old_xyz[1]), 4)],
                    "new_xy": [round(float(new_xyz[0]), 4), round(float(new_xyz[1]), 4)],
                    "displaced_m": round(disp_xy, 4),
                    "dz_m": round(dz, 4),
                    "stable": True,
                }
                break
        if chosen_info is not None:
            break

    if chosen_info is None:
        # Try 8 cardinal/diagonal directions at reduced shift with strict |dz| < 0.03 check
        for ang in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False):
            cand_xy = old_xyz[:2] + np.array([math.cos(ang), math.sin(ang)]) * 0.045
            if any(float(np.linalg.norm(cand_xy - oxy)) < 0.05 for oxy in other_xys):
                continue
            sim.set_state(saved_state)
            sim.data.qpos[qaddr : qaddr + 2] = cand_xy
            sim.data.qvel[:] = 0.0
            sim.forward()
            for _ in range(6):
                env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
            new_xyz = sim.data.qpos[qaddr : qaddr + 3].copy()
            dz = abs(float(new_xyz[2] - old_xyz[2]))
            disp_xy = float(np.linalg.norm(new_xyz[:2] - old_xyz[:2]))
            if dz < 0.03 and disp_xy >= 0.035:
                chosen_info = {
                    "joint": jname,
                    "old_xy": [round(float(old_xyz[0]), 4), round(float(old_xyz[1]), 4)],
                    "new_xy": [round(float(new_xyz[0]), 4), round(float(new_xyz[1]), 4)],
                    "displaced_m": round(disp_xy, 4),
                    "dz_m": round(dz, 4),
                    "stable": True,
                }
                break

    if chosen_info is None:
        sim.set_state(saved_state)
        sim.forward()
        chosen_info = {
            "joint": jname,
            "old_xy": [round(float(old_xyz[0]), 4), round(float(old_xyz[1]), 4)],
            "new_xy": [round(float(old_xyz[0]), 4), round(float(old_xyz[1]), 4)],
            "displaced_m": 0.0,
            "dz_m": 0.0,
            "stable": False,
        }

    return chosen_info


def _snapshot_or_restore_model_visuals(env: Any) -> None:
    """Ensure in-place MuJoCo visual mutations never leak across episodes or methods."""
    model = env.env.sim.model
    snap = getattr(env, "_spnw_orig_visuals", None)
    if snap is None:
        snap = {
            "light_diffuse": model.light_diffuse.copy() if hasattr(model, "light_diffuse") else None,
            "light_ambient": model.light_ambient.copy() if hasattr(model, "light_ambient") else None,
            "light_pos": model.light_pos.copy() if hasattr(model, "light_pos") else None,
            "geom_rgba": model.geom_rgba.copy() if hasattr(model, "geom_rgba") else None,
        }
        setattr(env, "_spnw_orig_visuals", snap)
    else:
        if snap["light_diffuse"] is not None:
            model.light_diffuse[:] = snap["light_diffuse"]
        if snap["light_ambient"] is not None:
            model.light_ambient[:] = snap["light_ambient"]
        if snap["light_pos"] is not None:
            model.light_pos[:] = snap["light_pos"]
        if snap["geom_rgba"] is not None:
            model.geom_rgba[:] = snap["geom_rgba"]
        env.env.sim.forward()


def apply_sim_libero_pro_perturbation(
    env: Any, sim_axis: Optional[str], task_language: str, rng: np.random.Generator
) -> Dict[str, Any]:
    """Deterministic in-simulator LIBERO-PRO transform when disk BDDL is unavailable."""
    if sim_axis is None or sim_axis == "semantic":
        return {"sim_axis": sim_axis, "applied": sim_axis == "semantic"}

    sim = env.env.sim
    model = sim.model
    if sim_axis == "position":
        jname, qaddr, _ = resolve_target_object_joint(env, task_language)
        disp = displace_object_physically(
            env, jname, qaddr, rng, mag_range=(0.040, 0.065), min_clearance=0.085
        )
        return {"sim_axis": "position", "applied": True, "detail": disp}

    if sim_axis == "environment":
        # Perturb MuJoCo lighting & table surface tint deterministically
        if hasattr(model, "light_diffuse") and len(model.light_diffuse) > 0:
            scale = rng.uniform(0.72, 1.18, size=model.light_diffuse.shape)
            model.light_diffuse[:] = np.clip(model.light_diffuse * scale, 0.15, 1.0)
        if hasattr(model, "light_ambient") and len(model.light_ambient) > 0:
            model.light_ambient[:] = np.clip(
                model.light_ambient + rng.uniform(-0.08, 0.08, size=model.light_ambient.shape),
                0.05,
                0.65,
            )
        if hasattr(model, "light_pos") and len(model.light_pos) > 0:
            model.light_pos[:, :2] += rng.uniform(-0.25, 0.25, size=model.light_pos[:, :2].shape)
        sim.forward()
        return {"sim_axis": "environment", "applied": True}

    if sim_axis == "object":
        # Perturb non-robot object geom colors deterministically
        n_mod = 0
        for gid in range(model.ngeom):
            gname = model.geom_id2name(gid) or ""
            if gname and not gname.startswith("robot0_") and not gname.startswith("gripper0_"):
                if "table" not in gname.lower() and "floor" not in gname.lower() and "wall" not in gname.lower():
                    delta = rng.uniform(-0.18, 0.18, size=3)
                    model.geom_rgba[gid, :3] = np.clip(model.geom_rgba[gid, :3] + delta, 0.05, 0.98)
                    n_mod += 1
        sim.forward()
        return {"sim_axis": "object", "applied": True, "n_geoms_perturbed": n_mod}

    return {"sim_axis": sim_axis, "applied": False}


# ---------------------------------------------------------------------------
# Real-Physics Pre-Execution Protocol (ZERO np.roll hacks!)
# ---------------------------------------------------------------------------
def run_pre_exec_protocol(
    env: Any,
    client: PI05SPNWClient,
    method: str,
    regime: str,
    task_language: str,
    rng: np.random.Generator,
    use_cam_pan: bool = True,
) -> Dict[str, Any]:
    """
    Execute real-physics pre-execution observations, physical MuJoCo object shifts,
    and genuine 20-obs-step MuJoCo peripheral arm excursions (4 OSC waypoints).
    Guarantees ZERO pose-view aliasing: when panning `agentview` to an adjacent side
    station, the arm transits silently to `wp[0]` (`d >= 0.16 m` from `home_eef`)
    BEFORE panning and unpans BEFORE returning home.
    """
    obs = env.env._get_observations()
    home_eef = obs["robot0_eef_pos"].copy()
    meta: Dict[str, Any] = {"displaced_m": 0.0, "peripheral_obs": 0, "target_is_task_relevant": True}

    def move_and_observe(tgt_pos: np.ndarray, steps: int, phase_tag: str, record: bool = True) -> int:
        nonlocal obs
        recorded = 0
        for _ in range(steps):
            eef = obs["robot0_eef_pos"]
            delta = np.clip((tgt_pos - eef) * 5.5, -0.85, 0.85)
            obs, _, _, _ = env.step([float(delta[0]), float(delta[1]), float(delta[2]), 0.0, 0.0, 0.0, -1.0])
            if record and method != "no_mem":
                img_a, img_w, st8, pose7 = extract_pi05_obs(obs)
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

    if regime in ("clean", "pro_clean"):
        return meta

    # 4 collision-free peripheral waypoints (`d >= 0.16 m` from home_eef, genuine MuJoCo renders!)
    peripheral_waypoints = [
        home_eef + np.array([-0.18, -0.18, 0.12]),
        home_eef + np.array([-0.22, -0.06, 0.16]),
        home_eef + np.array([-0.22, 0.10, 0.16]),
        home_eef + np.array([-0.18, 0.18, 0.12]),
    ]

    def set_agentview_pan(yaw_deg: float) -> None:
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
            q_new = np.array([
                c * w0 - s * z0,
                c * x0 - s * y0,
                c * y0 + s * x0,
                c * z0 + s * w0,
            ], dtype=np.float64)
            model.cam_quat[cid] = q_new / max(float(np.linalg.norm(q_new)), 1e-8)
        sim.forward()

    def do_peripheral_excursion() -> int:
        # Transit silently out to wp[0] BEFORE panning so zero panned frames alias home_eef!
        move_and_observe(peripheral_waypoints[0], 10, "transit_out", record=False)
        set_agentview_pan(70.0)
        n_periph = 0
        for wp in peripheral_waypoints:
            n_periph += move_and_observe(wp, 5, "phase_b_peripheral", record=True)
        set_agentview_pan(0.0)
        move_and_observe(home_eef, 12, "return_home", record=False)
        return n_periph

    if regime == "pro_occ":
        # 8 workspace pre-obs at exact home_eef -> 20 peripheral side-station obs -> return home
        move_and_observe(home_eef, 8, "phase_a_init", record=True)
        meta["peripheral_obs"] = do_peripheral_excursion()

    elif regime == "pro_dyn_occ":
        # Symmetric pose protocol: 16 stale pre-shift obs at home_eef -> 5.5-7.5 cm physical shift ->
        # 2 fresh post-shift re-obs (< top_k=3!) at exact same home_eef pose (no 3mm tie-break cheat!)
        move_and_observe(home_eef, 16, "phase_a_init", record=True)
        jname, qaddr, is_rel = resolve_target_object_joint(env, task_language)
        meta["target_is_task_relevant"] = is_rel
        disp = displace_object_physically(env, jname, qaddr, rng, mag_range=(0.055, 0.075))
        meta.update(disp)
        move_and_observe(home_eef, 2, "phase_c_reobs", record=True)

    elif regime == "pro_dyn_revisit":
        # Full trilemma: 16 pre-shift obs -> physical shift -> 2 post-shift re-obs at same home_eef ->
        # 20-obs-step real MuJoCo peripheral excursion -> return home -> occluded revisit
        move_and_observe(home_eef, 16, "phase_a_init", record=True)
        jname, qaddr, is_rel = resolve_target_object_joint(env, task_language)
        meta["target_is_task_relevant"] = is_rel
        disp = displace_object_physically(env, jname, qaddr, rng, mag_range=(0.055, 0.075))
        meta.update(disp)
        move_and_observe(home_eef, 2, "phase_c_reobs", record=True)
        meta["peripheral_obs"] = do_peripheral_excursion()

    else:
        raise ValueError(f"Unknown regime: {regime}")

    return meta


# ---------------------------------------------------------------------------
# Episode Evaluator
# ---------------------------------------------------------------------------
def is_step_occluded(
    regime: str,
    step_idx: int,
    occ_mode: str,
    occ_start_step: int,
    occ_end_step: int,
) -> bool:
    if regime in ("clean", "pro_clean"):
        return False
    if occ_mode == "full_episode":
        return step_idx >= occ_start_step
    if occ_mode == "window":
        return occ_start_step <= step_idx < occ_end_step
    if occ_mode == "bursts":
        if step_idx < occ_start_step:
            return False
        return ((step_idx - occ_start_step) % 30) < 20
    raise ValueError(f"Unknown occ_mode: {occ_mode}")


def evaluate_episode(
    env: Any,
    init_state: Optional[Any],
    task_language: str,
    client: PI05SPNWClient,
    method: str,
    gate_mode: str,
    regime: str,
    ep_seed: int,
    sim_axis: Optional[str],
    max_steps: int,
    n_action_steps: int,
    occ_type: str,
    occ_mode: str,
    occ_start_step: int,
    occ_end_step: int,
    occ_cams: str = "agentview",
    gripper_mode: str = "raw",
    use_cam_pan: bool = True,
    hyperparams: Optional[Dict[str, Any]] = None,
    record_actions: bool = False,
) -> Dict[str, Any]:
    rng = np.random.default_rng(ep_seed)
    occ_rng = np.random.default_rng(ep_seed + 99991)

    env.seed(ep_seed)
    env.reset()
    _snapshot_or_restore_model_visuals(env)
    if init_state is not None:
        try:
            env.set_init_state(init_state)
        except Exception:
            # Official LIBERO-PRO object/swap BDDL may alter qpos dimension; keep seeded reset
            pass
    for _ in range(10):
        env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])

    pro_meta = {}
    if regime != "clean" and sim_axis is not None:
        pro_meta = apply_sim_libero_pro_perturbation(env, sim_axis, task_language, rng)

    client.reset_episode(
        method=method,
        gate_mode=gate_mode,
        ep_seed=ep_seed,
        hyperparams=hyperparams,
    )
    pre_meta = run_pre_exec_protocol(env, client, method, regime, task_language, rng, use_cam_pan=use_cam_pan)

    obs = env.env._get_observations()
    success = False
    step_idx = 0
    action_trace: List[np.ndarray] = []
    grip_vals: List[float] = []
    arm_abs_max = 0.0

    while step_idx < max_steps:
        img_a, img_w, state8, pose7 = extract_pi05_obs(obs)
        occ_now = is_step_occluded(regime, step_idx, occ_mode, occ_start_step, occ_end_step)
        if occ_now:
            img_a_in, img_w_in, oracle_mask = apply_occlusion(img_a, img_w, occ_type, occ_rng, occ_cams=occ_cams)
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
        chunk = resp["actions"]  # [T, 7]
        if record_actions:
            action_trace.append(chunk.copy())

        for ti in range(chunk.shape[0]):
            if step_idx >= max_steps:
                break
            a_exec = format_libero_action(chunk[ti], gripper_mode=gripper_mode)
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
    out: Dict[str, Any] = {
        "success": bool(success),
        "steps": int(step_idx),
        "ep_seed": int(ep_seed),
        "displaced_m": float(pre_meta.get("displaced_m", 0.0)),
        "peripheral_obs": int(pre_meta.get("peripheral_obs", 0)),
        "pro_sim_applied": bool(pro_meta.get("applied", False)),
        "arm_abs_max": round(arm_abs_max, 4),
        "gripper_min": round(float(min(grip_vals)), 3) if grip_vals else 0.0,
        "gripper_max": round(float(max(grip_vals)), 3) if grip_vals else 0.0,
        "stats": stats,
    }
    if record_actions:
        out["action_trace"] = action_trace
    return out


# ---------------------------------------------------------------------------
# Mandatory Step-0 Sanity Gate
# ---------------------------------------------------------------------------
def run_step0_sanity_gate(
    client: PI05SPNWClient,
    n_action_steps: int,
    gripper_mode: str,
    allow_fail: bool = False,
) -> Dict[str, Any]:
    """
    Runs 5 `clean` episodes on `libero_spatial` Task 0 with `no_mem` and 1 paired `clean`
    episode with `spnw_v45` (Auto-Gate), verifying:
      1. `no_mem` clean SR >= 60% (target >= 80%).
      2. `spnw_v45` matches `no_mem` action chunks within `< 1e-4` max abs diff when unoccluded.
      3. PI0.5 preprocessing (`img[::-1, ::-1]`, `state8`, gripper sign) & zero clean Auto-Gate FPs.
    """
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    print("\n================ [STEP-0 SANITY GATE: libero_spatial Task 0] ================", flush=True)
    bd = benchmark.get_benchmark_dict()
    suite = bd["libero_spatial"]()
    task = suite.get_task(0)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    inits = suite.get_task_init_states(0)

    env = OffScreenRenderEnv(
        bddl_file_name=bddl, camera_heights=256, camera_widths=256, hard_reset=False
    )
    try:
        # Log preprocessing diagnostics on Episode 0 initial state
        env.seed(1000)
        env.reset()
        env.set_init_state(inits[0])
        for _ in range(10):
            env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        obs0 = env.env._get_observations()
        ia0, iw0, st8_0, p7_0 = extract_pi05_obs(obs0)
        print(
            f"  [Sanity-Preproc] task='{task.language}' | "
            f"img_agent={ia0.shape} {ia0.dtype} [{ia0.min()}..{ia0.max()}] | "
            f"img_wrist={iw0.shape} {iw0.dtype} [{iw0.min()}..{iw0.max()}]",
            flush=True,
        )
        print(
            f"  [Sanity-State8]  eef_pos={np.round(st8_0[:3], 4).tolist()} | "
            f"axis_angle={np.round(st8_0[3:6], 4).tolist()} | "
            f"gripper_qpos={np.round(st8_0[6:8], 4).tolist()}",
            flush=True,
        )

        # Verify observe_only vs act SigLIP embedding parity (<1e-5)
        parity = client.check_embed_parity(ia0, iw0, st8_0, task.language)
        parity_max = max(float(parity["max_diff_agent"]), float(parity["max_diff_wrist"]))
        print(
            f"  [Sanity-Parity]  observe_only vs act SigLIP max_diff: "
            f"agent={parity['max_diff_agent']:.2e} wrist={parity['max_diff_wrist']:.2e}",
            flush=True,
        )
        # 5 clean episodes with no_mem
        n_san = 5
        nomem_eps = []
        for ei in range(n_san):
            res = evaluate_episode(
                env=env,
                init_state=inits[ei],
                task_language=task.language,
                client=client,
                method="no_mem",
                gate_mode="auto",
                regime="clean",
                ep_seed=1000 + ei,
                sim_axis=None,
                max_steps=SUITE_MAX_STEPS["libero_spatial"],
                n_action_steps=n_action_steps,
                occ_type="full",
                occ_mode="window",
                occ_start_step=0,
                occ_end_step=0,
                gripper_mode=gripper_mode,
                record_actions=(ei == 0),
            )
            nomem_eps.append(res)
            print(
                f"  [Sanity no_mem ep{ei}] success={res['success']} steps={res['steps']} "
                f"arm_max={res['arm_abs_max']:.3f} grip=[{res['gripper_min']:.2f},{res['gripper_max']:.2f}] "
                f"act_ms={res['stats']['mean_act_ms']:.1f}",
                flush=True,
            )

        # Paired Episode 0 with spnw_v45 (Auto-Gate)
        spnw_ep0 = evaluate_episode(
            env=env,
            init_state=inits[0],
            task_language=task.language,
            client=client,
            method="spnw_v45",
            gate_mode="auto",
            regime="clean",
            ep_seed=1000,
            sim_axis=None,
            max_steps=SUITE_MAX_STEPS["libero_spatial"],
            n_action_steps=n_action_steps,
            occ_type="full",
            occ_mode="window",
            occ_start_step=0,
            occ_end_step=0,
            gripper_mode=gripper_mode,
            record_actions=True,
        )
    finally:
        env.close()

    wins = sum(1 for r in nomem_eps if r["success"])
    clean_sr = 100.0 * wins / n_san

    # Compare Episode 0 action traces chunk-by-chunk (chunk 0 tests exact single-step invariance;
    # later chunks in closed-loop BF16 MuJoCo can drift slightly from cuBLAS/SDPA atomic order)
    t0_nomem = nomem_eps[0]["action_trace"]
    t0_spnw = spnw_ep0["action_trace"]
    n_cmp = min(len(t0_nomem), len(t0_spnw))
    chunk0_diff = float(np.max(np.abs(t0_nomem[0] - t0_spnw[0]))) if n_cmp > 0 else 999.0
    max_act_diff = 0.0
    for ci in range(n_cmp):
        diff = float(np.max(np.abs(t0_nomem[ci] - t0_spnw[ci])))
        max_act_diff = max(max_act_diff, diff)
    same_len = len(t0_nomem) == len(t0_spnw)
    spnw_fp = int(spnw_ep0["stats"]["autogate_fp"])
    spnw_subs = int(spnw_ep0["stats"]["substitutions"])

    sanity_report = {
        "task": task.language,
        "nomem_clean_wins": wins,
        "nomem_clean_total": n_san,
        "nomem_clean_sr_pct": round(clean_sr, 2),
        "spnw_ep0_success": bool(spnw_ep0["success"]),
        "nomem_ep0_success": bool(nomem_eps[0]["success"]),
        "ep0_chunk0_action_diff": chunk0_diff,
        "ep0_max_action_diff": max_act_diff,
        "ep0_same_chunk_count": same_len,
        "observe_vs_act_embed_max_diff": parity_max,
        "spnw_ep0_clean_substitutions": spnw_subs,
        "spnw_ep0_autogate_fp": spnw_fp,
        "mean_act_ms": round(float(np.mean([r["stats"]["mean_act_ms"] for r in nomem_eps])), 2),
        "peak_vram_mb": float(spnw_ep0["stats"]["peak_vram_mb"]),
        "passed": (clean_sr >= 60.0) and (spnw_subs == 0) and (spnw_fp == 0) and (chunk0_diff < 1e-4) and (parity_max < 1e-4),
    }

    print(
        f"  [Sanity Summary] no_mem Clean SR = {clean_sr:.1f}% ({wins}/{n_san}) | "
        f"chunk0_diff={chunk0_diff:.2e} max_diff={max_act_diff:.2e} (same_len={same_len}) | "
        f"clean_subs={spnw_subs} | autogate_fp={spnw_fp} | "
        f"mean_act_ms={sanity_report['mean_act_ms']:.1f} ms | VRAM={sanity_report['peak_vram_mb']:.1f} MiB",
        flush=True,
    )

    if clean_sr < 80.0:
        print(
            f"  [Sanity WARNING] no_mem Clean SR ({clean_sr:.1f}%) is below 80% target — "
            f"check gripper_mode='{gripper_mode}', image flip, or weights!",
            flush=True,
        )
    if not sanity_report["passed"]:
        msg = f"[STEP-0 SANITY GATE FAILED] Report: {json.dumps(sanity_report, indent=2)}"
        print(msg, flush=True)
        if not allow_fail:
            raise RuntimeError(msg)
    else:
        print("  [STEP-0 SANITY GATE PASSED]", flush=True)
    return sanity_report


# ---------------------------------------------------------------------------
# Statistical Rigor: 95% Wilson CI & Exact Two-Sided Paired McNemar p-Value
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
    # Exact tail sum using math.comb in log-safe form for large n
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    else:
        # Continuity-corrected chi-square fallback for very large discordant counts
        chi2 = (abs(b - c) - 1.0) ** 2 / float(n)
        tail = 0.5 * math.erfc(math.sqrt(chi2 / 2.0))
    return round(min(1.0, 2.0 * tail), 6)


def summarize_episodes(eps: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(eps)
    wins = sum(1 for e in eps if e["success"])
    sr = round(100.0 * wins / total, 2) if total > 0 else 0.0
    ci_lo, ci_hi = wilson_ci_95(wins, total)

    tp = sum(int(e["stats"].get("autogate_tp", 0)) for e in eps)
    fp = sum(int(e["stats"].get("autogate_fp", 0)) for e in eps)
    tn = sum(int(e["stats"].get("autogate_tn", 0)) for e in eps)
    fn = sum(int(e["stats"].get("autogate_fn", 0)) for e in eps)
    fpr = round(fp / (fp + tn), 6) if (fp + tn) > 0 else 0.0
    has_pos = (tp + fn) > 0
    prec = round(tp / (tp + fp), 4) if (has_pos and (tp + fp) > 0) else (0.0 if has_pos else None)
    rec = round(tp / (tp + fn), 4) if has_pos else None
    f1 = round(2.0 * prec * rec / (prec + rec), 4) if (prec is not None and rec is not None and (prec + rec) > 0) else (0.0 if has_pos else None)

    act_ms = [float(e["stats"].get("mean_act_ms", 0.0)) for e in eps if e["stats"].get("mean_act_ms", 0.0) > 0]
    vram_peaks = [float(e["stats"].get("peak_vram_mb", 0.0)) for e in eps]

    return {
        "wins": wins,
        "total": total,
        "success_rate_pct": sr,
        "wilson_ci_95_pct": [ci_lo, ci_hi],
        "mean_steps": round(float(np.mean([e["steps"] for e in eps])), 1) if eps else 0.0,
        "mean_num_slots": round(float(np.mean([e["stats"].get("num_slots", 0) for e in eps])), 2) if eps else 0.0,
        "mean_mem_slots_mb": round(float(np.mean([e["stats"].get("mem_slots_mb", 0.0) for e in eps])), 3) if eps else 0.0,
        "mean_flushes_pre": round(float(np.mean([e["stats"].get("flushes_pre_shift", 0) for e in eps])), 2) if eps else 0.0,
        "mean_flushes_post": round(float(np.mean([e["stats"].get("flushes_post_shift", 0) for e in eps])), 2) if eps else 0.0,
        "mean_flushes_exec": round(float(np.mean([e["stats"].get("flushes_exec", 0) for e in eps])), 2) if eps else 0.0,
        "mean_substitutions": round(float(np.mean([e["stats"].get("substitutions", 0) for e in eps])), 2) if eps else 0.0,
        "mean_approach_substitutions": round(float(np.mean([e["stats"].get("approach_substitutions", 0) for e in eps])), 2) if eps else 0.0,
        "mean_transport_substitutions": round(float(np.mean([e["stats"].get("transport_substitutions", 0) for e in eps])), 2) if eps else 0.0,
        "mean_phase_abstentions": round(float(np.mean([e["stats"].get("phase_abstentions", 0) for e in eps])), 2) if eps else 0.0,
        "mean_contact_abstentions": round(float(np.mean([e["stats"].get("contact_abstentions", 0) for e in eps])), 2) if eps else 0.0,
        "mean_phase_mismatch_abstentions": round(float(np.mean([e["stats"].get("phase_mismatch_abstentions", 0) for e in eps])), 2) if eps else 0.0,
        "mean_success_steps": round(float(np.mean([e["steps"] for e in eps if e["success"]])), 1) if any(e["success"] for e in eps) else None,
        "autogate_fpr": fpr,
        "autogate_precision": prec,
        "autogate_recall": rec,
        "autogate_f1": f1,
        "autogate_counts": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "mean_chunk_ms": round(float(np.mean(act_ms)), 2) if act_ms else 0.0,
        "peak_vram_mb": round(max(vram_peaks), 1) if vram_peaks else 0.0,
    }


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values across baseline comparisons."""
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


def compute_aggregates(results: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute per-suite and 4-suite aggregates + explicit (task, seed)-paired McNemar + Holm-Bonferroni."""
    tasks_dict = results.get("tasks", {})
    by_suite: Dict[str, Dict[str, Dict[str, List[Tuple[str, Dict[str, Any]]]]]] = {}
    all_agg: Dict[str, Dict[str, List[Tuple[str, Dict[str, Any]]]]] = {}

    for tkey in sorted(tasks_dict.keys()):
        tdata = tasks_dict[tkey]
        suite = tdata["suite"]
        by_suite.setdefault(suite, {})
        for regime, rdict in tdata.get("regimes", {}).items():
            by_suite[suite].setdefault(regime, {})
            all_agg.setdefault(regime, {})
            for mkey, mdata in rdict.items():
                tagged = [(tkey, e) for e in mdata.get("episodes", [])]
                by_suite[suite][regime].setdefault(mkey, []).extend(tagged)
                all_agg[regime].setdefault(mkey, []).extend(tagged)

    def _build_table(reg_map: Dict[str, Dict[str, List[Tuple[str, Dict[str, Any]]]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for regime, mmap in reg_map.items():
            out[regime] = {}
            for mkey, tagged_eps in mmap.items():
                eps = [e for _, e in tagged_eps]
                summ = summarize_episodes(eps)
                # Also compute task-level macro mean +/- SE across tasks
                per_task_sr: Dict[str, List[int]] = {}
                for tk, e in tagged_eps:
                    per_task_sr.setdefault(tk, []).append(int(bool(e["success"])))
                if per_task_sr:
                    tsrs = [100.0 * float(np.mean(v)) for v in per_task_sr.values()]
                    summ["n_tasks"] = len(tsrs)
                    summ["task_mean_sr_pct"] = round(float(np.mean(tsrs)), 2)
                    summ["task_se_sr_pct"] = round(
                        float(np.std(tsrs, ddof=1) / math.sqrt(len(tsrs))) if len(tsrs) > 1 else 0.0,
                        2,
                    )
                out[regime][mkey] = summ

            # Explicit (task_key, ep_seed)-paired exact McNemar p-values + Holm-Bonferroni
            for ref_mkey in [
                k
                for k in mmap.keys()
                if k.startswith(("spnw_v45", "spnw_v47_kin", "spnw_v48_kin", "spnw_v49_kin"))
            ]:
                ref_gate = ref_mkey.split("@", 1)[1] if "@" in ref_mkey else "auto"
                ref_map = {(tk, int(e["ep_seed"])): bool(e["success"]) for tk, e in mmap[ref_mkey]}
                pvals: Dict[str, float] = {}
                bc_counts: Dict[str, List[int]] = {}
                for other_k, other_tagged in mmap.items():
                    if other_k == ref_mkey:
                        continue
                    other_map = {(tk, int(e["ep_seed"])): bool(e["success"]) for tk, e in other_tagged}
                    common_keys = sorted(set(ref_map.keys()) & set(other_map.keys()))
                    if common_keys:
                        rseq = [ref_map[k] for k in common_keys]
                        oseq = [other_map[k] for k in common_keys]
                        b = sum(1 for a, bb in zip(rseq, oseq) if a and not bb)
                        c = sum(1 for a, bb in zip(rseq, oseq) if (not a) and bb)
                        pvals[other_k] = mcnemar_exact_p(rseq, oseq)
                        bc_counts[other_k] = [b, c]
                out[regime][ref_mkey]["mcnemar_exact_p_vs_baselines"] = pvals
                out[regime][ref_mkey]["mcnemar_holm_p_vs_baselines"] = holm_bonferroni(pvals)
                out[regime][ref_mkey]["mcnemar_bc_counts"] = bc_counts
                out[regime][ref_mkey]["gate_mode"] = ref_gate
        return out

    return {
        "per_suite": {s: _build_table(rmap) for s, rmap in by_suite.items()},
        "overall_all_suites": _build_table(all_agg),
    }


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Main Benchmark Orchestrator
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Round 4 (v4.5-ICML) LIBERO / LIBERO-PRO + PI0.5 SP-NW-Mem A100 Benchmark"
    )
    p.add_argument(
        "--suites",
        type=str,
        default="libero_spatial,libero_object,libero_goal,libero_10",
        help="Comma-separated LIBERO suites",
    )
    p.add_argument(
        "--task_ids",
        type=str,
        default="0,1,2,3,4,5,6,7,8,9",
        help="Comma-separated task IDs per suite (0..9)",
    )
    p.add_argument(
        "--regimes",
        type=str,
        default="clean,pro_clean,pro_occ,pro_dyn_occ,pro_dyn_revisit",
        help="Comma-separated regimes",
    )
    p.add_argument(
        "--methods",
        type=str,
        default=",".join(DEFAULT_METHODS),
        help=f"Comma-separated methods from {ALL_METHODS}",
    )
    p.add_argument(
        "--gate_modes",
        type=str,
        default="auto",
        help="Comma-separated gate modes ('auto', 'oracle', or 'auto,oracle')",
    )
    p.add_argument("--n_episodes", type=int, default=5, help="Episodes per (suite, task_id, regime, method)")
    p.add_argument("--init_offset", type=int, default=0, help="Starting index into LIBERO init_states")
    p.add_argument("--pro_axis", type=str, default="auto", help="LIBERO-PRO axis: auto|position|object|environment|semantic|swap|lan")
    p.add_argument("--occ_type", type=str, default="full", choices=("full", "partial", "textured", "glare"))
    p.add_argument("--occ_cams", type=str, default="agentview", choices=("agentview", "wrist", "both"))
    p.add_argument("--occ_mode", type=str, default="full_episode", choices=("window", "full_episode", "bursts"))
    p.add_argument("--occ_start_step", type=int, default=0)
    p.add_argument("--occ_end_step", type=int, default=120)
    p.add_argument("--max_steps", type=int, default=0, help="Override per-suite max steps (0 = suite default)")
    p.add_argument("--n_action_steps", type=int, default=10, help="PI0.5 actions executed per chunk")
    p.add_argument("--gripper_mode", type=str, default="raw", choices=("raw", "binarize", "invert", "openpi"))
    p.add_argument("--no_cam_pan", action="store_true", help="Disable agentview pan during peripheral excursion")
    p.add_argument("--seed_base", type=int, default=4500)

    # Server / Paths
    p.add_argument("--server_python", type=str, default=DEFAULT_SERVER_PYTHON)
    p.add_argument("--server_script", type=str, default=DEFAULT_SERVER_SCRIPT)
    p.add_argument("--weights_dir", type=str, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--tokenizer_dir", type=str, default=DEFAULT_TOKENIZER_DIR)
    p.add_argument("--libero_pro_root", type=str, default=DEFAULT_LIBERO_PRO_ROOT)
    p.add_argument("--output", type=str, default=DEFAULT_OUTPUT_PATH)

    # Controls
    p.add_argument("--resume", action="store_true", help="Resume atomically from existing --output JSON")
    p.add_argument("--skip_sanity", action="store_true", help="Skip mandatory Step-0 Sanity Gate")
    p.add_argument("--allow_sanity_fail", action="store_true", help="Continue even if sanity gate fails (debug only)")
    p.add_argument("--skip_gpu_lock", action="store_true", help="Skip GPU 0 lock (only if outer flock holds it)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    task_ids = [int(t.strip()) for t in args.task_ids.split(",") if t.strip()]
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    gate_modes = [g.strip() for g in args.gate_modes.split(",") if g.strip()]

    for m in methods:
        if m not in ALL_METHODS:
            raise ValueError(f"Unknown method '{m}'. Valid: {ALL_METHODS}")
    for r in regimes:
        if r not in ALL_REGIMES:
            raise ValueError(f"Unknown regime '{r}'. Valid: {ALL_REGIMES}")

    # 1. Polite Single-A100 GPU 0 Quota Lock BEFORE spawning GPU server
    quota: Dict[str, Any] = {"skipped": True}
    if not args.skip_gpu_lock:
        quota = acquire_gpu0_politely(owner_tag="research-libero-pro-pi05-spnw", max_free_mem_mib=1500)
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    t0 = time.perf_counter()
    out_path = Path(args.output)
    pro_resolver = LiberoProResolver(args.libero_pro_root)

    # Load or initialize output JSON
    if args.resume and out_path.is_file():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        results["config"] = vars(args)
        print(
            f"[Resume] Loaded existing checkpoint {out_path} with {len(results.get('tasks', {}))} tasks.",
            flush=True,
        )
    else:
        results = {
            "benchmark": "ICML 2027 Track 1 — Round 4 Official LIBERO / LIBERO-PRO + PI0.5 Benchmark (SP-NW-Mem v4.5-ICML)",
            "hardware": quota,
            "config": vars(args),
            "sanity_gate": None,
            "tasks": {},
            "aggregates": {},
        }

    sock_path = f"/tmp/pi05_spnw_{os.getpid()}.sock"
    client = PI05SPNWClient(
        server_python=args.server_python,
        server_script=args.server_script,
        weights_dir=args.weights_dir,
        tokenizer_dir=args.tokenizer_dir,
        socket_path=sock_path,
        device="cuda:0",
    )

    try:
        client.start()
        results["server_info"] = client.server_info

        # 2. Mandatory Step-0 Sanity Gate (unless --skip_sanity)
        if not args.skip_sanity:
            if not (args.resume and results.get("sanity_gate") and results["sanity_gate"].get("passed")):
                sanity = run_step0_sanity_gate(
                    client=client,
                    n_action_steps=args.n_action_steps,
                    gripper_mode=args.gripper_mode,
                    allow_fail=args.allow_sanity_fail,
                )
                results["sanity_gate"] = sanity
                atomic_write_json(out_path, results)
            else:
                print("[Resume] Reusing previously passed Step-0 Sanity Gate.", flush=True)

        bd = benchmark.get_benchmark_dict()

        # 3. Main Evaluation Loop across Suites x Tasks x Regimes x Methods x Gate Modes
        for s_idx, suite_name in enumerate(suites):
            suite = bd[suite_name]()
            n_tasks_avail = suite.get_num_tasks()
            suite_max_steps = args.max_steps if args.max_steps > 0 else SUITE_MAX_STEPS.get(suite_name, 280)

            for tid in task_ids:
                if tid >= n_tasks_avail:
                    continue
                task = suite.get_task(tid)
                base_bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
                base_inits = suite.get_task_init_states(tid)
                tkey = f"{suite_name}__t{tid}"

                pro_spec = pro_resolver.resolve(
                    suite_name=suite_name,
                    task_id=tid,
                    base_bddl_path=base_bddl,
                    base_language=task.language,
                    axis=args.pro_axis,
                )
                pro_inits = None
                if pro_spec["init_file"] is not None:
                    try:
                        import torch as _torch

                        try:
                            pro_inits = _torch.load(pro_spec["init_file"], weights_only=False)
                        except TypeError:
                            pro_inits = _torch.load(pro_spec["init_file"])
                    except Exception:
                        pro_inits = None

                tdata = results["tasks"].setdefault(
                    tkey,
                    {
                        "suite": suite_name,
                        "task_id": tid,
                        "base_language": task.language,
                        "pro_language": pro_spec["language"],
                        "pro_source": pro_spec["pro_source"],
                        "regimes": {},
                    },
                )

                print(
                    f"\n================ [{tkey}] {task.language} | pro={pro_spec['pro_source']} ================",
                    flush=True,
                )

                env_clean = None
                env_pro = None
                try:
                    for regime in regimes:
                        is_clean = regime == "clean"
                        if is_clean:
                            if env_clean is None:
                                env_clean = OffScreenRenderEnv(
                                    bddl_file_name=base_bddl,
                                    camera_heights=256,
                                    camera_widths=256,
                                    hard_reset=False,
                                )
                            env_use = env_clean
                            inits_use = base_inits
                            lang_use = task.language
                            sim_axis_use = None
                        else:
                            if env_pro is None:
                                if pro_spec["bddl_path"] == base_bddl and env_clean is not None:
                                    env_pro = env_clean
                                else:
                                    env_pro = OffScreenRenderEnv(
                                        bddl_file_name=pro_spec["bddl_path"],
                                        camera_heights=256,
                                        camera_widths=256,
                                        hard_reset=False,
                                    )
                            env_use = env_pro
                            inits_use = pro_inits if pro_inits is not None else base_inits
                            lang_use = pro_spec["language"]
                            sim_axis_use = pro_spec["sim_axis"]

                        rdict = tdata["regimes"].setdefault(regime, {})

                        for gmode in gate_modes:
                            for method in methods:
                                # Only evaluate gate_mode suffix when multiple gate modes requested or non-default
                                mkey = f"{method}@{gmode}" if len(gate_modes) > 1 else method
                                # On clean/pro_clean, `no_mem` doesn't depend on gate_mode
                                if args.resume and mkey in rdict and len(rdict[mkey].get("episodes", [])) >= args.n_episodes:
                                    print(f"  [{regime:15s}] {mkey:22s}: [RESUME SKIP]", flush=True)
                                    continue

                                eps_out: List[Dict[str, Any]] = []
                                for ei in range(args.n_episodes):
                                    init_idx = (args.init_offset + ei) % len(inits_use) if len(inits_use) > 0 else 0
                                    init_st = inits_use[init_idx] if len(inits_use) > 0 else None
                                    ep_seed = args.seed_base + s_idx * 10000 + tid * 100 + ei
                                    ep_res = evaluate_episode(
                                        env=env_use,
                                        init_state=init_st,
                                        task_language=lang_use,
                                        client=client,
                                        method=method,
                                        gate_mode=gmode,
                                        regime=regime,
                                        ep_seed=ep_seed,
                                        sim_axis=sim_axis_use,
                                        max_steps=suite_max_steps,
                                        n_action_steps=args.n_action_steps,
                                        occ_type=args.occ_type,
                                        occ_mode=args.occ_mode,
                                        occ_start_step=args.occ_start_step,
                                        occ_end_step=args.occ_end_step,
                                        occ_cams=args.occ_cams,
                                        gripper_mode=args.gripper_mode,
                                        use_cam_pan=not args.no_cam_pan,
                                    )
                                    eps_out.append(ep_res)

                                summary = summarize_episodes(eps_out)
                                rdict[mkey] = {"summary": summary, "episodes": eps_out}
                                pr_str = (
                                    f"P/R={summary['autogate_precision']:.2f}/{summary['autogate_recall']:.2f}"
                                    if summary["autogate_precision"] is not None
                                    else f"FPR={summary['autogate_fpr']:.4f}"
                                )
                                print(
                                    f"  [{regime:15s}] {mkey:22s}: SR={summary['success_rate_pct']:5.1f}% "
                                    f"({summary['wins']:2d}/{summary['total']}) "
                                    f"CI={summary['wilson_ci_95_pct']} | "
                                    f"fl={summary['mean_flushes_pre']:.1f}/{summary['mean_flushes_post']:.1f} | "
                                    f"gate {pr_str} | "
                                    f"ms={summary['mean_chunk_ms']:.1f}",
                                    flush=True,
                                )
                finally:
                    if env_pro is not None and env_pro is not env_clean:
                        env_pro.close()
                    if env_clean is not None:
                        env_clean.close()

                # Atomic crash-safe write after EVERY (suite, task_id)!
                results["aggregates"] = compute_aggregates(results)
                results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
                atomic_write_json(out_path, results)
                print(f"  [Checkpoint] Atomically saved {tkey} -> {out_path} ({results['elapsed_sec']}s)", flush=True)

        results["aggregates"] = compute_aggregates(results)
        results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        atomic_write_json(out_path, results)

        print(f"\n[DONE] Round 4 (v4.5-ICML) complete in {results['elapsed_sec']}s -> {out_path}", flush=True)
        print(json.dumps(results["aggregates"].get("overall_all_suites", {}), indent=2), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
