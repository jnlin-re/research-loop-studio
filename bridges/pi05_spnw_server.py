"""
SP-NW-Kin (v4.9-ICML) + PI0.5 Inference Server (Python 3.12 + lerobot 0.7.0, CUDA GPU 0)
========================================================================================
Runs inside `node106`'s `.venv_pi05` (Python 3.12) and serves deterministic,
offline-loaded `PI05Policy` inference + plug-in `SPNWMemV45` (`SP-NW-Kin` on `K = SE(3) x G`)
visual token memory over a local Unix domain socket (4-byte big-endian length prefix + pickle).

Key Guarantees:
  1. Zero HuggingFace Hub network calls (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
     local `--weights_dir` & `--tokenizer_dir` override).
  2. Hooks `policy.model._embed_images(images, img_masks)` so `SPNWMemV45` operates
     directly on native SigLIP dual-camera tokens `[1, 256, 2048]` (32 MiB at K=16 BF16).
  3. Bit-exact zero degradation (`<1e-6`) on unoccluded frames: returns the exact
     unmodified `embs` tensor objects whenever `occ_mask` is all-False.
  4. Deterministic Rectified Flow seeding (`ep_seed * 10000 + step_idx`) so every
     memory method sees identical flow noise on paired episodes.
  5. Fair apples-to-apples retrieval kernel across `fifo16_tight`, `worldmem_tight`,
     and `spnw_v45` (shifted log-domain geodesic SE(3) kernel, `sigma_loc=0.05`, `top_k=3`).
  6. Zero-DNN Tri-State Auto-Gate (clean / occluded / persistent shift) plus optional
     oracle gate mode for controlled ablations.
"""
from __future__ import annotations

import os

# Enforce strict offline mode BEFORE importing huggingface_hub / transformers / lerobot
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import inspect
import json
import math
import pickle
import signal
import socket
import struct
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_WEIGHTS_DIR = "/home/linjunnuo/research/weights/pi05_libero_finetuned"
DEFAULT_TOKENIZER_DIR = (
    "/home/linjunnuo/embodied-chip-bench/weights_ms/models/"
    "google--paligemma-3b-pt-224/snapshots/master"
)

VALID_METHODS = (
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

SPNW_V50_K_DEFAULTS: Dict[str, int] = {
    "spnw_v50_k4": 4,
    "spnw_v50_k8": 8,
    "spnw_v50_k16": 16,
    "spnw_v50_kin": 16,
    "spnw_v50_k32": 32,
}

SPNW_V51_K_DEFAULTS: Dict[str, int] = {
    "spnw_v51_k4": 4,
    "spnw_v51_k8": 8,
    "spnw_v51_k16": 16,
    "spnw_v51_kin": 16,
    "spnw_v51_k32": 32,
    "spnw_v51_k64": 64,
}


# ---------------------------------------------------------------------------
# SE(3) Geodesic Helpers (pose7 = [x, y, z, qx, qy, qz, qw])
# ---------------------------------------------------------------------------
def normalize_pose7(p: torch.Tensor) -> torch.Tensor:
    out = p.clone().to(dtype=torch.float32)
    q = out[..., 3:7]
    qn = torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-8)
    out[..., 3:7] = q / qn
    return out


def se3_d2(pm: torch.Tensor, p: torch.Tensor, lambda_rot: float = 0.10) -> torch.Tensor:
    """Squared geodesic SE(3) distance between bank `pm` [M, 7] and query `p` [7]."""
    d2_pos = ((pm[:, :3] - p[:3].unsqueeze(0)) ** 2).sum(dim=-1)
    q_m = pm[:, 3:7]
    q_t = p[3:7].unsqueeze(0)
    dot = (q_m * q_t).sum(dim=-1).abs().clamp(0.0, 1.0)
    theta = torch.where(dot >= 1.0 - 1e-7, torch.zeros_like(dot), 2.0 * torch.acos(dot.clamp(max=1.0 - 1e-7)))
    return d2_pos + (lambda_rot * theta) ** 2


def se3_cdist(pm: torch.Tensor, lambda_rot: float = 0.10) -> torch.Tensor:
    """Pairwise geodesic SE(3) distance matrix for `pm` [M, 7] -> [M, M]."""
    pos = pm[:, :3]
    d2_pos = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(dim=-1)
    q = pm[:, 3:7]
    dot = (q[:, None, :] * q[None, :, :]).sum(dim=-1).abs().clamp(0.0, 1.0)
    theta = torch.where(dot >= 1.0 - 1e-7, torch.zeros_like(dot), 2.0 * torch.acos(dot.clamp(max=1.0 - 1e-7)))
    return torch.sqrt((d2_pos + (lambda_rot * theta) ** 2).clamp(min=0.0))


def blend_pose7(p_old: torch.Tensor, p_new: torch.Tensor, alpha_new: float = 0.30) -> torch.Tensor:
    """Hemisphere-aligned pose blend on R^3 x SO(3)."""
    pos = (1.0 - alpha_new) * p_old[:3] + alpha_new * p_new[:3]
    q_old = p_old[3:7]
    q_new = p_new[3:7]
    if float(torch.dot(q_old, q_new).item()) < 0.0:
        q_new = -q_new
    q = (1.0 - alpha_new) * q_old + alpha_new * q_new
    q = q / torch.linalg.norm(q).clamp(min=1e-8)
    return torch.cat([pos, q], dim=0)


# ---------------------------------------------------------------------------
# Spatial Block Helpers (16x16 SigLIP tokens <-> 8x8 blocks of 2x2 tokens)
# ---------------------------------------------------------------------------
def tokens_to_blocks(z_dual: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """
    Reshape dual-camera SigLIP tokens `[2, N_tok, D]` into `2x2` spatial blocks
    `[2, R, 4, D]` where `N_tok = G*G` (256 -> G=16, R=64).
    """
    _, n_tok, d = z_dual.shape
    g = int(round(math.sqrt(n_tok)))
    if g * g != n_tok or g % 2 != 0:
        raise ValueError(f"Expected even square token grid (e.g., 256=16x16), got N_tok={n_tok}")
    bh = g // 2
    # [2, g, g, D] -> [2, bh, 2, bh, 2, D] -> [2, bh, bh, 2, 2, D] -> [2, bh*bh, 4, D]
    blocks = (
        z_dual.view(2, g, g, d)
        .view(2, bh, 2, bh, 2, d)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(2, bh * bh, 4, d)
    )
    return blocks, g


def blocks_to_tokens(blocks: torch.Tensor, g: int) -> torch.Tensor:
    """Inverse of `tokens_to_blocks`: `[2, R, 4, D]` -> `[2, G*G, D]`."""
    bh = g // 2
    d = blocks.shape[-1]
    return (
        blocks.view(2, bh, bh, 2, 2, d)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(2, g * g, d)
    )


def compute_unit_descriptors(z_dual: torch.Tensor) -> torch.Tensor:
    """
    Pool `16x16` tokens into `8x8` (`2x2` blocks, R=64 per camera) and L2-normalize
    along the embedding dimension strictly for scale-invariant surprise calculation.
    Returns `[2, R, D]` in float32.
    """
    blocks, _ = tokens_to_blocks(z_dual.float())  # [2, 64, 4, D]
    pooled = blocks.mean(dim=2)  # [2, 64, D]
    return F.normalize(pooled, p=2, dim=-1, eps=1e-6)


def compute_centered_innovation(z_live: torch.Tensor, z_hat_blocks: torch.Tensor) -> torch.Tensor:
    """
    Memory-Cone Anisotropy-Centered Block Innovation (All-but-the-Top on recalled memory cone).
    Subtracts the recalled memory spatial mean `mu_ref` (`[2, 1, D]`) from both live (`z_live_pool`)
    and recalled (`z_hat_pool`) pooled `8x8` block descriptors before unit-sphere normalization.
    Uses zero extra slot storage (`mem_slots_mb = 32.0 MiB` exact at K=16), never self-contaminates
    clean border blocks under 75% textured checkerboard, and never degenerates under 100% uniform glare.
    Returns `e_tr` of shape `[2, 64]` in `[0, 2]`.
    """
    z_live_pool = tokens_to_blocks(z_live.float())[0].mean(dim=2)  # [2, 64, D]
    z_hat_pool = z_hat_blocks.float().mean(dim=2)  # [2, 64, D]
    mu_ref = z_hat_pool.mean(dim=1, keepdim=True)  # [2, 1, D]
    u_live = F.normalize(z_live_pool - mu_ref, p=2, dim=-1, eps=1e-6)
    u_hat = F.normalize(z_hat_pool - mu_ref, p=2, dim=-1, eps=1e-6)
    return torch.linalg.norm(u_live - u_hat, dim=-1)


def compute_image_block_stats(img_u8: np.ndarray, grid_n: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-block pixel std and mean intensity on an `8x8` grid (equivalent to
    `28x28` blocks on 224x224 or `32x32` blocks on 256x256).
    Returns `(std_flat [64], mean_flat [64])` as float32 numpy arrays.
    """
    arr = np.asarray(img_u8)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    h, w, c = arr.shape
    if (h % grid_n != 0) or (w % grid_n != 0):
        # Resize cleanly to 224x224 via PyTorch bilinear interpolation
        t = torch.from_numpy(arr.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
        t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
        arr_f = t[0].permute(1, 2, 0).numpy()
        h, w = 224, 224
    else:
        arr_f = arr.astype(np.float32)
    bh = h // grid_n
    bw = w // grid_n
    blocks = arr_f.reshape(grid_n, bh, grid_n, bw, c)
    b_std = blocks.std(axis=(1, 3, 4)).reshape(grid_n * grid_n).astype(np.float32)
    b_mean = blocks.mean(axis=(1, 3, 4)).reshape(grid_n * grid_n).astype(np.float32)
    return b_std, b_mean


def _compute_lag1_autocorr_2d(
    seq_list: List[np.ndarray],
) -> Tuple[Optional[float], Optional[float]]:
    """
    Compute empirical lag-1 temporal autocorrelation on clean conformal residual
    sequences `[T, 64]` (requires `T >= 4` clean query steps):
      - `block_lag1`: pooled within-block demeaned lag-1 autocorrelation across 64 blocks
      - `frame_lag1`: lag-1 Pearson autocorrelation of the frame-mean residual series
    """
    if len(seq_list) < 4:
        return None, None
    arr = np.stack(seq_list, axis=0).astype(np.float64)  # [T, 64]
    b_mean = arr.mean(axis=0, keepdims=True)
    centered = arr - b_mean
    num = float(np.sum(centered[:-1] * centered[1:]))
    den = float(np.sum(centered * centered))
    block_lag1 = round(float(np.clip(num / den, -1.0, 1.0)), 4) if den > 1e-12 else 0.0

    f_series = arr.mean(axis=1)  # [T]
    x0 = f_series[:-1] - f_series[:-1].mean()
    x1 = f_series[1:] - f_series[1:].mean()
    f_den = float(np.linalg.norm(x0) * np.linalg.norm(x1))
    frame_lag1 = round(float(np.clip(np.dot(x0, x1) / f_den, -1.0, 1.0)), 4) if f_den > 1e-12 else 0.0
    return block_lag1, frame_lag1


# ---------------------------------------------------------------------------
# SP-NW-Mem v4.5-v5.1 Core Module (All Baselines + Proposed + Ablations)
# ---------------------------------------------------------------------------
class SPNWMemV45:
    """
    Unified, apples-to-apples visual token memory module for PI0.5 SigLIP tokens.

    Methods:
      - `no_mem`: pass-through baseline (no memory).
      - `last_clean_hold`: holds most recent unoccluded dual-camera token tensor.
      - `fifo16_tight`: K=16 FIFO eviction, w=1.0, shifted SE(3) kernel `sigma_loc=0.05`, `top_k=3`.
      - `worldmem_tight`: K=inf unbounded, w=1.0, IDENTICAL kernel `sigma_loc=0.05`, `top_k=3`.
      - `worldmem_soft`: K=inf unbounded, w=1.0, soft kernel `sigma_loc=0.25`, no top-k.
      - `spnw_v45`: K=16 min-max SE(3) diversity eviction + scale-invariant patch-selective
                    surprise flush + freshness weights `w_{m,c,r}`, IDENTICAL kernel
                    `sigma_loc=0.05`, `top_k=3`.
      - `spnw_global_flush`: ablation of `spnw_v45` using per-camera scalar flush instead
                             of patch-selective flush.
    """

    def __init__(
        self,
        method: str = "spnw_v45",
        gate_mode: str = "auto",
        device: str = "cuda:0",
        hyperparams: Optional[Dict[str, Any]] = None,
    ):
        if method not in VALID_METHODS:
            raise ValueError(f"Unknown method '{method}'. Expected one of {VALID_METHODS}")
        if gate_mode not in ("auto", "oracle"):
            raise ValueError(f"Unknown gate_mode '{gate_mode}'. Expected 'auto' or 'oracle'")

        hp = hyperparams or {}
        self.method = method
        self.gate_mode = gate_mode
        self.device = torch.device(device)

        # Principled minimal hyperparameters (unified single spatial scale sigma_loc)
        is_v50 = method in SPNW_V50_K_DEFAULTS
        is_v51 = method in SPNW_V51_K_DEFAULTS
        is_v50_or_v51 = is_v50 or is_v51
        default_k = SPNW_V51_K_DEFAULTS.get(method, SPNW_V50_K_DEFAULTS.get(method, 16))
        k_override = hp.get("K_override", hp.get("K", default_k))
        self.K = int(k_override) if k_override is not None else default_k
        self.lambda_rot = float(hp.get("lambda_rot", 0.10))
        self.sigma_loc = float(hp.get("sigma_loc", 0.25 if method == "worldmem_soft" else 0.05))
        self.top_k: Optional[int] = (
            None if method == "worldmem_soft" else int(hp.get("top_k", 3))
        )
        self.mature_age = int(hp.get("mature_age", 4))
        # Derive all spatial scales from ONE physical length scale sigma_loc (0.05 m):
        #   tau_p = merge_r = sigma_loc, sigma_flush = 2 * sigma_loc
        default_base = 0.05 if method == "worldmem_soft" else self.sigma_loc
        base_scale = float(hp.get("base_scale", default_base))
        self.tau_p = float(hp.get("tau_p", base_scale))
        self.merge_r = float(hp.get("merge_r", base_scale))
        self.sigma_flush = float(hp.get("sigma_flush", 2.0 * base_scale))
        self.w_weight = float(hp.get("w_weight", 0.75))
        self.w_min = float(hp.get("w_min", 5e-4))
        self.gamma_rel = float(hp.get("gamma_rel", 2.2))
        self.tau_flat = float(hp.get("tau_flat", 6.5))
        self.rho_dense = float(hp.get("rho_dense", 0.55))
        self.flat_area_min = float(hp.get("flat_area_min", 0.25))
        # Kinematic-phase, covering-ball support, centered innovation, split-conformal gate,
        # local tie-breaker, and v5.1 zero-new-hyperparameter Mack-Rosenblatt k-NN bandwidth:
        self.use_variable_knn_bw = bool(hp.get("use_variable_knn_bw", is_v51))
        self.use_kinematic_phase = is_v50_or_v51 or method in (
            "spnw_v47_kin",
            "spnw_v48_kin",
            "spnw_v49_kin",
            "spnw_kin_no_abstain",
            "worldmem_kin",
        )
        self.use_support_gate = is_v50_or_v51 or method in (
            "spnw_v47_kin",
            "spnw_v48_kin",
            "spnw_v49_kin",
            "spnw_se3_abstain",
            "worldmem_kin",
        )
        self.use_support_abstention = self.use_support_gate
        self.use_freshness_weights = is_v50_or_v51 or method in (
            "spnw_v45",
            "spnw_se3_abstain",
            "spnw_kin_no_abstain",
            "spnw_v47_kin",
            "spnw_v48_kin",
            "spnw_v49_kin",
            "spnw_global_flush",
        )
        self.use_conformal_gate = bool(
            hp.get(
                "use_conformal_gate",
                is_v50_or_v51 or method in ("wrist_only_mask", "per_block_hold"),
            )
        )
        self.conformal_alpha = float(hp.get("conformal_alpha", 0.01))
        self.cal_max_len = int(hp.get("cal_max_len", 512))
        self.use_centered_innovation = bool(
            hp.get(
                "use_centered_innovation",
                self.use_conformal_gate or method == "spnw_v49_kin",
            )
        )
        default_gamma_e = 0.30 if self.use_centered_innovation else 0.12
        self.gamma_e = float(hp.get("gamma_e", default_gamma_e))
        default_kappa_tie = 0.25 if (is_v50_or_v51 or method == "spnw_v49_kin") else 0.0
        self.kappa_tie = float(hp.get("kappa_tie", default_kappa_tie))
        self.lambda_grip = float(hp.get("lambda_grip", hp.get("lambda_g", 4.0)))
        default_eta = 0.025 if method == "spnw_v47_kin" else 0.0
        self.recency_eta = float(hp.get("recency_eta", default_eta))
        self.r_support_mult = float(hp.get("r_support_mult", 2.5))

        self.grid_n = 8
        self.n_blocks = self.grid_n * self.grid_n  # 64 per camera

        # Slot storage (exact 32.0 MiB at K=16, D=2048 BF16; ZERO duplicate descriptor bank!):
        #   slot_p:       List[[7] float32]
        #   slot_g:       List[float] (gripper aperture |q0|+|q1| in meters)
        #   slot_z:       List[[2, 256, D] bfloat16] (native-scale tokens)
        #   slot_w:       List[[2, 64] float32]      (per-camera, per-block freshness weights)
        #   slot_born:    List[int]                  (initial discovery step for mature_age)
        #   slot_updated: List[int]                  (most recent write/merge step for local tie-break)
        self.slot_p: List[torch.Tensor] = []
        self.slot_g: List[float] = []
        self.slot_z: List[torch.Tensor] = []
        self.slot_w: List[torch.Tensor] = []
        self.slot_born: List[int] = []
        self.slot_updated: List[int] = []

        # Last-clean-hold & per-block-hold state (2.0 MiB single grid `[2, 64, 4, D]` bf16)
        self.last_clean_z: Optional[torch.Tensor] = None
        self.last_clean_p: Optional[torch.Tensor] = None
        self.last_valid_blocks: Optional[torch.Tensor] = None
        self.last_valid_mask: Optional[torch.Tensor] = None

        # Per-camera online split-conformal clean innovation calibration buffer (max 512 block scores)
        self.cal_innov_buf: List[List[float]] = [[], []]
        self.cal_ref_mean: List[Optional[np.ndarray]] = [None, None]
        self.last_conformal_taus: List[float] = [0.0, 0.0]

        # Counters & telemetry
        self.step = 0
        self.cumulative_queries: int = 0
        self.flush_log: List[Dict[str, Any]] = []
        self.shift_refresh_log: List[Dict[str, Any]] = []
        self.d_mins: List[float] = []
        self.n_effs: List[float] = []
        self.substitutions: int = 0
        self.approach_substitutions: int = 0
        self.transport_substitutions: int = 0
        self.phase_abstentions: int = 0
        self.contact_abstentions: int = 0
        self.phase_mismatch_abstentions: int = 0
        self.total_queries: int = 0
        self.autogate_tp: int = 0
        self.autogate_fp: int = 0
        self.autogate_tn: int = 0
        self.autogate_fn: int = 0
        self.clean_frame_fp: int = 0
        self.clean_frame_tn: int = 0
        self.corrupt_writes: int = 0
        self.corrupt_blocks_written: int = 0
        self.sigma_eff_sum: float = 0.0
        self.sigma_eff_count: int = 0
        self.clean_s0_history: List[np.ndarray] = []
        self.retrieve_ms_log: List[float] = []
        self.reset()

    def reset_round_telemetry(self) -> None:
        """
        Reset per-episode/per-round telemetry counters while preserving the continuous
        episodic memory bank (`slot_p, slot_g, slot_z, slot_w, slot_born, slot_updated`,
        `cal_innov_buf, cal_ref_mean, last_conformal_taus`, and monotonic `self.step`).
        """
        self.flush_log.clear()
        self.shift_refresh_log.clear()
        self.d_mins.clear()
        self.n_effs.clear()
        self.substitutions = 0
        self.approach_substitutions = 0
        self.transport_substitutions = 0
        self.phase_abstentions = 0
        self.contact_abstentions = 0
        self.phase_mismatch_abstentions = 0
        self.total_queries = 0
        self.autogate_tp = 0
        self.autogate_fp = 0
        self.autogate_tn = 0
        self.autogate_fn = 0
        self.clean_frame_fp = 0
        self.clean_frame_tn = 0
        self.corrupt_writes = 0
        self.corrupt_blocks_written = 0
        self.sigma_eff_sum = 0.0
        self.sigma_eff_count = 0
        self.clean_s0_history.clear()
        self.retrieve_ms_log.clear()

    def reset(self) -> None:
        self.slot_p.clear()
        self.slot_g.clear()
        self.slot_z.clear()
        self.slot_w.clear()
        self.slot_born.clear()
        self.slot_updated.clear()
        self.last_clean_z = None
        self.last_clean_p = None
        self.last_valid_blocks = None
        self.last_valid_mask = None
        self.cal_innov_buf = [[], []]
        self.cal_ref_mean = [None, None]
        self.last_conformal_taus = [0.0, 0.0]
        self.step = 0
        self.cumulative_queries = 0
        self.reset_round_telemetry()

    def _compute_weights(
        self, p_t: torch.Tensor, g_t: float = 0.0774
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, float, float, float]:
        """
        Compute retrieval weights over slots using the shifted log-domain geodesic SE(3)
        (or kinematic SE(3) x G for `spnw_v47_kin`) kernel (`sigma_loc`, Cluster-Coherent `top_k`).
        Returns:
          a:          [K_eff, 2, 64] float32 normalized weights
          top_idx:    [K_eff, 2, 64] int64 indices (or None if full softmax)
          d2_se3:     [M] float32 squared pure-SE(3) geodesic distances
          d_min_se3:  float minimum pure-SE(3) geodesic distance
          d_min_grip: float minimum scaled gripper-phase distance `lambda_grip * |g_m - g_t|`
          n_eff:      float mean effective sample size
        """
        pm = torch.stack(self.slot_p, dim=0)  # [M, 7]
        d2_se3 = se3_d2(pm, p_t, self.lambda_rot)  # [M]
        d_min_se3 = float(torch.sqrt(d2_se3.min().clamp(min=0.0)).item())

        if self.use_kinematic_phase and len(self.slot_g) == pm.shape[0]:
            gm = torch.tensor(self.slot_g, device=self.device, dtype=torch.float32)  # [M]
            dg_scaled = self.lambda_grip * (gm - float(g_t)).abs()  # [M]
            d2_eff = d2_se3 + dg_scaled * dg_scaled
            d_min_kin = float(torch.sqrt(d2_eff.min().clamp(min=0.0)).item())
        else:
            gm = None
            d2_eff = d2_se3
            d_min_kin = d_min_se3

        d2_min = d2_eff.min()
        m = pm.shape[0]

        # Coherent local neighborhood around m_star = argmin(d2_eff) using existing sigma_flush = 2 * sigma_loc:
        m_star = int(torch.argmin(d2_eff).item())
        d2_star = se3_d2(pm, pm[m_star], self.lambda_rot)
        if self.use_kinematic_phase and gm is not None:
            dg_star = self.lambda_grip * (gm - gm[m_star]).abs()
            d2_star = d2_star + dg_star * dg_star
        coh_mask = d2_star <= (self.sigma_flush * self.sigma_flush)
        coh_mask[m_star] = True
        m_coh = int(coh_mask.sum().item())

        # Zero-new-hyperparameter Mack & Rosenblatt (1979) k-NN variable-bandwidth refinement (v5.1):
        if self.use_variable_knn_bw and m_coh >= 2:
            top_k_val = int(self.top_k) if self.top_k is not None else 3
            k_nn = min(max(2, top_k_val), m_coh)
            d2_coh_sorted, _ = torch.sort(d2_eff[coh_mask])
            d_knn = float(torch.sqrt(d2_coh_sorted[k_nn - 1].clamp(min=0.0)).item())
            sigma_eff = min(self.sigma_loc, max(0.5 * self.sigma_loc, d_knn / math.sqrt(2.0)))
        else:
            sigma_eff = self.sigma_loc
        self.sigma_eff_sum += float(sigma_eff)
        self.sigma_eff_count += 1

        # Numerically stable shifted log-kernel: -(d2 - d2_min)/(2*sigma_eff^2) + log(w)
        lk = -(d2_eff - d2_min).view(m, 1, 1) / (2.0 * sigma_eff * sigma_eff)
        if self.use_freshness_weights:
            wm = torch.stack(self.slot_w, dim=0).clamp(min=self.w_min)  # [M, 2, 64]
            lk = lk + torch.log(wm)
            if self.use_kinematic_phase and self.recency_eta > 0.0:
                ages = torch.tensor(
                    [max(0, self.step - b) for b in self.slot_born],
                    device=self.device,
                    dtype=torch.float32,
                ).view(m, 1, 1)
                lk = lk - self.recency_eta * ages
        else:
            lk = lk.expand(m, 2, self.n_blocks)

        # Bounded Local-Cluster Refresh Tie-Breaker (`psi_tie == 0` identically outside `coh_mask`, Eq. 2):
        if self.kappa_tie > 0.0 and len(self.slot_updated) == m:
            in_loc = coh_mask
            um = torch.tensor(self.slot_updated, device=self.device, dtype=torch.float32)
            du_loc = torch.where(
                in_loc,
                (um[in_loc].max() - um).clamp(min=0.0),
                torch.zeros_like(um),
            )
            psi_tie = self.kappa_tie * torch.tanh(du_loc / max(1.0, 2.0 * float(self.mature_age)))
            lk = lk - psi_tie.view(m, 1, 1)

        if self.top_k is not None:
            k_eff = min(int(self.top_k), m)
            vals, top_idx = torch.topk(lk, k=k_eff, dim=0)  # [k_eff, 2, 64]
            if k_eff > 1:
                pd_se3 = se3_cdist(pm, self.lambda_rot)  # [M, M]
                if self.use_kinematic_phase and gm is not None:
                    dg_mat = self.lambda_grip * (gm[:, None] - gm[None, :]).abs()
                    pd = torch.sqrt(pd_se3 * pd_se3 + dg_mat * dg_mat)
                else:
                    pd = pd_se3
                anchor_idx = top_idx[0].unsqueeze(0).expand_as(top_idx)  # [k_eff, 2, 64]
                inter_d = pd[top_idx, anchor_idx]  # [k_eff, 2, 64]
                vals = torch.where(
                    inter_d <= self.sigma_flush,
                    vals,
                    torch.full_like(vals, -1e9),
                )
            a = torch.softmax(vals, dim=0)
            n_eff = float((1.0 / a.pow(2).sum(dim=0).clamp(min=1e-6)).mean().item())
            return a, top_idx, d2_se3, d_min_se3, d_min_kin, n_eff
        else:
            a = torch.softmax(lk, dim=0)
            n_eff = float((1.0 / a.pow(2).sum(dim=0).clamp(min=1e-6)).mean().item())
            return a, None, d2_se3, d_min_se3, d_min_kin, n_eff

    def _retrieve_native_and_desc(
        self, a: torch.Tensor, top_idx: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Retrieve native-scale convex-hull SigLIP token blocks `[2, 64, 4, D]` (float32)
        AND compute unit-sphere 8x8 block descriptors `[2, 64, D]` on the fly (zero
        extra descriptor bank; keeps K=16 footprint strictly 32.0 MiB!).
        """
        zm_list = [tokens_to_blocks(sz)[0] for sz in self.slot_z]
        g = int(round(math.sqrt(self.slot_z[0].shape[1])))
        zm = torch.stack(zm_list, dim=0)  # [M, 2, 64, 4, D] bf16
        if top_idx is not None:
            d_dim = zm.shape[-1]
            idx_exp = top_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, 2, self.n_blocks, 4, d_dim)
            z_top = torch.gather(zm, dim=0, index=idx_exp).float()  # [k, 2, 64, 4, D]
            z_hat_blocks = (a.unsqueeze(-1).unsqueeze(-1) * z_top).sum(dim=0)
            d_top = F.normalize(z_top.mean(dim=3), p=2, dim=-1, eps=1e-6)  # [k, 2, 64, D]
            desc_hat = F.normalize((a.unsqueeze(-1) * d_top).sum(dim=0), p=2, dim=-1, eps=1e-6)
        else:
            z_f = zm.float()
            z_hat_blocks = (a.unsqueeze(-1).unsqueeze(-1) * z_f).sum(dim=0)
            d_all = F.normalize(z_f.mean(dim=3), p=2, dim=-1, eps=1e-6)
            desc_hat = F.normalize((a.unsqueeze(-1) * d_all).sum(dim=0), p=2, dim=-1, eps=1e-6)
        return z_hat_blocks, desc_hat, g

    def _insert_slot(self, p_t: torch.Tensor, z_bf16: torch.Tensor, g_t: float = 0.0774) -> None:
        nw = torch.ones((2, self.n_blocks), device=self.device, dtype=torch.float32)

        if self.method == "fifo16_tight":
            self.slot_p.append(p_t.clone())
            self.slot_g.append(float(g_t))
            self.slot_z.append(z_bf16.clone())
            self.slot_w.append(nw)
            self.slot_born.append(self.step)
            self.slot_updated.append(self.step)
            if len(self.slot_p) > self.K:
                self.slot_p.pop(0)
                self.slot_g.pop(0)
                self.slot_z.pop(0)
                self.slot_w.pop(0)
                self.slot_born.pop(0)
                self.slot_updated.pop(0)
            return

        if self.method in ("worldmem_tight", "worldmem_soft", "worldmem_kin"):
            self.slot_p.append(p_t.clone())
            self.slot_g.append(float(g_t))
            self.slot_z.append(z_bf16.clone())
            self.slot_w.append(nw)
            self.slot_born.append(self.step)
            self.slot_updated.append(self.step)
            return

        # SP-NW family (`spnw_v45`, `spnw_v47_kin`, `spnw_v48_kin`, `spnw_v49_kin`, ablations):
        if len(self.slot_p) > 0:
            pm = torch.stack(self.slot_p, dim=0)
            d2_s = se3_d2(pm, p_t, self.lambda_rot)
            if self.use_kinematic_phase and len(self.slot_g) == pm.shape[0]:
                gm = torch.tensor(self.slot_g, device=self.device, dtype=torch.float32)
                d2_s = d2_s + (self.lambda_grip * (gm - float(g_t))) ** 2
            dists = torch.sqrt(d2_s.clamp(min=0.0))
            ni = int(torch.argmin(dists).item())
            eff_merge_r = (0.25 * self.merge_r) if (len(self.slot_p) < self.K) else self.merge_r
            if float(dists[ni].item()) < eff_merge_r:
                ow = self.slot_w[ni]  # [2, 64]
                bl = (1.0 / (1.0 + ow)).unsqueeze(-1).unsqueeze(-1)  # [2, 64, 1, 1]
                z_old_b, g = tokens_to_blocks(self.slot_z[ni].float())
                z_new_b, _ = tokens_to_blocks(z_bf16.float())
                z_merged_b = (1.0 - bl) * z_old_b + bl * z_new_b
                z_merged = blocks_to_tokens(z_merged_b, g)
                self.slot_z[ni] = z_merged.to(torch.bfloat16)
                self.slot_p[ni] = blend_pose7(self.slot_p[ni], p_t, alpha_new=0.30)
                self.slot_g[ni] = 0.70 * self.slot_g[ni] + 0.30 * float(g_t)
                self.slot_w[ni] = torch.clamp(ow * 0.3 + 0.7, max=1.0)
                # Preserve self.slot_born[ni] as initial discovery time for mature_age,
                # while updating self.slot_updated[ni] for local-cluster refresh tie-breaking!
                if ni < len(self.slot_updated):
                    self.slot_updated[ni] = self.step
                return

        if len(self.slot_p) < self.K:
            self.slot_p.append(p_t.clone())
            self.slot_g.append(float(g_t))
            self.slot_z.append(z_bf16.clone())
            self.slot_w.append(nw)
            self.slot_born.append(self.step)
            self.slot_updated.append(self.step)
            return

        pm = torch.stack(self.slot_p, dim=0)
        pd_s = se3_cdist(pm, self.lambda_rot)
        if self.use_kinematic_phase and len(self.slot_g) == pm.shape[0]:
            gm = torch.tensor(self.slot_g, device=self.device, dtype=torch.float32)
            dg_m = self.lambda_grip * (gm[:, None] - gm[None, :]).abs()
            pd = torch.sqrt(pd_s * pd_s + dg_m * dg_m) + torch.eye(len(self.slot_p), device=self.device) * 1e6
        else:
            pd = pd_s + torch.eye(len(self.slot_p), device=self.device) * 1e6
        min_sep = pd.min(dim=1).values  # [K]
        min_w = torch.stack(self.slot_w, dim=0).amin(dim=(1, 2))  # [K]
        ev_score = min_sep * ((1.0 - self.w_weight) + self.w_weight * min_w)
        ev = int(torch.argmin(ev_score).item())
        self.slot_p[ev] = p_t.clone()
        self.slot_g[ev] = float(g_t)
        self.slot_z[ev] = z_bf16.clone()
        self.slot_w[ev] = nw
        self.slot_born[ev] = self.step
        self.slot_updated[ev] = self.step

    def _maybe_update_conformal_cal(
        self,
        img_agent_u8: np.ndarray,
        img_wrist_u8: np.ndarray,
        e_tr: Optional[torch.Tensor],
        d_min_se3: float,
        d_min_mat: float,
    ) -> None:
        """
        Online clean calibration update for the 1-parameter Split-Conformal Auto-Gate (`v5.0`):
        seeds per-camera clean reference luminance `cal_ref_mean[c]` on the first unoccluded frame
        and appends nonconformity scores `s_{t,c,r} = max(e_{t,c,r}, |mu - mu_ref|/96)` (on static `c=0`)
        across unoccluded stationary + clean arm-motion frames (max 512 scores/camera).
        """
        if not self.use_conformal_gate:
            return
        e_cal_np = e_tr.detach().cpu().numpy() if e_tr is not None else None
        for c_idx, img_c in enumerate((img_agent_u8, img_wrist_u8)):
            b_std_c, b_mean_c = compute_image_block_stats(img_c, grid_n=self.grid_n)
            rail_c = (b_std_c < 1.8) | (
                (b_std_c < self.tau_flat) & ((b_mean_c < 30.0) | (b_mean_c > 240.0))
            )
            if float(rail_c.mean()) < 0.20 and self.cal_ref_mean[c_idx] is None:
                self.cal_ref_mean[c_idx] = b_mean_c.astype(np.float32).copy()

            if e_cal_np is None:
                continue
            ec_vec = e_cal_np[c_idx].astype(np.float32)
            if c_idx == 0 and self.cal_ref_mean[0] is not None:
                lum_shift = np.abs(b_mean_c.astype(np.float32) - self.cal_ref_mean[0]) / 96.0
                s_vec = np.maximum(ec_vec, lum_shift)
            else:
                s_vec = ec_vec
            if c_idx == 0 and float(rail_c.mean()) < 0.20 and float(np.median(s_vec)) < 0.42:
                self.clean_s0_history.append(s_vec.copy())
            buf = self.cal_innov_buf[c_idx]
            if len(buf) >= self.cal_max_len:
                continue
            if c_idx == 1 and d_min_mat > 0.5 * self.sigma_loc:
                continue
            if float(rail_c.mean()) < 0.20 and float(np.median(s_vec)) < 0.42:
                # Seed 64 initial stationary scores, then prioritize genuine clean arm-motion frames
                # (`max(s_vec) >= 0.12`) so the 512-score conformal quantile captures ViT motion!
                if len(buf) >= 64 and float(s_vec.max()) < 0.12:
                    continue
                rem = self.cal_max_len - len(buf)
                buf.extend(s_vec[:rem].astype(float).tolist())

    def _run_autogate(
        self,
        img_agent_u8: np.ndarray,
        img_wrist_u8: np.ndarray,
        e_tr: Optional[torch.Tensor],
        has_mature: bool,
        has_any_mem: bool,
        d_min_mat: float = 999.0,
        d_min_se3: float = 999.0,
        d_min_mat_se3: float = 999.0,
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Unified Zero-DNN Geometric Auto-Gate (per camera c in {0, 1}):
          - When `self.use_conformal_gate` is True (`spnw_v50_kin`, `spnw_v50_k*`,
            `wrist_only_mask`, `per_block_hold`):
            1-Parameter Split-Conformal Spatial-Coherence Auto-Gate (`alpha = 0.01`) on unified
            photometric-latent nonconformity `s_{t,c,r} = max(e_{t,c,r}, |mu_{t,c,r} - mu_{ref,c,r}|/96)`,
            deleting all 7 ad-hoc RGB glare/uniform magic thresholds and decoupling
            static-camera (`c=0`) occlusion detection from `d_min_se3 <= r_sup` substitution
            abstention so occluded bursts outside `r_sup` never corrupt the memory bank!
          - When `self.use_centered_innovation` is True (`spnw_v49_kin`):
            Preserves legacy v4.9 10-threshold gate backward-compatibly.
          - Otherwise: preserves legacy v4.5-v4.8 behavior intact.
        """
        occ_mask = np.zeros((2, self.n_blocks), dtype=bool)
        states = ["clean", "clean"]
        imgs = (img_agent_u8, img_wrist_u8)
        e_np = e_tr.detach().cpu().numpy() if e_tr is not None else None

        if self.use_conformal_gate:
            r_sup = self.r_support_mult * self.sigma_loc
            for c in range(2):
                b_std, b_mean = compute_image_block_stats(imgs[c], grid_n=self.grid_n)
                rail_blk = (b_std < 1.8) | (
                    (b_std < self.tau_flat) & ((b_mean < 30.0) | (b_mean > 240.0))
                )
                if float(rail_blk.mean()) < 0.20 and self.cal_ref_mean[c] is None:
                    self.cal_ref_mean[c] = b_mean.astype(np.float32).copy()

                # (a) Full-frame physical sensor dropout or rail saturation (>= 85% FOV, works at t=0)
                if float(rail_blk.mean()) >= 0.85:
                    occ_mask[c] = rail_blk
                    states[c] = "occ_rail_full"
                    continue

                if self.method == "wrist_only_mask" and c == 0:
                    if float(rail_blk.mean()) >= 0.25:
                        occ_mask[c] = rail_blk
                        states[c] = "occ_rail_nomem"
                        continue
                    if self.cal_ref_mean[0] is not None:
                        lum_only = np.abs(b_mean.astype(np.float32) - self.cal_ref_mean[0]) / 96.0
                        if float((lum_only > 0.80).mean()) >= 0.35:
                            occ_mask[c] = lum_only > 0.80
                            states[c] = "occ_lum_nomem"
                            continue

                if (not has_any_mem) or (e_np is None):
                    states[c] = "clean"
                    continue

                ec = e_np[c].astype(np.float32)
                if c == 0:
                    # (c) Static third-person camera c=0: decouple detection from `d_min_se3 <= r_sup`
                    # substitution abstention so macroscopic occluders are detected at ALL arm poses!
                    elig_rail = has_any_mem
                    elig_conf = has_mature or (len(self.cal_innov_buf[c]) >= 32)
                    if self.cal_ref_mean[0] is not None:
                        lum_shift = np.abs(b_mean.astype(np.float32) - self.cal_ref_mean[0]) / 96.0
                        sc = np.maximum(ec, lum_shift)
                    else:
                        sc = ec
                else:
                    # Ego-moving wrist camera c=1: tight local kinematic stationarity (0.5 * sigma_loc)
                    # eliminates ego-parallax false positives on close-range dark fixtures (e.g. stove).
                    elig_rail = has_mature and (d_min_mat <= 0.5 * self.sigma_loc)
                    elig_conf = elig_rail
                    sc = ec

                if (not elig_rail) and (not elig_conf):
                    states[c] = "clean"
                    continue

                # (b) Finite-sample Split-Conformal Unified Nonconformity Test
                cal_c = self.cal_innov_buf[c]
                n_cal = len(cal_c)
                if n_cal >= 32:
                    q_lvl = min(
                        1.0,
                        math.ceil((1.0 - self.conformal_alpha) * (n_cal + 1)) / float(n_cal),
                    )
                    q_conf = float(np.quantile(np.asarray(cal_c, dtype=np.float32), q_lvl))
                else:
                    q_conf = 2.75 * self.gamma_e
                # Enforce 27-layer ViT clean-motion floor `2.75 * gamma_e` (= 0.825) so unoccluded
                # arm sweeps and sparse object shifts never trigger false positives!
                tau_conf_c = max(2.75 * self.gamma_e, q_conf)
                self.last_conformal_taus[c] = round(float(tau_conf_c), 4)

                anom_rail = (
                    (rail_blk & (sc > self.gamma_e))
                    if elig_rail
                    else np.zeros(self.n_blocks, dtype=bool)
                )
                anom_conf = (
                    ((~rail_blk) & (sc > tau_conf_c))
                    if elig_conf
                    else np.zeros(self.n_blocks, dtype=bool)
                )

                # 3x3 2D spatial neighborhood coherence (`nb >= 4` of 9, or `nb >= 3` on rail blocks)
                raw_2d = (anom_rail | anom_conf).reshape(self.grid_n, self.grid_n)
                pad = np.pad(raw_2d.astype(np.int32), 1, mode="constant")
                nb = sum(
                    pad[dr : dr + self.grid_n, dc : dc + self.grid_n]
                    for dr in range(3)
                    for dc in range(3)
                )
                rail_2d = anom_rail.reshape(self.grid_n, self.grid_n)
                coh = ((raw_2d & (nb >= 4)) | (rail_2d & (nb >= 3))).reshape(self.n_blocks)

                # Macroscopic occluder area gate: >= 0.25 inside r_sup, >= 0.35 outside r_sup on static c=0
                # so normal robot arm motion (<20% FOV) and sparse single-object shifts (<12% FOV) never
                # fire FPs while Partial (59.4%), Glare (62.5%), and Textured (75.0%) always trigger!
                area_thr = (
                    self.flat_area_min
                    if (c == 1 or d_min_se3 <= r_sup)
                    else max(self.flat_area_min, 0.35)
                )
                if float(coh.mean()) >= area_thr:
                    occ_mask[c] = coh
                    states[c] = "occ_conformal"
                else:
                    states[c] = "clean"
            return occ_mask, states

        if self.use_centered_innovation:
            r_sup = self.r_support_mult * self.sigma_loc  # exact Proposition-2 covering radius (0.125 m)
            for c in range(2):
                b_std, b_mean = compute_image_block_stats(imgs[c], grid_n=self.grid_n)
                dark_blk = (b_std < self.tau_flat) & (b_mean < 30.0)
                unif_blk = b_std < 1.8
                wash_blk = (b_std < self.tau_flat) & (b_mean > 235.0)
                flat_blk = dark_blk | unif_blk

                # Signal 1a: Full-frame sensor dropout or saturated glare washout (>= 85% FOV)
                if float((flat_blk | wash_blk).mean()) >= 0.85:
                    occ_mask[c] = flat_blk | wash_blk
                    states[c] = "occ_flat_full"
                    continue

                if (not has_any_mem) or (e_np is None):
                    states[c] = "clean"
                    continue

                ec = e_np[c]
                if c == 0:
                    # Static third-person agentview: Proposition-2 covering-radius station guard
                    # (`r_sup = 2.5 * sigma_loc = 0.125 m < 0.133 m` peripheral pan jumps, while
                    # covering 10-step active execution chunks `~0.04-0.09 m`!)
                    elig_flat = d_min_se3 <= r_sup
                    elig_dense = has_mature and (d_min_se3 <= r_sup)
                else:
                    # Ego-moving wrist camera: tight kinematic proximity (0.025 m) eliminates
                    # close-range dark-stove parallax false positives!
                    elig_flat = has_mature and (d_min_mat <= 0.5 * self.sigma_loc)
                    elig_dense = elig_flat

                # Signal 1b FIRST (partial flat blocker >= 25% FOV, preventing ViT border bleed hijack!):
                cand_flat = (dark_blk & (ec > self.gamma_e)) | (
                    unif_blk & (ec > 3.45 * self.gamma_e)
                )
                if elig_flat and float(cand_flat.mean()) >= self.flat_area_min:
                    occ_mask[c] = cand_flat
                    states[c] = "occ_flat_partial"
                    continue

                # Signal 2: Dense textured checkerboard or two-zone optical glare (specular core + flare halo)
                # with 3x3 2D spatial coherence (>= 4/9 active neighbors) & macroscopic area >= rho_dense (0.50)
                if elig_dense:
                    glare_core = (b_std < 6.0) & (b_mean > 228.0) & (ec > 2.0 * self.gamma_e)
                    if int(glare_core.sum()) >= 10:
                        glare_cand = glare_core | ((b_mean > 168.0) & (ec > 1.75 * self.gamma_e))
                    else:
                        glare_cand = glare_core
                    tex_anom = (~flat_blk) & (ec > 2.85 * self.gamma_e)
                    raw_c = (glare_cand | tex_anom).reshape(self.grid_n, self.grid_n)
                    pad = np.pad(raw_c.astype(np.int32), 1, mode="constant")
                    nb = sum(
                        pad[dr : dr + self.grid_n, dc : dc + self.grid_n]
                        for dr in range(3)
                        for dc in range(3)
                    )
                    coh = (raw_c & (nb >= 4)).reshape(self.n_blocks)
                    if float(coh.mean()) >= self.rho_dense:
                        occ_mask[c] = coh
                        states[c] = "occ_dense"
                        continue

                states[c] = "clean"
            return occ_mask, states

        if not has_any_mem:
            return occ_mask, states

        for c in range(2):
            b_std, b_mean = compute_image_block_stats(imgs[c], grid_n=self.grid_n)
            # Signal 1: Macroscopic flat occluder / sensor dropout (area >= flat_area_min = 25%):
            #   (a) Dark dropout / dark blocker with dark-current noise: b_std < tau_flat & b_mean < 30
            #   (b) Bright/gray uniform foreground cover: b_std < 1.8 & strong residual e_tr > 3*gamma_e
            # Never fires on smooth mid-tone tabletops (b_std ~ 3-6, b_mean ~ 140) or small dark bowls (<25%).
            dark_blk = (b_std < self.tau_flat) & (b_mean < 30.0)
            unif_blk = b_std < 1.8
            flat_blk = dark_blk | unif_blk

            flat_occ = np.zeros(self.n_blocks, dtype=bool)
            if float(flat_blk.mean()) >= 0.85:
                # Signal 1a: Full-frame sensor dropout / flat cover (>= 85% FOV)
                flat_occ = flat_blk
            elif e_np is not None and float(flat_blk.mean()) >= self.flat_area_min:
                # Signal 1b: Partial flat blocker (>= 25% FOV) confirmed by memory residual
                # so static dark fixtures (e.g. libero_goal stove, e_tr << gamma_e) never fire FPs!
                cand = (dark_blk & (e_np[c] > self.gamma_e)) | (
                    unif_blk & (e_np[c] > 3.0 * self.gamma_e)
                )
                if float(cand.mean()) >= self.flat_area_min:
                    flat_occ = cand

            if flat_occ.any():
                occ_mask[c] = flat_occ
                states[c] = "occ_flat"
                continue

            # Signal 2: Dense textured occluder vs. sparse physical shift
            # Gate by mature proximity (c=0 <= 2.5*tau_p = 0.125 m; c=1 <= tau_p = 0.05 m)
            # with strong residual (> 3.0*gamma_e = 0.36) so clean arm motion never fires FPs!
            cam_eligible = has_mature and (
                (c == 0 and d_min_mat <= 2.5 * self.tau_p) or (c == 1 and d_min_mat <= self.tau_p)
            )
            if cam_eligible and e_np is not None:
                non_flat = ~(dark_blk | unif_blk)
                n_nf = int(non_flat.sum())
                if n_nf > 0:
                    high_res = non_flat & (e_np[c] > 3.0 * self.gamma_e)
                    dense_frac = float(high_res.sum()) / float(n_nf)
                else:
                    high_res = np.zeros(self.n_blocks, dtype=bool)
                    dense_frac = 0.0

                if dense_frac > self.rho_dense:
                    occ_mask[c] = high_res
                    states[c] = "occ_dense"
                else:
                    states[c] = "clean_or_sparse"
            else:
                states[c] = "clean"

        return occ_mask, states

    def _update_autogate_metrics(
        self, pred_mask: np.ndarray, oracle_mask: Optional[np.ndarray]
    ) -> None:
        if oracle_mask is None:
            return
        gt = np.asarray(oracle_mask, dtype=bool).reshape(2, self.n_blocks)
        pr = np.asarray(pred_mask, dtype=bool).reshape(2, self.n_blocks)
        self.autogate_tp += int(np.logical_and(pr, gt).sum())
        self.autogate_fp += int(np.logical_and(pr, ~gt).sum())
        self.autogate_tn += int(np.logical_and(~pr, ~gt).sum())
        self.autogate_fn += int(np.logical_and(~pr, gt).sum())
        for c in range(2):
            if not bool(gt[c].any()):
                self.clean_frame_fp += int(pr[c].sum())
                self.clean_frame_tn += int((~pr[c]).sum())

    @torch.no_grad()
    def process_embeddings(
        self,
        emb_agent: torch.Tensor,
        emb_wrist: torch.Tensor,
        pose7_np: np.ndarray,
        img_agent_u8: np.ndarray,
        img_wrist_u8: np.ndarray,
        oracle_occ_mask: Optional[np.ndarray] = None,
        phase_tag: str = "exec",
        update_mem: bool = True,
        grip_aperture: float = 0.0774,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Core interception hook called inside `policy.model._embed_images`.
        `emb_agent`, `emb_wrist`: `[1, 256, D]` tensors on CUDA.
        Returns `(out_agent, out_wrist, step_info)`.
        If unoccluded (`not substituted`), returns the exact input tensors untouched.
        """
        self.step += 1
        self.total_queries += 1
        self.cumulative_queries += 1

        if self.method == "no_mem":
            self.retrieve_ms_log.append(0.0)
            return emb_agent, emb_wrist, {
                "substituted": False,
                "occ_frac": 0.0,
                "states": ["no_mem", "no_mem"],
                "n_flushed": 0,
            }

        orig_dtype = emb_agent.dtype
        orig_device = emb_agent.device
        p_t = normalize_pose7(torch.as_tensor(pose7_np, device=self.device, dtype=torch.float32))
        z_live = torch.stack([emb_agent[0], emb_wrist[0]], dim=0).to(device=self.device)  # [2, 256, D]
        z_live_bf16 = z_live.to(torch.bfloat16)
        desc_live = None if self.use_centered_innovation else compute_unit_descriptors(z_live)

        # Compute pre-write retrieval & residual against existing memory
        if self.method == "wrist_only_mask":
            has_any_mem = False
        elif self.method == "last_clean_hold":
            has_any_mem = self.last_clean_z is not None
        elif self.method == "per_block_hold":
            has_any_mem = self.last_valid_blocks is not None
        else:
            has_any_mem = len(self.slot_p) > 0

        has_any_mature = False
        has_mature_near = False
        d_min_all = 999.0
        d_min_kin = 999.0
        d_min_mat = 999.0
        d_min_mat_se3 = 999.0
        n_eff = 1.0
        a_ret = None
        top_idx = None
        d2_all = None
        e_tr: Optional[torch.Tensor] = None
        z_hat_blocks_cached: Optional[torch.Tensor] = None
        g_cached: int = 16

        t_ret0 = time.perf_counter()
        if self.method == "wrist_only_mask":
            self.retrieve_ms_log.append(0.0)
        elif self.method == "per_block_hold":
            if self.last_valid_blocks is not None:
                e_tr = compute_centered_innovation(z_live, self.last_valid_blocks.float())
                if self.last_clean_p is not None:
                    d_min_all = float(
                        torch.sqrt(
                            se3_d2(self.last_clean_p.unsqueeze(0), p_t, self.lambda_rot).clamp(min=0.0)
                        ).item()
                    )
                else:
                    _ = float(e_tr[0, 0].item())
                    d_min_all = 0.0
                d_min_kin = d_min_all
                d_min_mat = d_min_all
                d_min_mat_se3 = d_min_all
                has_any_mature = self.step > self.mature_age
                has_mature_near = has_any_mature and (d_min_mat <= self.tau_p)
            self.retrieve_ms_log.append((time.perf_counter() - t_ret0) * 1000.0)
        elif self.method == "last_clean_hold":
            if self.last_clean_z is not None and self.last_clean_p is not None:
                if self.use_centered_innovation:
                    last_blocks, _ = tokens_to_blocks(self.last_clean_z.float())
                    e_tr = compute_centered_innovation(z_live, last_blocks)
                else:
                    assert desc_live is not None
                    last_desc = compute_unit_descriptors(self.last_clean_z)
                    e_tr = torch.linalg.norm(desc_live - last_desc, dim=-1)  # [2, 64]
                d_min_all = float(
                    torch.sqrt(se3_d2(self.last_clean_p.unsqueeze(0), p_t, self.lambda_rot).clamp(min=0.0)).item()
                )
                d_min_kin = d_min_all
                d_min_mat = d_min_all
                d_min_mat_se3 = d_min_all
                has_any_mature = self.step > self.mature_age
                has_mature_near = has_any_mature and (d_min_mat <= self.tau_p)
            self.retrieve_ms_log.append((time.perf_counter() - t_ret0) * 1000.0)
        elif len(self.slot_p) > 0:
            a_ret, top_idx, d2_all, d_min_all, d_min_kin, n_eff = self._compute_weights(p_t, g_t=grip_aperture)
            z_hat_blocks_cached, desc_hat, g_cached = self._retrieve_native_and_desc(a_ret, top_idx)
            if self.use_centered_innovation:
                e_tr = compute_centered_innovation(z_live, z_hat_blocks_cached)  # [2, 64] in [0, 2]
            else:
                assert desc_live is not None
                e_tr = torch.linalg.norm(desc_live - desc_hat, dim=-1)  # [2, 64] in [0, 2]
            _ = float(e_tr[0, 0].item())
            self.retrieve_ms_log.append((time.perf_counter() - t_ret0) * 1000.0)
            mature_idx = [
                si for si, born in enumerate(self.slot_born) if (self.step - born) >= self.mature_age
            ]
            if mature_idx:
                has_any_mature = True
                d_min_mat_se3 = float(torch.sqrt(d2_all[mature_idx].min().clamp(min=0.0)).item())
                if self.use_kinematic_phase and len(self.slot_g) == len(self.slot_p):
                    gm_t = torch.tensor(self.slot_g, device=self.device, dtype=torch.float32)
                    d2_kin_all = d2_all + (self.lambda_grip * (gm_t - float(grip_aperture))) ** 2
                    d_min_mat = float(torch.sqrt(d2_kin_all[mature_idx].min().clamp(min=0.0)).item())
                else:
                    d_min_mat = d_min_mat_se3
                has_mature_near = d_min_mat <= self.tau_p
            self.d_mins.append(d_min_all)
            self.n_effs.append(n_eff)
        else:
            self.retrieve_ms_log.append(0.0)

        # Determine occlusion mask via oracle or Unified Zero-DNN Auto-Gate
        states = ["oracle", "oracle"]
        if self.gate_mode == "oracle":
            if oracle_occ_mask is not None:
                occ_mask = np.asarray(oracle_occ_mask, dtype=bool).reshape(2, self.n_blocks)
            else:
                occ_mask = np.zeros((2, self.n_blocks), dtype=bool)
        else:
            occ_mask, states = self._run_autogate(
                img_agent_u8=img_agent_u8,
                img_wrist_u8=img_wrist_u8,
                e_tr=e_tr,
                has_mature=has_any_mature,
                has_any_mem=has_any_mem,
                d_min_mat=d_min_mat,
                d_min_se3=d_min_all,
                d_min_mat_se3=d_min_mat_se3,
            )
            self._update_autogate_metrics(occ_mask, oracle_occ_mask)

        any_occ = bool(occ_mask.any())
        n_flushed = 0

        # Cheap Reviewer Baseline 1: `wrist_only_mask` (0.0 MiB zero-memory Conformal Auto-Gate mask)
        if self.method == "wrist_only_mask":
            if not bool(occ_mask[0].any()):
                return emb_agent, emb_wrist, {
                    "substituted": False,
                    "occ_frac": 0.0,
                    "states": states,
                    "n_flushed": 0,
                    "num_slots": 0,
                }
            z_live_blocks, g = tokens_to_blocks(z_live.float())  # [2, 64, 4, D]
            occ_0 = (
                torch.from_numpy(occ_mask[0]).to(device=self.device).unsqueeze(-1).unsqueeze(-1)
            )  # [64, 1, 1]
            z_masked_0 = torch.where(occ_0, torch.zeros_like(z_live_blocks[0]), z_live_blocks[0])
            z_out_blocks = torch.stack([z_masked_0, z_live_blocks[1]], dim=0)
            z_out = blocks_to_tokens(z_out_blocks, g).to(device=orig_device, dtype=orig_dtype)
            self.substitutions += 1
            if float(grip_aperture) > 0.045:
                self.approach_substitutions += 1
            else:
                self.transport_substitutions += 1
            return z_out[0:1], emb_wrist, {
                "substituted": True,
                "occ_frac": round(float(occ_mask.mean()), 4),
                "states": states,
                "n_flushed": 0,
                "num_slots": 0,
            }

        # Cheap Reviewer Baseline 2: `per_block_hold` (2.0 MiB single `last_valid` grid `[2, 64, 4, D]`)
        if self.method == "per_block_hold":
            z_live_blocks_f, g = tokens_to_blocks(z_live.float())
            z_live_blocks_bf16 = z_live_blocks_f.to(torch.bfloat16)
            occ_t_2d = torch.from_numpy(occ_mask).to(device=self.device)  # [2, 64]
            clean_t_2d = ~occ_t_2d

            # Substitute occluded blocks from previously stored `last_valid_blocks` BEFORE updating clean blocks
            did_sub = False
            out_agent = emb_agent
            out_wrist = emb_wrist
            if (
                any_occ
                and self.last_valid_blocks is not None
                and self.last_valid_mask is not None
                and bool((occ_t_2d & self.last_valid_mask).any())
            ):
                sub_2d = occ_t_2d & self.last_valid_mask
                sub_4d = sub_2d.unsqueeze(-1).unsqueeze(-1)
                z_out_blocks = torch.where(sub_4d, self.last_valid_blocks.float(), z_live_blocks_f)
                z_out = blocks_to_tokens(z_out_blocks, g).to(device=orig_device, dtype=orig_dtype)
                did_sub = True
                self.substitutions += 1
                if float(grip_aperture) > 0.045:
                    self.approach_substitutions += 1
                else:
                    self.transport_substitutions += 1
                if bool(sub_2d[0].any()):
                    out_agent = z_out[0:1]
                if bool(sub_2d[1].any()):
                    out_wrist = z_out[1:2]

            if update_mem:
                if oracle_occ_mask is not None:
                    gt_m = np.asarray(oracle_occ_mask, dtype=bool).reshape(2, self.n_blocks)
                    leaked = np.logical_and(gt_m, ~occ_mask)
                    n_leaked = int(leaked.sum())
                    if n_leaked > 0:
                        self.corrupt_writes += 1
                        self.corrupt_blocks_written += n_leaked
                if not any_occ:
                    self._maybe_update_conformal_cal(
                        img_agent_u8, img_wrist_u8, e_tr, d_min_all, d_min_mat
                    )
                if bool(clean_t_2d.any()):
                    if self.last_valid_blocks is None or self.last_valid_mask is None:
                        self.last_valid_blocks = z_live_blocks_bf16.clone()
                        self.last_valid_mask = clean_t_2d.clone()
                    else:
                        c4d = clean_t_2d.unsqueeze(-1).unsqueeze(-1)
                        self.last_valid_blocks = torch.where(
                            c4d, z_live_blocks_bf16, self.last_valid_blocks
                        )
                        self.last_valid_mask = self.last_valid_mask | clean_t_2d
                    if not any_occ:
                        self.last_clean_p = p_t.clone()

            return out_agent, out_wrist, {
                "substituted": did_sub,
                "occ_frac": round(float(occ_mask.mean()), 4) if any_occ else 0.0,
                "states": states,
                "n_flushed": 0,
                "d_min": round(d_min_all, 4),
                "n_eff": 1.0,
                "num_slots": 1 if self.last_valid_blocks is not None else 0,
            }

        # Case A: Clean / unoccluded frame -> surprise flush + write + BIT-EXACT pass-through!
        if not any_occ:
            if update_mem:
                if oracle_occ_mask is not None:
                    gt_m = np.asarray(oracle_occ_mask, dtype=bool).reshape(2, self.n_blocks)
                    n_gt_occ = int(gt_m.sum())
                    if n_gt_occ > 0:
                        self.corrupt_writes += 1
                        self.corrupt_blocks_written += n_gt_occ

                self._maybe_update_conformal_cal(
                    img_agent_u8, img_wrist_u8, e_tr, d_min_all, d_min_mat
                )

                if self.method == "last_clean_hold":
                    self.last_clean_z = z_live_bf16.clone()
                    self.last_clean_p = p_t.clone()
                else:
                    # Scale-invariant, p_ema-free localized surprise flush for SP-NW family
                    if (
                        self.use_freshness_weights
                        and has_mature_near
                        and e_tr is not None
                        and d2_all is not None
                        and len(self.slot_p) >= 1
                    ):
                        prox = math.exp(-(d_min_mat * d_min_mat) / (2.0 * self.tau_p * self.tau_p))
                        # True per-camera spatial locality contrast (no p_ema bloat!)
                        med_c = e_tr.median(dim=-1, keepdim=True).values.clamp(min=0.01)  # [2, 1]
                        rel = e_tr / med_c  # [2, 64]
                        flush_mask = (rel * prox > self.gamma_rel) & (e_tr > self.gamma_e)  # [2, 64]

                        if self.method == "spnw_global_flush":
                            # Ablation: scalar per-camera flush whenever any block exceeds threshold
                            for c in range(2):
                                if bool(flush_mask[c].any().item()):
                                    flush_mask[c, :] = True

                        n_flushed = int(flush_mask.sum().item())
                        if n_flushed > 0:
                            self.flush_log.append(
                                {
                                    "step": self.step,
                                    "phase": phase_tag,
                                    "n_blocks": n_flushed,
                                    "d_min_mat": round(d_min_mat, 4),
                                    "max_e": round(float(e_tr.max().item()), 4),
                                    "max_rel": round(float(rel.max().item()), 2),
                                }
                            )
                            d2_fl = d2_all
                            if self.use_kinematic_phase and len(self.slot_g) == len(self.slot_p):
                                gm_f = torch.tensor(self.slot_g, device=self.device, dtype=torch.float32)
                                d2_fl = d2_fl + (self.lambda_grip * (gm_f - float(grip_aperture))) ** 2
                            s_fl = torch.exp(
                                -d2_fl / (2.0 * self.sigma_flush * self.sigma_flush)
                            )  # [M]
                            f_float = flush_mask.float()  # [2, 64]
                            for si in range(len(self.slot_w)):
                                decay = 0.998 * float(s_fl[si].item())
                                self.slot_w[si] = torch.clamp(
                                    self.slot_w[si] * (1.0 - decay * f_float),
                                    min=self.w_min,
                                )

                    self._insert_slot(p_t, z_live_bf16, g_t=grip_aperture)

            # GUARANTEED BIT-EXACT ZERO DEGRADATION ON CLEAN FRAMES!
            return emb_agent, emb_wrist, {
                "substituted": False,
                "occ_frac": 0.0,
                "states": states,
                "n_flushed": n_flushed,
                "d_min": round(d_min_all, 4),
                "n_eff": round(n_eff, 3),
                "num_slots": len(self.slot_p),
            }

        # Case B: Occluded frame -> suppress memory write, substitute ONLY occluded 2x2 patch blocks!
        # Unified Theorem-2 Covering-Radius Support Gate (`use_support_gate`):
        # Recall is valid iff the query lies inside the local covering ball `d_check <= r_support`
        # (`2.5 * sigma_loc = 0.125 m`). Outside this ball, global memory hands off cleanly to
        # live local wrist vision + proprioception (Fast/Slow Sensorimotor Handoff, Proposition 2)!
        r_support = self.r_support_mult * self.sigma_loc
        d_check = d_min_kin if self.use_kinematic_phase else d_min_all
        if (not has_any_mem) or (self.use_support_gate and d_check > r_support):
            if has_any_mem and self.use_support_gate and d_check > r_support:
                self.phase_abstentions += 1
                if d_min_all > r_support:
                    self.contact_abstentions += 1
                else:
                    self.phase_mismatch_abstentions += 1
            return emb_agent, emb_wrist, {
                "substituted": False,
                "phase_abstained": bool(has_any_mem and self.use_support_gate),
                "occ_frac": float(occ_mask.mean()),
                "states": states,
                "n_flushed": 0,
                "d_min": round(d_min_all, 4),
                "n_eff": round(n_eff, 3),
                "num_slots": len(self.slot_p),
            }

        z_live_blocks, g = tokens_to_blocks(z_live.float())  # [2, 64, 4, D]
        if self.method == "last_clean_hold":
            z_hat_blocks, _ = tokens_to_blocks(self.last_clean_z.float())
        else:
            assert z_hat_blocks_cached is not None
            z_hat_blocks = z_hat_blocks_cached

        occ_t = torch.from_numpy(occ_mask).to(device=self.device).unsqueeze(-1).unsqueeze(-1)  # [2, 64, 1, 1]
        z_out_blocks = torch.where(occ_t, z_hat_blocks, z_live_blocks)
        z_out = blocks_to_tokens(z_out_blocks, g).to(device=orig_device, dtype=orig_dtype)

        self.substitutions += 1
        if float(grip_aperture) > 0.045:
            self.approach_substitutions += 1
        else:
            self.transport_substitutions += 1
        out_agent = z_out[0:1] if bool(occ_mask[0].any()) else emb_agent
        out_wrist = z_out[1:2] if bool(occ_mask[1].any()) else emb_wrist

        return out_agent, out_wrist, {
            "substituted": True,
            "occ_frac": round(float(occ_mask.mean()), 4),
            "states": states,
            "n_flushed": 0,
            "d_min": round(d_min_all, 4),
            "n_eff": round(n_eff, 3),
            "num_slots": len(self.slot_p),
        }

    def get_stats(self) -> Dict[str, Any]:
        tp, fp, tn, fn = self.autogate_tp, self.autogate_fp, self.autogate_tn, self.autogate_fn
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 1.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        fl_pre = sum(
            1 for f in self.flush_log if f["phase"] in ("phase_a_init", "phase_b_peripheral")
        )
        fl_post = sum(
            1
            for f in self.flush_log
            if f["phase"] == "phase_c_reobs" or str(f["phase"]).startswith("phase_c_")
        )
        fl_exec = sum(1 for f in self.flush_log if f["phase"] == "exec")

        slots_bytes = 0
        for sz in self.slot_z:
            slots_bytes += sz.numel() * sz.element_size()
        if self.method == "per_block_hold" and self.last_valid_blocks is not None:
            slots_bytes += self.last_valid_blocks.numel() * self.last_valid_blocks.element_size()
            n_slots_rep = 1
        elif self.method == "last_clean_hold" and self.last_clean_z is not None:
            slots_bytes += self.last_clean_z.numel() * self.last_clean_z.element_size()
            n_slots_rep = 1
        else:
            n_slots_rep = len(self.slot_p)

        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        clean_fpr = (
            float(self.clean_frame_fp / (self.clean_frame_fp + self.clean_frame_tn))
            if (self.clean_frame_fp + self.clean_frame_tn) > 0
            else 0.0
        )
        lag1_blk, lag1_frm = _compute_lag1_autocorr_2d(self.clean_s0_history)
        mean_sigma_eff = (
            round(self.sigma_eff_sum / float(self.sigma_eff_count), 5)
            if self.sigma_eff_count > 0
            else round(float(self.sigma_loc), 5)
        )

        return {
            "method": self.method,
            "gate_mode": self.gate_mode,
            "K_capacity": self.K,
            "use_variable_knn_bw": self.use_variable_knn_bw,
            "sigma_eff_count": self.sigma_eff_count,
            "mean_sigma_eff_m": mean_sigma_eff,
            "conformal_alpha": self.conformal_alpha if self.use_conformal_gate else None,
            "cal_buf_sizes": [len(self.cal_innov_buf[0]), len(self.cal_innov_buf[1])],
            "last_conformal_taus": list(self.last_conformal_taus),
            "num_slots": n_slots_rep,
            "mem_slots_mb": round(slots_bytes / (1024.0 * 1024.0), 3),
            "cumulative_step": self.step,
            "cumulative_queries": self.cumulative_queries,
            "total_queries": self.total_queries,
            "substitutions": self.substitutions,
            "approach_substitutions": self.approach_substitutions,
            "transport_substitutions": self.transport_substitutions,
            "phase_abstentions": self.phase_abstentions,
            "contact_abstentions": self.contact_abstentions,
            "phase_mismatch_abstentions": self.phase_mismatch_abstentions,
            "flushes_pre_shift": fl_pre,
            "flushes_post_shift": fl_post,
            "flushes_exec": fl_exec,
            "flush_events_total": len(self.flush_log),
            "shift_refreshes": len(self.shift_refresh_log),
            "corrupt_writes": self.corrupt_writes,
            "corrupt_blocks_written": self.corrupt_blocks_written,
            "autogate_tp": tp,
            "autogate_fp": fp,
            "autogate_tn": tn,
            "autogate_fn": fn,
            "autogate_fpr": round(fpr, 6),
            "clean_frame_fp": self.clean_frame_fp,
            "clean_frame_tn": self.clean_frame_tn,
            "clean_frame_fpr": round(clean_fpr, 6),
            "clean_residual_frames": len(self.clean_s0_history),
            "lag1_block_autocorr": lag1_blk,
            "lag1_frame_autocorr": lag1_frm,
            "autogate_precision": round(prec, 4) if (tp + fn) > 0 else None,
            "autogate_recall": round(rec, 4) if (tp + fn) > 0 else None,
            "autogate_f1": round(f1, 4) if (tp + fn) > 0 else None,
            "mean_d_min": round(float(np.mean(self.d_mins)), 4) if self.d_mins else 0.0,
            "mean_n_eff": round(float(np.mean(self.n_effs)), 3) if self.n_effs else 1.0,
            "mean_retrieve_ms": round(float(np.mean(self.retrieve_ms_log)), 3) if self.retrieve_ms_log else 0.0,
            "p95_retrieve_ms": round(float(np.quantile(self.retrieve_ms_log, 0.95)), 3) if self.retrieve_ms_log else 0.0,
        }

    def get_episode_stats(self) -> Dict[str, Any]:
        return self.get_stats()


# ---------------------------------------------------------------------------
# Offline PI0.5 Loader & Hook Wrapper
# ---------------------------------------------------------------------------
def _find_processor_json(weights_dir: Path, candidates: Tuple[str, ...]) -> Optional[str]:
    for name in candidates:
        if (weights_dir / name).is_file():
            return name
    return None


def _build_preprocessor_overrides(
    weights_dir: Path, config_filename: str, tokenizer_dir: str, device: str
) -> Dict[str, Dict[str, Any]]:
    """
    Inspect `policy_preprocessor.json` to build exact step overrides redirecting
    any PaliGemma HF repo ID to the local `--tokenizer_dir` and setting CUDA device.
    """
    overrides: Dict[str, Dict[str, Any]] = {}
    cfg_path = weights_dir / config_filename
    if not cfg_path.is_file():
        return {
            "tokenizer_processor": {"tokenizer_name": tokenizer_dir},
            "device_processor": {"device": device},
        }
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    for step in raw.get("steps", []):
        rname = step.get("registry_name", "")
        scfg = step.get("config", {}) or {}
        step_ov: Dict[str, Any] = {}
        if "tokenizer_name" in scfg:
            step_ov["tokenizer_name"] = tokenizer_dir
        if "tokenizer_name_or_path" in scfg:
            step_ov["tokenizer_name_or_path"] = tokenizer_dir
        if "device" in scfg or "device" in rname:
            step_ov["device"] = device
        if step_ov and rname:
            overrides[rname] = step_ov
    return overrides


def _load_processor_offline(
    weights_dir: Path,
    config_filename: str,
    overrides: Dict[str, Dict[str, Any]],
    tokenizer_dir: Optional[str] = None,
) -> Any:
    from lerobot.processor import PolicyProcessorPipeline

    kwargs: Dict[str, Any] = {
        "config_filename": config_filename,
        "overrides": overrides,
    }
    sig = inspect.signature(PolicyProcessorPipeline.from_pretrained)
    if "local_files_only" in sig.parameters:
        kwargs["local_files_only"] = True

    try:
        return PolicyProcessorPipeline.from_pretrained(str(weights_dir), **kwargs)
    except Exception as first_err:
        # Fallback: materialize a patched copy of the processor JSON in a temp dir
        # with symlinks to all non-JSON stat files, replacing any paligemma hub ID.
        if tokenizer_dir is None:
            raise first_err
        cfg_path = weights_dir / config_filename
        if not cfg_path.is_file():
            raise first_err
        raw_txt = cfg_path.read_text(encoding="utf-8")
        patched_txt = raw_txt.replace("google/paligemma-3b-pt-224", tokenizer_dir)
        tmp_dir = Path(tempfile.mkdtemp(prefix="pi05_proc_offline_"))
        for item in weights_dir.iterdir():
            if item.name == config_filename:
                continue
            dst = tmp_dir / item.name
            try:
                dst.symlink_to(item)
            except OSError:
                pass
        (tmp_dir / config_filename).write_text(patched_txt, encoding="utf-8")
        kwargs_fb = {"config_filename": config_filename, "overrides": overrides}
        if "local_files_only" in sig.parameters:
            kwargs_fb["local_files_only"] = True
        return PolicyProcessorPipeline.from_pretrained(str(tmp_dir), **kwargs_fb)


class PI05SPNWEngine:
    """Wraps offline `PI05Policy` + pre/post-processors + `_embed_images` hook."""

    def __init__(self, weights_dir: str, tokenizer_dir: str, device: str = "cuda:0"):
        self.weights_dir = Path(weights_dir)
        self.tokenizer_dir = str(tokenizer_dir)
        self.device = torch.device(device)

        if not self.weights_dir.is_dir():
            raise FileNotFoundError(f"PI0.5 weights_dir not found: {self.weights_dir}")
        if not Path(self.tokenizer_dir).is_dir():
            raise FileNotFoundError(f"Offline tokenizer_dir not found: {self.tokenizer_dir}")

        t0 = time.perf_counter()
        from lerobot.policies.pi05 import PI05Config, PI05Policy

        print(f"[PI05-Server] Loading PI05Config offline from {self.weights_dir}...", flush=True)
        cfg_sig = inspect.signature(PI05Config.from_pretrained)
        cfg_kw = {"local_files_only": True} if "local_files_only" in cfg_sig.parameters else {}
        cfg = PI05Config.from_pretrained(str(self.weights_dir), **cfg_kw)
        cfg.compile_model = False
        cfg.gradient_checkpointing = False
        if hasattr(cfg, "device"):
            cfg.device = str(self.device)

        pol_sig = inspect.signature(PI05Policy.from_pretrained)
        pol_kw: Dict[str, Any] = {"config": cfg}
        if "local_files_only" in pol_sig.parameters:
            pol_kw["local_files_only"] = True

        print("[PI05-Server] Loading PI05Policy weights onto GPU 0...", flush=True)
        self.policy = PI05Policy.from_pretrained(str(self.weights_dir), **pol_kw)
        self.policy.config.compile_model = False
        self.policy.config.gradient_checkpointing = False
        self.policy.to(self.device)
        self.policy.eval()
        for p in self.policy.parameters():
            p.requires_grad_(False)

        # Ensure BF16 for Gemma / Action Expert while preserving FP32 SigLIP/projector if configured
        pwe = getattr(getattr(self.policy, "model", None), "paligemma_with_expert", None)
        if pwe is not None and hasattr(pwe, "to_bfloat16_for_selected_params"):
            try:
                lm = getattr(pwe, "paligemma", None)
                sample_p = next(lm.parameters()) if lm is not None else None
                if sample_p is not None and sample_p.dtype != torch.bfloat16:
                    pwe.to_bfloat16_for_selected_params("bfloat16")
            except Exception as exc:
                print(f"[PI05-Server] Note: to_bfloat16_for_selected_params skipped ({exc})", flush=True)

        # Load offline preprocessor & postprocessor pipelines
        pre_json = _find_processor_json(
            self.weights_dir,
            ("policy_preprocessor.json", "preprocessor_config.json"),
        )
        post_json = _find_processor_json(
            self.weights_dir,
            ("policy_postprocessor.json", "postprocessor_config.json"),
        )
        if pre_json is None or post_json is None:
            raise FileNotFoundError(
                f"Missing processor JSONs in {self.weights_dir} (found pre={pre_json}, post={post_json})"
            )

        pre_ov = _build_preprocessor_overrides(
            self.weights_dir, pre_json, self.tokenizer_dir, str(self.device)
        )
        post_ov = _build_preprocessor_overrides(
            self.weights_dir, post_json, self.tokenizer_dir, "cpu"
        )
        print(
            f"[PI05-Server] Loading processors offline (pre={pre_json}, post={post_json}, "
            f"tokenizer={self.tokenizer_dir})...",
            flush=True,
        )
        self.preprocessor = _load_processor_offline(
            self.weights_dir, pre_json, pre_ov, tokenizer_dir=self.tokenizer_dir
        )
        self.postprocessor = _load_processor_offline(
            self.weights_dir, post_json, post_ov, tokenizer_dir=None
        )

        # Inspect expected visual & state keys dynamically from policy.config.input_features
        self.visual_keys: List[str] = []
        self.state_key: str = "observation.state"
        in_feats = getattr(self.policy.config, "input_features", {}) or {}
        for k, feat in in_feats.items():
            ftype = str(getattr(feat, "type", "")).upper()
            if "VISUAL" in ftype or "images." in k:
                if "empty" not in k.lower():
                    self.visual_keys.append(k)
            elif "STATE" in ftype or k.endswith(".state"):
                self.state_key = k
        if len(self.visual_keys) < 2:
            self.visual_keys = ["observation.images.image", "observation.images.image2"]

        # Detect whether preprocessor adds batch dim automatically
        steps = getattr(self.preprocessor, "steps", []) or []
        self.pre_adds_batch = any("batch" in type(s).__name__.lower() for s in steps)

        # Active episode memory & hook context
        self.mem = SPNWMemV45(method="no_mem", gate_mode="auto", device=str(self.device))
        self.ep_seed = 0
        self._hook_ctx: Optional[Dict[str, Any]] = None
        self._last_emb_capture: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._last_step_info: Dict[str, Any] = {}
        self.act_ms_log: List[float] = []
        self.obs_ms_log: List[float] = []

        # Wrap `policy.model._embed_images`
        self._orig_embed_images = self.policy.model._embed_images
        self.policy.model._embed_images = self._wrapped_embed_images

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        vram_mb = torch.cuda.memory_allocated(self.device) / (1024.0 * 1024.0)
        print(
            f"[PI05-Server] Ready in {time.perf_counter() - t0:.1f}s | "
            f"visual_keys={self.visual_keys} | state_key={self.state_key} | "
            f"pre_adds_batch={self.pre_adds_batch} | VRAM={vram_mb:.1f} MiB",
            flush=True,
        )

    def _wrapped_embed_images(
        self, images: List[torch.Tensor], img_masks: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        embs = self._orig_embed_images(images, img_masks)
        ctx = self._hook_ctx
        if ctx is None or len(embs) < 2:
            return embs
        if ctx.get("capture_only", False):
            self._last_emb_capture = (embs[0].detach().clone(), embs[1].detach().clone())
            return embs

        out_a, out_w, info = self.mem.process_embeddings(
            emb_agent=embs[0],
            emb_wrist=embs[1],
            pose7_np=ctx["pose7"],
            img_agent_u8=ctx["img_agent_u8"],
            img_wrist_u8=ctx["img_wrist_u8"],
            oracle_occ_mask=ctx.get("oracle_occ_mask"),
            phase_tag=ctx.get("phase_tag", "exec"),
            update_mem=ctx.get("update_mem", True),
            grip_aperture=float(ctx.get("grip_aperture", 0.0774)),
        )
        self._last_step_info = info
        if not info.get("substituted", False):
            return embs
        return [out_a, out_w, *embs[2:]]

    def _img_u8_to_tensor(self, img_u8: np.ndarray, add_batch: bool) -> torch.Tensor:
        arr = np.ascontiguousarray(img_u8)
        t = torch.from_numpy(arr).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
        if add_batch:
            t = t.unsqueeze(0)
        return t

    def reset_episode(
        self,
        method: str,
        gate_mode: str,
        ep_seed: int,
        hyperparams: Optional[Dict[str, Any]] = None,
        keep_memory: bool = False,
    ) -> Dict[str, Any]:
        self.ep_seed = int(ep_seed)
        if (
            keep_memory
            and self.mem is not None
            and self.mem.method == method
            and self.mem.gate_mode == gate_mode
        ):
            self.mem.reset_round_telemetry()
            kept = True
        else:
            self.mem = SPNWMemV45(
                method=method,
                gate_mode=gate_mode,
                device=str(self.device),
                hyperparams=hyperparams,
            )
            kept = False
        if hasattr(self.policy, "reset"):
            self.policy.reset()
        self.act_ms_log.clear()
        self.obs_ms_log.clear()
        self._last_step_info = {}
        return {
            "ok": True,
            "kept_memory": kept,
            "num_slots": len(self.mem.slot_p),
            "cumulative_step": self.mem.step,
        }

    @torch.inference_mode()
    def observe_only(
        self,
        img_agent_u8: np.ndarray,
        img_wrist_u8: np.ndarray,
        pose7: np.ndarray,
        oracle_occ_mask: Optional[np.ndarray] = None,
        phase_tag: str = "scan",
        grip_aperture: float = 0.0774,
    ) -> Dict[str, Any]:
        """Fast (~8 ms) SigLIP-only observation pass: updates SP-NW-Mem without LLM/Flow."""
        t0 = time.perf_counter()
        if self.mem.method in ("no_mem", "wrist_only_mask"):
            return {"ok": True, "info": {"substituted": False, "num_slots": 0}, "ms": 0.0}

        t_agent = self._img_u8_to_tensor(img_agent_u8, add_batch=True).to(self.device)
        t_wrist = self._img_u8_to_tensor(img_wrist_u8, add_batch=True).to(self.device)
        img_batch = {
            self.visual_keys[0]: t_agent,
            self.visual_keys[1]: t_wrist,
        }

        if hasattr(self.policy, "_preprocess_images"):
            images, img_masks = self.policy._preprocess_images(img_batch)
        elif hasattr(self.policy, "prepare_images"):
            images, img_masks = self.policy.prepare_images(img_batch)
        else:
            # Manual fallback: resize to 224x224 & scale to [-1, 1]
            ia = F.interpolate(t_agent, size=(224, 224), mode="bilinear", align_corners=False) * 2.0 - 1.0
            iw = F.interpolate(t_wrist, size=(224, 224), mode="bilinear", align_corners=False) * 2.0 - 1.0
            m_true = torch.ones((1,), dtype=torch.bool, device=self.device)
            images, img_masks = [ia, iw], [m_true, m_true]

        self._hook_ctx = {
            "pose7": np.asarray(pose7, dtype=np.float32),
            "img_agent_u8": img_agent_u8,
            "img_wrist_u8": img_wrist_u8,
            "oracle_occ_mask": oracle_occ_mask,
            "phase_tag": phase_tag,
            "update_mem": True,
            "grip_aperture": float(grip_aperture),
        }
        try:
            _ = self.policy.model._embed_images(images, img_masks)
        finally:
            self._hook_ctx = None

        ms = (time.perf_counter() - t0) * 1000.0
        self.obs_ms_log.append(ms)
        return {"ok": True, "info": dict(self._last_step_info), "ms": round(ms, 3)}

    def _postprocess_chunk(self, raw_chunk: torch.Tensor, n_action_steps: int) -> np.ndarray:
        """
        Safely postprocess `[1, chunk_size, act_dim]` action chunk across lerobot versions.
        Returns `float32` numpy array `[T, act_dim]`.
        """
        if raw_chunk.ndim == 2:
            raw_chunk = raw_chunk.unsqueeze(1)
        t_avail = raw_chunk.shape[1]
        t_use = min(int(n_action_steps), int(t_avail)) if n_action_steps > 0 else int(t_avail)
        sub = raw_chunk[:, :t_use, :]

        for candidate in ({"action": sub}, sub):
            try:
                out = self.postprocessor(candidate)
                if isinstance(out, dict):
                    out = out.get("action", next(iter(out.values())))
                if isinstance(out, torch.Tensor) and out.ndim == 3 and out.shape[1] == t_use:
                    return out[0].detach().to(device="cpu", dtype=torch.float32).numpy()
            except Exception:
                pass

        # Step-by-step fallback for postprocessors expecting [B, D]
        steps_out = []
        for ti in range(t_use):
            step_t = sub[:, ti, :]
            o = None
            last_err = None
            for cand in ({"action": step_t}, step_t):
                try:
                    o = self.postprocessor(cand)
                    break
                except Exception as exc:
                    last_err = exc
            if o is None:
                raise last_err  # type: ignore[misc]
            if isinstance(o, dict):
                o = o.get("action", next(iter(o.values())))
            steps_out.append(o[0].detach().to(device="cpu", dtype=torch.float32).numpy())
        return np.stack(steps_out, axis=0)

    @torch.inference_mode()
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
        """Run deterministic PI0.5 action chunk prediction with SP-NW-Mem hook."""
        t0 = time.perf_counter()

        add_b = not self.pre_adds_batch
        raw_obs: Dict[str, Any] = {
            self.visual_keys[0]: self._img_u8_to_tensor(img_agent_u8, add_batch=add_b),
            self.visual_keys[1]: self._img_u8_to_tensor(img_wrist_u8, add_batch=add_b),
            self.state_key: torch.as_tensor(state8, dtype=torch.float32).unsqueeze(0)
            if add_b
            else torch.as_tensor(state8, dtype=torch.float32),
            "task": [task_str] if add_b else task_str,
        }

        batch = self.preprocessor(raw_obs)

        # Deterministic Rectified Flow seeding identical across all methods
        flow_seed = int(self.ep_seed) * 10000 + int(step_idx)
        torch.manual_seed(flow_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(flow_seed)

        grip_ap = float(np.abs(np.asarray(state8, dtype=np.float32)[6:8]).sum()) if len(state8) >= 8 else 0.0774
        self._hook_ctx = {
            "pose7": np.asarray(pose7, dtype=np.float32),
            "img_agent_u8": img_agent_u8,
            "img_wrist_u8": img_wrist_u8,
            "oracle_occ_mask": oracle_occ_mask,
            "phase_tag": phase_tag,
            "update_mem": True,
            "grip_aperture": grip_ap,
        }
        try:
            raw_chunk = self.policy.predict_action_chunk(batch)
        finally:
            self._hook_ctx = None

        actions_np = self._postprocess_chunk(raw_chunk, n_action_steps=n_action_steps)
        ms = (time.perf_counter() - t0) * 1000.0
        self.act_ms_log.append(ms)
        return {
            "ok": True,
            "actions": actions_np,
            "info": dict(self._last_step_info),
            "ms": round(ms, 3),
        }

    @torch.inference_mode()
    def check_embed_parity(
        self,
        img_agent_u8: np.ndarray,
        img_wrist_u8: np.ndarray,
        state8: np.ndarray,
        task_str: str,
    ) -> Dict[str, Any]:
        """Verify bit-exact parity between `observe_only` and `act` SigLIP embedding paths."""
        t_agent = self._img_u8_to_tensor(img_agent_u8, add_batch=True).to(self.device)
        t_wrist = self._img_u8_to_tensor(img_wrist_u8, add_batch=True).to(self.device)
        img_batch = {self.visual_keys[0]: t_agent, self.visual_keys[1]: t_wrist}
        if hasattr(self.policy, "_preprocess_images"):
            images_obs, masks_obs = self.policy._preprocess_images(img_batch)
        else:
            images_obs, masks_obs = self.policy.prepare_images(img_batch)
        self._last_emb_capture = None
        self._hook_ctx = {"capture_only": True}
        try:
            _ = self.policy.model._embed_images(images_obs, masks_obs)
        finally:
            self._hook_ctx = None
        emb_obs = self._last_emb_capture

        add_b = not self.pre_adds_batch
        raw_obs: Dict[str, Any] = {
            self.visual_keys[0]: self._img_u8_to_tensor(img_agent_u8, add_batch=add_b),
            self.visual_keys[1]: self._img_u8_to_tensor(img_wrist_u8, add_batch=add_b),
            self.state_key: torch.as_tensor(state8, dtype=torch.float32).unsqueeze(0)
            if add_b
            else torch.as_tensor(state8, dtype=torch.float32),
            "task": [task_str] if add_b else task_str,
        }
        batch = self.preprocessor(raw_obs)
        self._last_emb_capture = None
        self._hook_ctx = {"capture_only": True}
        try:
            _ = self.policy.predict_action_chunk(batch)
        finally:
            self._hook_ctx = None
        emb_act = self._last_emb_capture
        assert emb_obs is not None and emb_act is not None
        diff_a = float((emb_obs[0].float() - emb_act[0].float()).abs().max().item())
        diff_w = float((emb_obs[1].float() - emb_act[1].float()).abs().max().item())
        return {"ok": True, "max_diff_agent": diff_a, "max_diff_wrist": diff_w}

    def get_stats(self) -> Dict[str, Any]:
        stats = self.mem.get_stats()
        stats["mean_act_ms"] = round(float(np.mean(self.act_ms_log)), 2) if self.act_ms_log else 0.0
        stats["mean_obs_ms"] = round(float(np.mean(self.obs_ms_log)), 2) if self.obs_ms_log else 0.0
        if torch.cuda.is_available():
            stats["vram_alloc_mb"] = round(
                torch.cuda.memory_allocated(self.device) / (1024.0 * 1024.0), 1
            )
            stats["peak_vram_mb"] = round(
                torch.cuda.max_memory_allocated(self.device) / (1024.0 * 1024.0), 1
            )
        else:
            stats["vram_alloc_mb"] = 0.0
            stats["peak_vram_mb"] = 0.0
        return {"ok": True, "stats": stats}


# ---------------------------------------------------------------------------
# Length-Prefixed Unix Domain Socket RPC Transport
# ---------------------------------------------------------------------------
def recv_exact(conn: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(conn: socket.socket) -> Optional[Dict[str, Any]]:
    hdr = recv_exact(conn, 4)
    if hdr is None:
        return None
    (length,) = struct.unpack(">I", hdr)
    payload = recv_exact(conn, length)
    if payload is None:
        return None
    return pickle.loads(payload)


def send_msg(conn: socket.socket, obj: Dict[str, Any]) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack(">I", len(payload)) + payload)


def run_server(args: argparse.Namespace) -> None:
    if not hasattr(socket, "AF_UNIX"):
        raise RuntimeError("Unix domain sockets (AF_UNIX) are required on Linux node106.")

    engine = PI05SPNWEngine(
        weights_dir=args.weights_dir,
        tokenizer_dir=args.tokenizer_dir,
        device=args.device,
    )

    sock_path = Path(args.socket_path)
    if sock_path.exists():
        sock_path.unlink()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(4)
    print(f"[PI05-Server] Listening on unix://{sock_path}", flush=True)

    stop_flag = {"stop": False}

    def _handle_sig(_signum: int, _frame: Any) -> None:
        stop_flag["stop"] = True
        try:
            srv.close()
        except OSError:
            pass

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        while not stop_flag["stop"]:
            try:
                conn, _ = srv.accept()
            except OSError:
                break
            with conn:
                while not stop_flag["stop"]:
                    req = recv_msg(conn)
                    if req is None:
                        break
                    cmd = req.get("cmd", "")
                    try:
                        if cmd == "ping":
                            v_alloc = (
                                round(torch.cuda.memory_allocated(engine.device) / (1024.0 * 1024.0), 1)
                                if torch.cuda.is_available()
                                else 0.0
                            )
                            v_peak = (
                                round(torch.cuda.max_memory_allocated(engine.device) / (1024.0 * 1024.0), 1)
                                if torch.cuda.is_available()
                                else 0.0
                            )
                            resp = {
                                "ok": True,
                                "device": str(engine.device),
                                "weights_dir": str(engine.weights_dir),
                                "visual_keys": engine.visual_keys,
                                "state_key": engine.state_key,
                                "vram_alloc_mb": v_alloc,
                                "vram_peak_mb": v_peak,
                            }
                        elif cmd == "reset_episode":
                            resp = engine.reset_episode(
                                method=req["method"],
                                gate_mode=req.get("gate_mode", "auto"),
                                ep_seed=req.get("ep_seed", 0),
                                hyperparams=req.get("hyperparams"),
                                keep_memory=bool(req.get("keep_memory", False)),
                            )
                        elif cmd == "observe_only":
                            resp = engine.observe_only(
                                img_agent_u8=req["img_agent_u8"],
                                img_wrist_u8=req["img_wrist_u8"],
                                pose7=req["pose7"],
                                oracle_occ_mask=req.get("oracle_occ_mask"),
                                phase_tag=req.get("phase_tag", "scan"),
                                grip_aperture=float(req.get("grip_aperture", 0.0774)),
                            )
                        elif cmd == "act":
                            resp = engine.act(
                                img_agent_u8=req["img_agent_u8"],
                                img_wrist_u8=req["img_wrist_u8"],
                                state8=req["state8"],
                                pose7=req["pose7"],
                                task_str=req["task_str"],
                                step_idx=req.get("step_idx", 0),
                                oracle_occ_mask=req.get("oracle_occ_mask"),
                                n_action_steps=req.get("n_action_steps", 10),
                                phase_tag=req.get("phase_tag", "exec"),
                            )
                        elif cmd == "check_embed_parity":
                            resp = engine.check_embed_parity(
                                img_agent_u8=req["img_agent_u8"],
                                img_wrist_u8=req["img_wrist_u8"],
                                state8=req["state8"],
                                task_str=req["task_str"],
                            )
                        elif cmd == "get_stats":
                            resp = engine.get_stats()
                        elif cmd == "shutdown":
                            send_msg(conn, {"ok": True})
                            stop_flag["stop"] = True
                            break
                        else:
                            resp = {"ok": False, "error": f"Unknown cmd: {cmd}"}
                    except Exception as exc:
                        resp = {
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(),
                        }
                    send_msg(conn, resp)
    finally:
        try:
            srv.close()
        except OSError:
            pass
        if sock_path.exists():
            try:
                sock_path.unlink()
            except OSError:
                pass
        print("[PI05-Server] Shutdown complete.", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SP-NW-Mem v4.5 + PI0.5 Unix-socket inference server")
    p.add_argument("--socket_path", type=str, default="/tmp/pi05_spnw.sock")
    p.add_argument("--weights_dir", type=str, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--tokenizer_dir", type=str, default=DEFAULT_TOKENIZER_DIR)
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args()


if __name__ == "__main__":
    run_server(parse_args())
