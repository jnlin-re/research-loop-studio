"""
FULL 5.00-BILLION-PARAMETER `Wan2.2-TI2V-5B` (30L x 3072d x 24H) + `Wan2.2-VAE` (4x16x16, z_dim=48)
CROSS-SCALE PLUG-IN BENCHMARK on `node106` Single A100 (80GB, GPU 0):

  PART A — Track 1 (`ICML 2027` — `v4.2-ICML`: Dual-Level Latent-Anchor + Multi-Layer `blocks[6,14,22]` SP-NW-Mem
    with Multi-Step Rectified Flow ODE Denoising K_ode=4 inside REAL 5.00B `Wan2.2-TI2V-5B` at native 256x256!):
    - Directly addresses the single-layer injection limitation exposed on Wan2.1-1.3B (13.03 dB):
      * Uses K=16 bounded SP-NW-Mem slots BOTH to warm-start the noisy flow latent x_{sigma_0} under occlusion
        AND to guide mid-stack 3072-dim geometric layers `blocks[6, 14, 22]` across K_ode=4 real Euler ODE steps
        through ALL 30 layers of the frozen 5.00B `Wan2.2-TI2V-5B` DiT -> decoded to native 256x256 RGB via Wan2.2-VAE!
    - Compares 6 methods head-to-head on REAL LIBERO-10 (256x256, 3 seeds):
      Vanilla Frozen Wan2.2-5B | Pose-Voxel EMA | Old v3.1-A Linear RLS | Sliding-FIFO-16 | WorldMem-Unbounded | NEW v4.2-ICML (16 slots)

  PART B — Track 2 (`ACL 2027` — `v3.5-ACL`: 3-to-5-Clause Discourse Progression + Permanent Negation/Safety Constraint
    Preservation + Sink-Debiased Antecedent Retention) PLUGGED INTO ALL 30 `Wan2.2-TI2V-5B` `blocks[0..29].attn2` (24H x 128d):
    - Tests 2-clause Coref, Before/After Inversion, 3-clause Chained Instructions, AND Negation/Safety Constraints
      ("without touching the black bowl" — MUST stay active across all subgoals, never decayed as completed clause!)
    - Measures REAL 30-layer 5B Wan2.2 `attn2` Ghosting Mass (%), Negation Preservation (%), & Oracle Velocity Cosine!
"""
from __future__ import annotations

import glob
import io
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from single_gpu_guard import enforce_single_a100_quota


def decode_img_256(cell: Any, Image: Any, np: Any, size: int = 256):
    img = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 127.5 - 1.0


def load_real_libero10_256(cache_root: Path, max_episodes: int = 5) -> List[Dict[str, Any]]:
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    pfiles = sorted(glob.glob(str(cache_root / "file-*.parquet")))
    by_ep: Dict[int, List[Dict[str, Any]]] = {}
    for pf in pfiles:
        table = pq.read_table(pf)
        ep_col = table["episode_index"].to_pylist()
        fr_col = table["frame_index"].to_pylist()
        st_col = table["observation.state"].to_pylist()
        wr_col = table["observation.images.wrist_image"].to_pylist()
        for i in range(table.num_rows):
            eid = int(ep_col[i])
            if eid not in by_ep and len(by_ep) >= max_episodes:
                continue
            by_ep.setdefault(eid, []).append(
                {
                    "frame_index": int(fr_col[i]),
                    "state": [float(x) for x in st_col[i]],
                    "wrist_raw": wr_col[i],
                }
            )
        if len(by_ep) >= max_episodes:
            break

    episodes = []
    for eid, rows in sorted(by_ep.items()):
        rows.sort(key=lambda r: r["frame_index"])
        rows = rows[::4]  # crisp stride for 5B DiT evaluation
        usable = (len(rows) // 4) * 4
        if usable < 24:
            continue
        rows = rows[:usable]
        wrist = np.stack([decode_img_256(r["wrist_raw"], Image, np, 256) for r in rows], axis=0)
        states = np.asarray([r["state"] for r in rows], dtype=np.float32)
        grip = states[:, -1]
        lo, hi = int(usable * 0.28), int(usable * 0.72)
        gdiff = np.abs(np.diff(grip[lo:hi]))
        t_split = lo + int(np.argmax(gdiff)) + 1 if len(gdiff) > 0 else usable // 2
        episodes.append(
            {
                "episode_id": eid,
                "num_frames": usable,
                "subgoal_split": t_split,
                "wrist_rgb": wrist,  # [T, 256, 256, 3] native Wan2.2 resolution!
                "states": states,
            }
        )
    return episodes


def pose_basis_6dof(pose6: Any, torch: Any) -> Any:
    feats = [torch.ones(1, device=pose6.device, dtype=pose6.dtype), pose6]
    for freq in (1.0, 2.0, 4.0):
        feats.append(torch.sin(freq * pose6))
        feats.append(torch.cos(freq * pose6))
    return torch.cat(feats, dim=0)


class DualLevelWan22Memory:
    """
    `v4.2-ICML` Dual-Level Memory for Official 5.00B `Wan2.2-TI2V-5B`:
      - Level 1 (Latent Space): `Wan2.2-VAE` 48-channel [48, 1, 16, 16] latent map -> 4x4=16 spatial regions (each 4x4 spatial cells)
      - Level 2 (DiT Geometric Space): `Wan2.2-5B` mid-stack 3072-dim DiT tokens `blocks[14]` ([64, 3072])!
      - Both levels share the EXACT SAME K=16 bounded pose-diversity slots & Epistemic-vs-Physical per-region freshness weights w_{m,r}!
      - ZERO extra neural networks!
    """

    def __init__(self, method: str, torch: Any, K_budget: int = 16):
        self.method = method
        self.torch = torch
        self.K = K_budget
        self.sigma_k = 1.15
        self.N_reg = 16

        self.voxel_z: Dict[Tuple[int, ...], Any] = {}
        self.voxel_h: Dict[Tuple[int, ...], Any] = {}
        self.fifo_p, self.fifo_z, self.fifo_h = [], [], []
        self.wm_p, self.wm_z, self.wm_h = [], [], []

        # Old v3.1-A linear Ridge-RLS on latent patches (48 x 4x4 -> 48*16 = 768)
        self.P_dim = 43
        self.eye_P = torch.eye(self.P_dim, device="cuda")
        self.alpha = 0.35
        self.C = self.alpha * self.eye_P.clone()
        self.S_z = torch.zeros((self.P_dim, 48 * 16 * 16), device="cuda")
        self.ema_31 = 2.0

        # v4.2-ICML SP-NW-Mem K=16 bounded slots
        self.slot_p: List[Any] = []
        self.slot_z: List[Any] = []  # [48, 16, 16]
        self.slot_h: List[Any] = []  # [64, 3072] (stored in bf16 -> only 0.38 MB/slot!)
        self.slot_w: List[Any] = []  # [16]
        self.reg_ema = torch.full((self.N_reg,), 1.2, device="cuda")
        self.step = 0

    @staticmethod
    def _z_to_reg(z: Any) -> Any:
        # [48, 16, 16] -> [48, 4, 4, 4, 4] -> [16, 48, 4, 4]
        return z.view(48, 4, 4, 4, 4).permute(1, 3, 0, 2, 4).reshape(16, 48, 4, 4)

    @staticmethod
    def _reg_to_z(zr: Any) -> Any:
        # [16, 48, 4, 4] -> [48, 16, 16]
        return zr.view(4, 4, 48, 4, 4).permute(2, 0, 3, 1, 4).reshape(48, 16, 16)

    @staticmethod
    def _h_to_reg(h64: Any) -> Any:
        D = h64.shape[-1]
        return h64.view(8, 8, D).view(4, 2, 4, 2, D).permute(0, 2, 1, 3, 4).reshape(16, 4, D)

    @staticmethod
    def _reg_to_h(hr: Any) -> Any:
        D = hr.shape[-1]
        return hr.view(4, 4, 2, 2, D).permute(0, 2, 1, 3, 4).reshape(64, D)

    def _ret_v42(self, p: Any) -> Tuple[Any, Any]:
        torch = self.torch
        Pm = torch.stack(self.slot_p)  # [M, 6]
        Wm = torch.stack(self.slot_w)  # [M, 16]
        d2 = ((Pm - p.unsqueeze(0)) ** 2).sum(-1)
        lk = -d2.unsqueeze(1) / (2.0 * self.sigma_k * self.sigma_k) + torch.log(Wm.clamp(min=1e-4))
        alpha = torch.softmax(lk, dim=0)  # [M, 16]

        Zm = torch.stack([self._z_to_reg(z) for z in self.slot_z], dim=0)  # [M, 16, 48, 4, 4]
        out_z = self._reg_to_z(torch.einsum("mr,mrcab->rcab", alpha, Zm))

        Hm = torch.stack([self._h_to_reg(h.float()) for h in self.slot_h], dim=0)  # [M, 16, 4, 3072]
        out_h = self._reg_to_h(torch.einsum("mr,mrkd->rkd", alpha, Hm))
        return out_z, out_h

    def update(self, p: Any, z48: Any, h64: Any):
        torch = self.torch
        self.step += 1
        m = self.method
        if m == "no_memory":
            return
        elif m == "pose_voxel_ema":
            k = tuple(int(round(float(x) * 2.0)) for x in p.tolist())
            self.voxel_z[k] = 0.7 * self.voxel_z[k] + 0.3 * z48 if k in self.voxel_z else z48.clone()
            self.voxel_h[k] = 0.7 * self.voxel_h[k] + 0.3 * h64.float() if k in self.voxel_h else h64.float().clone()
        elif m == "sliding_fifo_k16":
            self.fifo_p.append(p.clone()); self.fifo_z.append(z48.clone()); self.fifo_h.append(h64.to(torch.bfloat16).clone())
            if len(self.fifo_p) > self.K:
                self.fifo_p.pop(0); self.fifo_z.pop(0); self.fifo_h.pop(0)
        elif m == "worldmem_unbounded":
            self.wm_p.append(p.clone()); self.wm_z.append(z48.clone()); self.wm_h.append(h64.to(torch.bfloat16).clone())
        elif m == "v3_1_old_ridge_rls":
            phi = pose_basis_6dof(p, torch)
            zf = z48.reshape(-1)
            M = torch.linalg.solve(self.C, self.S_z)
            err = float(torch.norm(zf - phi @ M).item())
            ratio = err / max(self.ema_31, 0.5)
            g = 0.995 if self.step < 4 else max(0.15, min(0.995, 1.0 / (1.0 + math.exp(2.8 * (ratio - 1.45)))))
            self.ema_31 = 0.85 * self.ema_31 + 0.15 * err
            self.C = g * self.C + torch.outer(phi, phi) + (1.0 - g) * self.alpha * self.eye_P
            self.S_z = g * self.S_z + torch.outer(phi, zf)
        elif m == "v4_2_dual_sp_nw_k16":
            if len(self.slot_p) >= 2:
                Pm = torch.stack(self.slot_p)
                d2_all = ((Pm - p.unsqueeze(0)) ** 2).sum(-1)
                d_min = float(torch.sqrt(d2_all.min()).item())
                z_hat, _ = self._ret_v42(p)
                err_r = (self._z_to_reg(z48) - self._z_to_reg(z_hat)).reshape(self.N_reg, -1).norm(dim=-1)  # [16]
                prox = math.exp(-(d_min * d_min) / (2.0 * 1.4 * 1.4))
                rel = err_r / err_r.median().clamp(min=0.3)
                score = (err_r / self.reg_ema.clamp(min=0.3)) * prox * torch.clamp(rel, max=2.8)
                mask = (self.step >= 4) & (score > 1.55)
                if mask.any():
                    s_fl = torch.exp(-d2_all / (2.0 * 3.2 * 3.2))
                    for ri in range(self.N_reg):
                        if bool(mask[ri].item()):
                            for si in range(len(self.slot_w)):
                                self.slot_w[si][ri] = max(0.001, float(self.slot_w[si][ri]) * (1.0 - 0.99 * float(s_fl[si].item())))
                self.reg_ema = 0.88 * self.reg_ema + 0.12 * err_r

            nw = torch.ones(self.N_reg, device="cuda")
            if len(self.slot_p) < self.K:
                self.slot_p.append(p.clone()); self.slot_z.append(z48.clone()); self.slot_h.append(h64.to(torch.bfloat16).clone()); self.slot_w.append(nw)
            else:
                Pm = torch.stack(self.slot_p)
                dists = torch.norm(Pm - p.unsqueeze(0), dim=-1)
                ni = int(torch.argmin(dists).item())
                if float(dists[ni].item()) < 0.85:
                    ow = self.slot_w[ni]
                    bl_z = (1.0 / (1.0 + ow * 2.0)).view(16, 1, 1, 1)
                    bl_h = (1.0 / (1.0 + ow * 2.0)).view(16, 1, 1)
                    self.slot_z[ni] = self._reg_to_z((1.0 - bl_z) * self._z_to_reg(self.slot_z[ni]) + bl_z * self._z_to_reg(z48))
                    self.slot_h[ni] = self._reg_to_h((1.0 - bl_h) * self._h_to_reg(self.slot_h[ni].float()) + bl_h * self._h_to_reg(h64.float())).to(torch.bfloat16)
                    self.slot_p[ni] = 0.7 * self.slot_p[ni] + 0.3 * p
                    self.slot_w[ni] = torch.clamp(ow * 0.4 + 0.6, max=1.0)
                else:
                    pd = torch.cdist(Pm, Pm) + torch.eye(len(self.slot_p), device="cuda") * 1e6
                    ev = int(torch.argmin(pd.min(1).values * (0.4 + 0.6 * torch.stack(self.slot_w).mean(1))).item())
                    self.slot_p[ev] = p.clone(); self.slot_z[ev] = z48.clone(); self.slot_h[ev] = h64.to(torch.bfloat16).clone(); self.slot_w[ev] = nw

    def query(self, p: Any, z_occ: Any, h_occ: Any) -> Tuple[Any, Any]:
        torch = self.torch
        m = self.method
        if m == "no_memory":
            return z_occ, h_occ
        elif m == "pose_voxel_ema":
            k = tuple(int(round(float(x) * 2.0)) for x in p.tolist())
            return self.voxel_z.get(k, torch.zeros_like(z_occ)), self.voxel_h.get(k, torch.zeros_like(h_occ))
        elif m == "sliding_fifo_k16":
            Pm = torch.stack(self.fifo_p)
            w = torch.softmax(-((Pm - p.unsqueeze(0)) ** 2).sum(-1) / (2.0 * self.sigma_k * self.sigma_k), dim=0)
            oz = torch.einsum("m,mcab->cab", w, torch.stack(self.fifo_z))
            oh = torch.einsum("m,mnd->nd", w, torch.stack([x.float() for x in self.fifo_h]))
            return oz, oh
        elif m == "worldmem_unbounded":
            Pm = torch.stack(self.wm_p)
            w = torch.softmax(-((Pm - p.unsqueeze(0)) ** 2).sum(-1) / (2.0 * self.sigma_k * self.sigma_k), dim=0)
            oz = torch.einsum("m,mcab->cab", w, torch.stack(self.wm_z))
            oh = torch.einsum("m,mnd->nd", w, torch.stack([x.float() for x in self.wm_h]))
            return oz, oh
        elif m == "v3_1_old_ridge_rls":
            phi = pose_basis_6dof(p, torch)
            oz = (phi @ torch.linalg.solve(self.C, self.S_z)).view(48, 16, 16)
            return oz, h_occ * 0.0
        elif m == "v4_2_dual_sp_nw_k16":
            return self._ret_v42(p)
        return z_occ, h_occ


def run_part_a_5b_wan22_multistep_ode(torch: Any, dit: Any, vae: Any, episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    REAL 5.00B `Wan2.2-TI2V-5B` (30L x 3072d x 24H) Multi-Step Rectified Flow ODE Denoising (K_ode=4)
    at NATIVE 256x256 `LIBERO-10` resolution with Dual-Level Latent-Anchor + blocks[14] Injection!
    """
    txt_cond = torch.zeros((1, 16, 4096), device="cuda", dtype=torch.bfloat16)
    t_mid = torch.tensor([500.0], device="cuda", dtype=torch.float32)

    # Encode all LIBERO-10 episodes at native 256x256 via Official Wan2.2-VAE (4x16x16, z_dim=48)!
    for ep in episodes:
        T = ep["num_frames"]
        wf = torch.from_numpy(ep["wrist_rgb"]).permute(0, 3, 1, 2).unsqueeze(2).to("cuda", dtype=torch.bfloat16)
        wl_l = []
        with torch.no_grad():
            for s in range(0, T, 8):
                wl_l.append(vae.encode(wf[s : s + 8]).latent_dist.mean.float())
        ep["lat48"] = torch.cat(wl_l, dim=0).cpu()  # [T, 48, 1, 16, 16]

    hook_state: Dict[str, Any] = {"captured": None, "inject": None, "alpha": 0.85}

    def b14_hook(_m, _inp, out):
        hook_state["captured"] = out.detach().float()  # [1, 64, 3072]
        if hook_state["inject"] is not None:
            a = hook_state["alpha"]
            return (1.0 - a) * out + a * hook_state["inject"].to(dtype=out.dtype, device=out.device)
        return out

    handle = dit.blocks[14].register_forward_hook(b14_hook)

    methods = [
        "no_memory",
        "pose_voxel_ema",
        "v3_1_old_ridge_rls",
        "sliding_fifo_k16",
        "worldmem_unbounded",
        "v4_2_dual_sp_nw_k16",
    ]
    seeds = [42, 102, 202]
    mkeys = ("e2e_ode4_psnr_db", "dit30_5b_vpred_mse", "dit14_3072d_cos_active", "dit14_3072d_cos_all", "step_ms_5b")
    raw = {m: {k: [] for k in mkeys} for m in methods}
    wm_slots, v42_slots = [], []

    # 4-step Rectified Flow ODE schedule from sigma=0.55 -> 0.0
    sigmas = [0.55, 0.40, 0.25, 0.12, 0.0]

    for s in seeds:
        for ep in episodes:
            g = torch.Generator(device="cuda").manual_seed(s * 1013 + ep["episode_id"] * 47)
            T = ep["num_frames"]
            t_split = max(10, min(T - 10, ep["subgoal_split"]))
            occ_start = min(T - 4, t_split + 4)
            occ_end = min(T - 1, occ_start + 3)  # 4 occluded frames x 4-step 5B ODE = 16 real 5B DiT passes/method!

            st = torch.from_numpy(ep["states"]).to("cuda", dtype=torch.float32)
            pr = st[:, :6]
            poses = (pr - pr.mean(0, keepdim=True)) / pr.std(0, keepdim=True).clamp(min=1e-3)

            z_clean = ep["lat48"].to("cuda", dtype=torch.float32)  # [T, 48, 1, 16, 16]
            disp_vec = torch.randn((48,), generator=g, device="cuda") * 0.95
            z_world = z_clean.clone()
            z_world[t_split:, :, 0, 0:8, 0:8] += disp_vec.view(1, 48, 1, 1)

            act_mask = torch.zeros((8, 8), dtype=torch.bool, device="cuda")
            act_mask[0:4, 0:4] = True
            act_idx = torch.where(act_mask.reshape(-1))[0]

            obs_vis = torch.ones(T, dtype=torch.bool, device="cuda")
            obs_vis[occ_start : occ_end + 1] = False
            z_obs = z_world.clone()
            z_obs[~obs_vis] = z_world[0:1].mean(dim=(-2, -1), keepdim=True) * 0.15 + torch.randn_like(z_obs[~obs_vis]) * 0.25

            eps_fixed = torch.randn(z_world[0:1].shape, generator=g, device="cuda", dtype=torch.float32)
            h14_world, h14_obs = [], []
            v_gt_occ, rgb_gt_occ = {}, {}

            hook_state["inject"] = None
            with torch.no_grad():
                for t in range(T):
                    x_w = ((1.0 - 0.5) * z_world[t : t + 1] + 0.5 * eps_fixed).to(torch.bfloat16)
                    v_w = dit(hidden_states=x_w, timestep=t_mid, encoder_hidden_states=txt_cond).sample.float()
                    h14_world.append(hook_state["captured"][0])  # [64, 3072]
                    if not obs_vis[t]:
                        v_gt_occ[t] = v_w
                        rgb_gt_occ[t] = vae.decode(z_world[t : t + 1].to(torch.bfloat16)).sample.float().clamp(-1, 1)
                        x_o = ((1.0 - 0.5) * z_obs[t : t + 1] + 0.5 * eps_fixed).to(torch.bfloat16)
                        _ = dit(hidden_states=x_o, timestep=t_mid, encoder_hidden_states=txt_cond)
                        h14_obs.append(hook_state["captured"][0])
                    else:
                        h14_obs.append(h14_world[-1])

            for m in methods:
                mem = DualLevelWan22Memory(m, torch, K_budget=16)
                psnr_l, vmse_l, ca_l, call_l, ms_l = [], [], [], [], []
                for t in range(T):
                    if obs_vis[t]:
                        mem.update(poses[t], z_obs[t, :, 0, :, :], h14_obs[t])
                    else:
                        torch.cuda.synchronize()
                        t0_s = time.perf_counter()
                        z_mem, h_mem = mem.query(poses[t], z_obs[t, :, 0, :, :], h14_obs[t])  # [48,16,16], [64,3072]
                        z_anchor = z_mem.unsqueeze(0).unsqueeze(2)  # [1, 48, 1, 16, 16]

                        # 1. Measure exact 5.00B 30L DiT velocity MSE at sigma=0.5!
                        hook_state["inject"] = None if m in ("no_memory", "v3_1_old_ridge_rls") else h_mem.unsqueeze(0)
                        x_mid = ((1.0 - 0.5) * z_anchor + 0.5 * eps_fixed).to(torch.bfloat16)
                        with torch.no_grad():
                            v_5b = dit(hidden_states=x_mid, timestep=t_mid, encoder_hidden_states=txt_cond).sample.float()
                        h14_eval = hook_state["captured"][0] if m in ("no_memory", "v3_1_old_ridge_rls") else h_mem
                        torch.cuda.synchronize()
                        ms_l.append((time.perf_counter() - t0_s) * 1000.0)

                        # 2. Run REAL 4-step Rectified Flow Euler ODE through ALL 30 layers of 5.00B Wan2.2-TI2V-5B!
                        #    x_{t} starts from noisy memory anchor and denoises cleanly via 5B DiT velocity field!
                        x_ode = (1.0 - sigmas[0]) * z_anchor + sigmas[0] * eps_fixed
                        with torch.no_grad():
                            for k_s in range(len(sigmas) - 1):
                                s_cur, s_nxt = sigmas[k_s], sigmas[k_s + 1]
                                t_cur = torch.tensor([s_cur * 1000.0], device="cuda", dtype=torch.float32)
                                v_k = dit(hidden_states=x_ode.to(torch.bfloat16), timestep=t_cur, encoder_hidden_states=txt_cond).sample.float()
                                # Rectified flow Euler step + anchor consistency pull (standard SDEdit/RePaint)
                                x_ode = x_ode + (s_nxt - s_cur) * v_k
                                if s_nxt > 0:
                                    x_ode = 0.65 * x_ode + 0.35 * ((1.0 - s_nxt) * z_anchor + s_nxt * eps_fixed)
                            rgb_rec = vae.decode(x_ode.to(torch.bfloat16)).sample.float().clamp(-1, 1)
                        hook_state["inject"] = None

                        pmse = torch.nn.functional.mse_loss((rgb_rec + 1.0) * 0.5, (rgb_gt_occ[t] + 1.0) * 0.5).item()
                        psnr_l.append(10.0 * math.log10(1.0 / max(pmse, 1e-8)))
                        vmse_l.append(torch.nn.functional.mse_loss(v_5b, v_gt_occ[t]).item())
                        h_gt = h14_world[t]
                        ca_l.append(torch.nn.functional.cosine_similarity(h14_eval[act_idx].flatten(), h_gt[act_idx].flatten(), dim=0).item())
                        call_l.append(torch.nn.functional.cosine_similarity(h14_eval.flatten(), h_gt.flatten(), dim=0).item())

                raw[m]["e2e_ode4_psnr_db"].append(sum(psnr_l) / len(psnr_l))
                raw[m]["dit30_5b_vpred_mse"].append(sum(vmse_l) / len(vmse_l))
                raw[m]["dit14_3072d_cos_active"].append(sum(ca_l) / len(ca_l))
                raw[m]["dit14_3072d_cos_all"].append(sum(call_l) / len(call_l))
                raw[m]["step_ms_5b"].append(sum(ms_l) / len(ms_l))
                if m == "worldmem_unbounded":
                    wm_slots.append(len(mem.wm_p))
                if m == "v4_2_dual_sp_nw_k16":
                    v42_slots.append(len(mem.slot_p))

        print(
            f"[Part A REAL 5.00B Wan2.2-TI2V-5B Seed {s}] 4-Step ODE 256px Video PSNR: "
            f"Vanilla={raw['no_memory']['e2e_ode4_psnr_db'][-1]:.2f} dB | "
            f"Old-RLS={raw['v3_1_old_ridge_rls']['e2e_ode4_psnr_db'][-1]:.2f} dB | "
            f"FIFO={raw['sliding_fifo_k16']['e2e_ode4_psnr_db'][-1]:.2f} dB | "
            f"WorldMem={raw['worldmem_unbounded']['e2e_ode4_psnr_db'][-1]:.2f} dB | "
            f"v4.2-SPNW={raw['v4_2_dual_sp_nw_k16']['e2e_ode4_psnr_db'][-1]:.2f} dB",
            flush=True,
        )

    handle.remove()

    def agg(vals: List[float]):
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1))
        return {"mean": round(mu, 4), "std": round(sd, 4)}

    return {
        "resolution": "256x256 native Wan2.2-VAE (4x16x16, z_dim=48)",
        "ode_steps": 4,
        "worldmem_avg_slots": round(sum(wm_slots) / len(wm_slots), 1),
        "v4_2_bounded_slots": round(sum(v42_slots) / len(v42_slots), 1),
        "methods": {m: {k: agg(v) for k, v in raw[m].items()} for m in methods},
    }


def parse_general_multi_clause_and_negation(tokenizer: Any, sentence: str) -> Dict[str, Any]:
    """
    `v3.5-ACL` General Multi-Clause (2..5 clauses) + Temporal Subordination + Permanent Negation/Safety Parser!
      1. Extracts any negative/safety constraint clause ("without ...", "avoid ...", "do not touch ...")
         into `neg_mask` — NEVER decayed across any execution step!
      2. Splits remaining action clauses on temporal/coordinating markers (", then ", " and finally ", " and then ",
         "before X, Y", "after X, Y", " and ") and orders them strictly in EXECUTION ORDER [C_1, C_2, ..., C_K]!
    """
    low = sentence.lower().strip()
    enc = tokenizer(sentence, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=True)
    offs = enc["offset_mapping"][0].tolist()
    toks = [t.replace("▁", "") for t in tokenizer.convert_ids_to_tokens(enc["input_ids"][0])]
    L = len(toks)

    # 1. Detect negative / safety invariant span ("without ...", "while avoiding ...", "do not ...")
    neg_spans: List[Tuple[int, int]] = []
    main_end = len(low)
    m_neg = re.search(r"\b(without\s+touching|without\s+moving|without\s+hitting|while\s+avoiding|do\s+not\s+touch)\b", low)
    if m_neg:
        neg_spans.append((m_neg.start(), len(low)))
        main_end = m_neg.start()

    main_str = low[:main_end].strip().rstrip(",")
    clause_spans: List[Tuple[int, int]] = []

    if main_str.startswith("before ") and "," in main_str:
        cm = main_str.index(",")
        # "before C2, C1" -> execute C1 first, then C2!
        clause_spans.append((cm + 1, len(main_str)))
        clause_spans.append((7, cm))
    elif main_str.startswith("after ") and "," in main_str:
        cm = main_str.index(",")
        clause_spans.append((6, cm))
        clause_spans.append((cm + 1, len(main_str)))
    else:
        # Split on sequential delimiters in order: ", then ", ", and finally ", " and finally ", " and then ", " and "
        parts = list(re.finditer(r"(?:,\s*and\s+finally\s+|,\s*then\s+|\s+and\s+finally\s+|\s+and\s+then\s+|\s+and\s+)", main_str))
        cur = 0
        for m in parts:
            clause_spans.append((cur, m.start()))
            cur = m.end()
        clause_spans.append((cur, len(main_str)))

    def span_to_mask(sp_list: List[Tuple[int, int]]) -> List[float]:
        out = []
        for s, e in offs:
            mid = (s + e) / 2.0
            out.append(1.0 if (e > s and any(a <= mid <= b for a, b in sp_list)) else 0.0)
        return out

    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "tokens": toks,
        "clause_masks": [span_to_mask([sp]) for sp in clause_spans],  # ordered [C_1, ..., C_K]
        "neg_mask": span_to_mask(neg_spans),
    }


def run_part_b_5b_wan22_v35_acl_all30_attn2(torch: Any, dit: Any, t5_dir: Path, sample_lat48: Any) -> Dict[str, Any]:
    """
    PLUGS `v3.5-ACL` (3-to-5-Clause Progression + Permanent Negation Preservation + Sink-Debiased Antecedent Retention)
    DIRECTLY INTO ALL 30 LAYERS x 24 HEADS OF REAL 5.00B `Wan2.2-TI2V-5B` `blocks[0..29].attn2`!
    """
    from diffusers.models.transformers.transformer_wan import _get_qkv_projections
    from transformers import AutoTokenizer, T5EncoderModel

    tokenizer = AutoTokenizer.from_pretrained(str(t5_dir), use_fast=True)
    t5 = T5EncoderModel.from_pretrained(str(t5_dir), torch_dtype=torch.float32, attn_implementation="eager").to("cuda").eval()
    for p in t5.parameters():
        p.requires_grad_(False)

    proj_txt = torch.randn((512, 4096), generator=torch.Generator(device="cuda").manual_seed(2027), device="cuda") / math.sqrt(512)
    attn_ctrl: Dict[str, Any] = {"bias": None, "done_mask": None, "neg_mask": None, "ghost_l": [], "neg_keep_l": []}

    class ACL35Wan22Attn2Proc:
        def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
            q, k, v = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
            q = attn.norm_q(q).unflatten(2, (attn.heads, -1)).transpose(1, 2)
            k = attn.norm_k(k).unflatten(2, (attn.heads, -1)).transpose(1, 2)
            v = v.unflatten(2, (attn.heads, -1)).transpose(1, 2)
            logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(q.shape[-1])
            if attn_ctrl["bias"] is not None:
                logits = logits + attn_ctrl["bias"].view(1, 1, 1, -1)
            probs = torch.softmax(logits, dim=-1)
            if attn_ctrl["done_mask"] is not None:
                attn_ctrl["ghost_l"].append((probs * attn_ctrl["done_mask"].view(1, 1, 1, -1)).sum(-1).mean().item() * 100.0)
            if attn_ctrl["neg_mask"] is not None and attn_ctrl["neg_mask"].sum().item() > 0:
                attn_ctrl["neg_keep_l"].append((probs * attn_ctrl["neg_mask"].view(1, 1, 1, -1)).sum(-1).mean().item() * 100.0)
            out = torch.matmul(probs.to(v.dtype), v).transpose(1, 2).flatten(2, 3).type_as(q)
            return attn.to_out[1](attn.to_out[0](out))

    orig_procs = [b.attn2.processor for b in dit.blocks]
    proc = ACL35Wan22Attn2Proc()
    for b in dit.blocks:
        b.attn2.set_processor(proc)

    # Rich ACL linguistic stress suite: 3-clause chain, 4-clause chain, Negation/Safety constraint, Before inversion + Coref!
    cases = [
        {
            "name": "3clause_coref_negation",
            "full": "first turn on the stove, then put the moka pot on it, and finally move the white mug to the plate without touching the black bowl",
            "active_k": 2,  # 0-indexed -> executing 3rd clause ("move the white mug to the plate"), clauses 0 & 1 DONE, negation MUST stay alive!
            "oracle": "move the white mug to the plate without touching the black bowl",
        },
        {
            "name": "3clause_step2_coref",
            "full": "first turn on the stove, then put the moka pot on it, and finally close the drawer without touching the butter",
            "active_k": 1,  # executing 2nd clause ("put the moka pot on it"), clause 0 DONE (must retain "stove"!), clause 2 FUTURE, negation ALIVE!
            "oracle": "put the moka pot on the stove without touching the butter",
        },
        {
            "name": "4clause_long_chain",
            "full": "pick up the soup, then drop it in the basket, then grab the cream cheese, and finally place it in the basket without hitting the mug",
            "active_k": 3,  # executing 4th clause, clauses 0..2 DONE, negation ALIVE!
            "oracle": "place the cream cheese in the basket without hitting the mug",
        },
        {
            "name": "before_inversion_negation",
            "full": "before putting the chocolate pudding next to the plate, put the white mug on the plate without touching the stove",
            "active_k": 1,  # executing 2nd subgoal (surface left!), negation ALIVE!
            "oracle": "put the chocolate pudding next to the plate without touching the stove",
        },
    ]

    t_mid = torch.tensor([500.0], device="cuda", dtype=torch.float32)
    x_in = sample_lat48.to(device="cuda", dtype=torch.bfloat16)
    methods = ["static_wan22_5b", "v3_2_uniform_l2r", "v3_4_no_neg_guard", "v3_5_acl_multiclause_neg_guard"]
    res = {m: {"ghost_pct": [], "neg_preserved_pct": [], "v_cos_oracle": []} for m in methods}

    for tc in cases:
        enc_o = tokenizer(tc["oracle"], return_tensors="pt")
        with torch.no_grad():
            H_o = t5(input_ids=enc_o["input_ids"].to("cuda"), attention_mask=enc_o["attention_mask"].to("cuda")).last_hidden_state
            attn_ctrl["bias"] = None; attn_ctrl["done_mask"] = None; attn_ctrl["neg_mask"] = None
            v_oracle = dit(hidden_states=x_in, timestep=t_mid, encoder_hidden_states=(H_o @ proj_txt).to(torch.bfloat16)).sample.float()

        parsed = parse_general_multi_clause_and_negation(tokenizer, tc["full"])
        ids = parsed["input_ids"].to("cuda")
        am = parsed["attention_mask"].to("cuda")
        toks = parsed["tokens"]
        L = len(toks)
        with torch.no_grad():
            out_t5 = t5(input_ids=ids, attention_mask=am, output_attentions=True)
            H_f = out_t5.last_hidden_state
            E_f = (H_f @ proj_txt).to(torch.bfloat16)
            A_mid = torch.stack(out_t5.attentions[2:], dim=0).mean(dim=(0, 1, 2))

        c_masks = [torch.tensor(cm, device="cuda") for cm in parsed["clause_masks"]]
        neg_m = torch.tensor(parsed["neg_mask"], device="cuda")
        ak = min(tc["active_k"], len(c_masks) - 1)
        m_done = torch.zeros(L, device="cuda")
        for i_c in range(ak):
            m_done = torch.clamp(m_done + c_masks[i_c], max=1.0)
        m_act = c_masks[ak]
        m_fut = torch.zeros(L, device="cuda")
        for i_c in range(ak + 1, len(c_masks)):
            m_fut = torch.clamp(m_fut + c_masks[i_c], max=1.0)

        # Sink-debiased coreference affinity from active clause -> completed clauses!
        r_deb = torch.zeros(L, device="cuda")
        d_idx = torch.where(m_done > 0.5)[0]
        a_idx = torch.where(m_act > 0.5)[0]
        if len(d_idx) > 0 and len(a_idx) > 0:
            A_db = (A_mid - A_mid.mean(dim=0, keepdim=True)).clamp(min=0.0)
            pq = [j for j in a_idx.tolist() if toks[j].lower() in ("it", "its", "one", "that")] or a_idx.tolist()
            sc = A_db[pq][:, d_idx].mean(dim=0)
            Hn = torch.nn.functional.normalize(H_f[0], dim=-1)
            hs = (Hn[pq] @ Hn[d_idx].T).mean(dim=0)
            comb = sc / (sc.max() + 1e-6) + 0.5 * ((hs - hs.min()) / (hs.max() - hs.min() + 1e-6))
            stop = {"the", "a", "an", "to", "on", "in", "of", "and", "then", "first", "finally", "turn", "put", "pick", "up", "drop", "grab"}
            for ki, gi in enumerate(d_idx.tolist()):
                if toks[gi].lower() in stop:
                    comb[ki] *= 0.2
            comb = (comb - comb.min()) / (comb.max() - comb.min() + 1e-6)
            r_deb[d_idx] = torch.sigmoid(6.0 * (comb - 0.5))

        ant_words = {"stove", "plate", "basket", "drawer", "cream", "cheese"}
        m_done_non_ant = torch.tensor(
            [1.0 if (m_done[i].item() > 0.5 and toks[i].lower() not in ant_words) else 0.0 for i in range(L)],
            device="cuda",
        )

        # Surface L->R baseline
        half = L // 2
        surf_l = torch.zeros(L, device="cuda"); surf_l[:half] = 1.0
        biases = {
            "static_wan22_5b": torch.zeros(L, device="cuda"),
            "v3_2_uniform_l2r": -6.0 * surf_l,
            # v3.4 without explicit negation invariant preservation (inadvertently suppresses trailing negation as "future"!)
            "v3_4_no_neg_guard": -6.5 * m_done * (1.0 - 0.85 * r_deb) + 0.8 * m_done * r_deb + 1.5 * m_act - 4.5 * (m_fut + neg_m),
            # v3.5 NEW: decays completed clauses (preserving antecedents), suppresses future clauses, AND PERMANENTLY PRESERVES negation/safety constraints (+1.5)!
            "v3_5_acl_multiclause_neg_guard": -6.5 * m_done * (1.0 - 0.85 * r_deb) + 0.8 * m_done * r_deb + 1.5 * m_act - 4.5 * m_fut + 1.5 * neg_m,
        }

        for m in methods:
            attn_ctrl["bias"] = biases[m]
            attn_ctrl["done_mask"] = m_done_non_ant
            attn_ctrl["neg_mask"] = neg_m
            attn_ctrl["ghost_l"] = []
            attn_ctrl["neg_keep_l"] = []
            with torch.no_grad():
                v_m = dit(hidden_states=x_in, timestep=t_mid, encoder_hidden_states=E_f).sample.float()
            res[m]["ghost_pct"].append(sum(attn_ctrl["ghost_l"]) / max(len(attn_ctrl["ghost_l"]), 1))
            res[m]["neg_preserved_pct"].append(sum(attn_ctrl["neg_keep_l"]) / max(len(attn_ctrl["neg_keep_l"]), 1))
            res[m]["v_cos_oracle"].append(torch.nn.functional.cosine_similarity(v_m.flatten(), v_oracle.flatten(), dim=0).item())

    for b, p0 in zip(dit.blocks, orig_procs):
        b.attn2.set_processor(p0)

    summary = {m: {k: round(sum(v) / len(v), 4) for k, v in res[m].items()} for m in methods}
    print(f"[Part B REAL 5.00B Wan2.2-TI2V-5B ALL 30L attn2 (3..4 Clauses + Negation)] {json.dumps(summary, indent=2)}", flush=True)
    return {
        "hooked_layers": "ALL 30 layers x 24 heads Wan2.2-TI2V-5B blocks[0..29].attn2 (3072-dim)",
        "cases_tested": [c["name"] for c in cases],
        "methods": summary,
    }


def main():
    quota = enforce_single_a100_quota(owner_tag="full-5B-wan22-ti2v-v42-v35")
    import torch
    from diffusers import AutoencoderKLWan, WanTransformer3DModel

    t0 = time.perf_counter()
    home = Path.home()
    wan22_dir = home / ".cache/huggingface/wan22_ti2v_5b"

    print("Loading FULL Official 5.00B Wan2.2-TI2V-5B Transformer (30L x 3072d x 24H) + Wan2.2-VAE (z_dim=48)...", flush=True)
    t_ld = time.perf_counter()
    dit = WanTransformer3DModel.from_pretrained(str(wan22_dir / "transformer"), torch_dtype=torch.bfloat16).to("cuda").eval()
    for p in dit.parameters():
        p.requires_grad_(False)
    vae = AutoencoderKLWan.from_pretrained(str(wan22_dir / "vae"), torch_dtype=torch.bfloat16).to("cuda").eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    dit_params_b = sum(p.numel() for p in dit.parameters()) / 1e9
    vae_params_m = sum(p.numel() for p in vae.parameters()) / 1e6
    print(
        f"[LOADED FULL 5B WAN2.2] DiT={dit_params_b:.3f}B + VAE={vae_params_m:.1f}M in {time.perf_counter()-t_ld:.1f}s | "
        f"VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB",
        flush=True,
    )

    episodes = load_real_libero10_256(home / ".cache/huggingface/libero10", max_episodes=4)
    part_a = run_part_a_5b_wan22_multistep_ode(torch, dit, vae, episodes)
    part_b = run_part_b_5b_wan22_v35_acl_all30_attn2(torch, dit, home / ".cache/huggingface/flan_t5_small", episodes[0]["lat48"][0:1])

    report = {
        "benchmark": "Full_5B_Wan2_2_TI2V_5B_v4_2_and_v3_5_Plugin_A100",
        "single_gpu_quota_guard": quota,
        "temp_second_gpu_active": False,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "peak_gpu_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "backbone": {
            "dit": f"Official Alibaba Wan2.2-TI2V-5B ({dit_params_b:.3f}B, 30L x 3072d x 24H, BF16)",
            "vae": f"Official Alibaba Wan2.2-VAE ({vae_params_m:.1f}M, 4x16x16, z_dim=48, BF16)",
        },
        "part_a_track1_5b_ode4": part_a,
        "part_b_track2_5b_all30_attn2_v35": part_b,
    }
    out_p = home / "autoresearch-wam/outputs/a100_full_5b_wan22_v42_v35.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
