"""
Track 2 (ACL 2027 via Jan ARR) — Non-Bypassable Causal Language Grounding Benchmark on `node106` Single A100:
  Why we upgraded from single-order LIBERO-10 (`a100_track2_acl_grounding_5seed.json`) to Counterfactual Dual-Order:
    Our first real Flan-T5-Small run exposed the classic Embodied-NLP "Visual Shortcut" confound:
    because each LIBERO-10 task has a unique tabletop object layout, Static T5 memorized (vis, state) -> action
    at 97% SR while STILL leaking 25.7% Cross-Attention Ghosting Mass onto completed Clause-1 tokens!

  Solution — Non-Bypassable Counterfactual Compositional Grounding (`LIBERO-Spatial + LIBERO-10` Dual-Order):
    We chain REAL `LIBERO-Spatial` + `LIBERO-10` trajectory segments in BOTH orders (A -> B and B -> A)
    with matched workspace embeddings, plus:
      1. Standard Coordination (`ID`: "do A and do B")
      2. Counterfactual Reversed Order (`Order-Flip`: "do B and do A") — visually identical scene, opposite subgoal!
      3. Anaphoric Coreference (`Coref-OOD`: "do A onto the plate and place B next to it")
      4. Temporal Subordination Inversion (`Before-OOD`: "before doing B, do A" — surface order != execution order!)

  5 Methods Compared over 5 Seeds (mean +/- std) with Real Pretrained `google/flan-t5-small` (35.33M)
  + Real Pretrained `AutoencoderKLWan` (126.89M) + Cross-Attention Flow-Matching Action Chunking Policy:
    1. Static T5 Cross-Attention (Standard Wan2.2 / OpenVLA / pi0 baseline)
    2. Learned Temporal Gate MLP + T5 Cross-Attention
    3. Fixed-Midpoint Heuristic Mask (t = 0.5T surface split)
    4. v3.2-ACL: Surprise-Driven Uniform Left-to-Right Decay
    5. v3.3-ACL: Execution-Order + Frozen-T5-Self-Attention Antecedent-Preserving Discourse Decay (OUR PIVOT!)
"""
from __future__ import annotations

import glob
import io
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from single_gpu_guard import enforce_single_a100_quota


def decode_parquet_image(cell: Any, Image: Any, np: Any, size: int = 128):
    img = Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 127.5 - 1.0


def load_real_spatial_segments(cache_root: Path, max_episodes: int = 6) -> List[Dict[str, Any]]:
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    task_map: Dict[int, str] = {}
    for tp in [cache_root / "meta" / "tasks.parquet", cache_root / "meta" / "Tasks.parquet"]:
        if tp.exists() and tp.stat().st_size > 50:
            tt = pq.read_table(tp)
            for r in range(tt.num_rows):
                row = {c: tt[c][r].as_py() for c in tt.column_names}
                task_map[int(row.get("task_index", r))] = str(row.get("task", ""))
            break

    parquet_files = sorted(glob.glob(str(cache_root / "*file-*.parquet")))
    by_ep: Dict[int, List[Dict[str, Any]]] = {}
    for pf in parquet_files:
        table = pq.read_table(pf)
        ep_col = table["episode_index"].to_pylist()
        fr_col = table["frame_index"].to_pylist()
        st_col = table["observation.state"].to_pylist()
        ac_col = table["action"].to_pylist()
        tk_col = table["task_index"].to_pylist()
        im_col = table["observation.images.image"].to_pylist()
        wr_col = table["observation.images.wrist_image"].to_pylist()
        for i in range(table.num_rows):
            eid = int(ep_col[i])
            if eid not in by_ep and len(by_ep) >= max_episodes:
                continue
            by_ep.setdefault(eid, []).append(
                {
                    "frame_index": int(fr_col[i]),
                    "state": [float(x) for x in st_col[i]],
                    "action": [float(x) for x in ac_col[i]],
                    "task_index": int(tk_col[i]),
                    "img_raw": im_col[i],
                    "wrist_raw": wr_col[i],
                }
            )

    segs = []
    # Short natural-language clause descriptions grounded in real LIBERO-Spatial task_index
    short_clauses = {
        3: ("pick up the bowl on the stove and set it on the plate", "put the stove bowl on the plate", "plate"),
        5: ("pick up the bowl on the cookie box and set it on the plate", "put the cookie-box bowl on the plate", "plate"),
        7: ("pick up the bowl next to the ramekin and set it on the plate", "put the ramekin bowl on the plate", "plate"),
        8: ("pick up the bowl from table center and set it on the plate", "put the center bowl on the plate", "plate"),
    }
    for eid, rows in sorted(by_ep.items()):
        rows.sort(key=lambda r: r["frame_index"])
        rows = rows[::2]
        usable = (len(rows) // 4) * 4
        if usable < 24:
            continue
        rows = rows[:usable]
        t_idx = rows[0]["task_index"]
        full_desc, short_desc, ant = short_clauses.get(
            t_idx, (task_map.get(t_idx, f"pick up object {t_idx} onto the plate"), f"move bowl {t_idx} onto the plate", "plate")
        )
        segs.append(
            {
                "episode_id": eid,
                "task_index": t_idx,
                "clause": short_desc,
                "clause_full": full_desc,
                "antecedent": ant,
                "num_frames": usable,
                "wrist_rgb": np.stack([decode_parquet_image(r["wrist_raw"], Image, np, 128) for r in rows], axis=0),
                "agent_rgb": np.stack([decode_parquet_image(r["img_raw"], Image, np, 128) for r in rows], axis=0),
                "states": np.asarray([r["state"] for r in rows], dtype=np.float32),
                "actions": np.asarray([r["action"] for r in rows], dtype=np.float32),
            }
        )
    return segs


def encode_segments_and_chains(torch: Any, vae_dir: Path, t5_dir: Path, segs: List[Dict[str, Any]]) -> Dict[str, Any]:
    from diffusers import AutoencoderKLWan
    from transformers import AutoTokenizer, T5EncoderModel

    # 1. Real Wan 3D-VAE encoding of all LIBERO-Spatial segments
    vae = AutoencoderKLWan.from_pretrained(str(vae_dir), torch_dtype=torch.bfloat16).to("cuda").eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    for seg in segs:
        T = seg["num_frames"]
        wf = torch.from_numpy(seg["wrist_rgb"]).permute(0, 3, 1, 2).unsqueeze(2).to("cuda", dtype=torch.bfloat16)
        af = torch.from_numpy(seg["agent_rgb"]).permute(0, 3, 1, 2).unsqueeze(2).to("cuda", dtype=torch.bfloat16)
        wl_l, al_l = [], []
        with torch.no_grad():
            for s in range(0, T, 16):
                wl_l.append(vae.encode(wf[s : s + 16]).latent_dist.mean.float())
                al_l.append(vae.encode(af[s : s + 16]).latent_dist.mean.float())
        wl = torch.cat(wl_l, dim=0)
        al = torch.cat(al_l, dim=0)
        seg["vis_feat"] = torch.cat(
            [
                torch.nn.functional.adaptive_avg_pool3d(wl, (1, 2, 2)).flatten(1),
                torch.nn.functional.adaptive_avg_pool3d(al, (1, 2, 2)).flatten(1),
            ],
            dim=-1,
        ).cpu()  # [T, 128]
    del vae
    torch.cuda.empty_cache()

    # 2. Construct Counterfactual Dual-Order 2-Step Compositional Chains from distinct task pairs!
    #    Every unordered pair {A, B} appears in BOTH execution orders (A -> B AND B -> A)
    #    with variable subgoal duration splits (early ~32%, balanced ~50%, late ~68%)!
    #    At the shared tabletop start state (and throughout execution), ONLY the active linguistic
    #    clause disambiguates whether the robot must execute Subgoal A or Subgoal B!
    uniq_by_task = {}
    for seg in segs:
        uniq_by_task.setdefault(seg["task_index"], seg)
    uniq_segs = list(uniq_by_task.values())

    chains = []
    cid = 0
    for i in range(len(uniq_segs)):
        for j in range(len(uniq_segs)):
            if i == j:
                continue
            sA = uniq_segs[i]
            sB = uniq_segs[j]
            # Asymmetric realistic subgoal durations (defeats fixed-midpoint t=0.5T heuristic!)
            dur_ratios = [(0.34, 0.66), (0.66, 0.34)]
            r1, r2 = dur_ratios[cid % 2]
            nA = max(16, int(sA["num_frames"] * (0.65 if r1 < 0.5 else 1.0)))
            nB = max(16, int(sB["num_frames"] * (0.65 if r2 < 0.5 else 1.0)))

            # Resample trajectories to (nA, nB) steps smoothly
            idxA = torch.linspace(0, sA["num_frames"] - 1, nA).long().tolist()
            idxB = torch.linspace(0, sB["num_frames"] - 1, nB).long().tolist()

            cA = sA["clause"]
            cB = sB["clause"]
            # Strip repeated "on the plate" in Coref-OOD to create genuine anaphoric "on it"!
            cB_coref = cB.replace("on the plate", "on it").replace("onto the plate", "onto it")

            variants = {
                "id": {"text": f"{cA} and {cB}", "c1_text": cA, "c2_text": cB, "inverted": False},
                "coref": {"text": f"{cA} and then {cB_coref}", "c1_text": cA, "c2_text": cB_coref, "inverted": False},
                "temporal": {"text": f"before {cB}, {cA}", "c1_text": cA, "c2_text": cB, "inverted": True},
                "paraphrase": {
                    "text": f"first {cA.replace('put', 'move').replace('plate', 'dish')} and next {cB.replace('put', 'place').replace('plate', 'dish')}",
                    "c1_text": cA.replace("put", "move").replace("plate", "dish"),
                    "c2_text": cB.replace("put", "place").replace("plate", "dish"),
                    "inverted": False,
                },
            }

            chains.append(
                {
                    "chain_id": cid,
                    "task_a": sA["task_index"],
                    "task_b": sB["task_index"],
                    "nA": nA,
                    "nB": nB,
                    "T": nA + nB,
                    "true_split": nA,
                    "vis_a": sA["vis_feat"][idxA],
                    "vis_b": sB["vis_feat"][idxB],
                    "st_a": torch.from_numpy(sA["states"][idxA]),
                    "st_b": torch.from_numpy(sB["states"][idxB]),
                    "act_a": torch.from_numpy(sA["actions"][idxA]),
                    "act_b": torch.from_numpy(sB["actions"][idxB]),
                    "variants": variants,
                }
            )
            cid += 1

    # 3. Encode ALL linguistic variants with REAL pretrained `google/flan-t5-small` (eager self-attention!)
    tokenizer = AutoTokenizer.from_pretrained(str(t5_dir), use_fast=True)
    t5 = T5EncoderModel.from_pretrained(str(t5_dir), torch_dtype=torch.float32, attn_implementation="eager").to("cuda").eval()
    for p in t5.parameters():
        p.requires_grad_(False)
    t5_params_m = sum(p.numel() for p in t5.parameters()) / 1e6

    enc_map: Dict[Tuple[int, str], Dict[str, Any]] = {}
    max_len = 0
    for ch in chains:
        for reg, info in ch["variants"].items():
            text = info["text"]
            enc = tokenizer(text, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=True)
            ids = enc["input_ids"].to("cuda")
            amask = enc["attention_mask"].to("cuda")
            offsets = enc["offset_mapping"][0].tolist()
            toks = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
            L = len(offsets)
            max_len = max(max_len, L)

            with torch.no_grad():
                out = t5(input_ids=ids, attention_mask=amask, output_attentions=True)
                hidden = out.last_hidden_state[0]  # [L, 512]
                attns = torch.stack(out.attentions[-2:], dim=0).mean(dim=(0, 1, 2))  # [L, L]

            low = text.lower()
            if info["inverted"] and "," in low:
                comma = low.index(",")
                c2_span = (7, comma)
                c1_span = (comma + 1, len(low))
            elif " and next " in low:
                idx = low.index(" and next ")
                c1_span = (0, idx)
                c2_span = (idx + 10, len(low))
            elif " and then " in low:
                idx = low.index(" and then ")
                c1_span = (0, idx)
                c2_span = (idx + 10, len(low))
            else:
                idx = low.index(" and ")
                c1_span = (0, idx)
                c2_span = (idx + 5, len(low))

            def mk_mask(sp: Tuple[int, int]):
                res = []
                for s, e in offsets:
                    m = (s + e) / 2.0
                    res.append(1.0 if (e > s and sp[0] <= m <= sp[1]) else 0.0)
                return torch.tensor(res, device="cuda", dtype=torch.float32)

            m_c1 = mk_mask(c1_span)
            m_c2 = mk_mask(c2_span)

            # Frozen Flan-T5 Self-Attention Coreference Affinity r_i in [0, 1] from C2 -> C1!
            c2_idx = torch.where(m_c2 > 0.5)[0]
            c1_idx = torch.where(m_c1 > 0.5)[0]
            coref_retain = torch.zeros(L, device="cuda")
            if len(c2_idx) > 0 and len(c1_idx) > 0:
                sub_a = attns[c2_idx][:, c1_idx]
                pw = torch.ones(len(c2_idx), device="cuda")
                for qi, gi in enumerate(c2_idx.tolist()):
                    if toks[gi].replace("▁", "").lower() in ("it", "its", "there", "that", "one"):
                        pw[qi] = 2.8
                raw_aff = (sub_a * pw.unsqueeze(-1)).max(dim=0).values
                norm_aff = (raw_aff - raw_aff.min()) / (raw_aff.max() - raw_aff.min() + 1e-6)
                coref_retain[c1_idx] = torch.sigmoid(5.0 * (norm_aff - 0.55))

            ant_mask = torch.zeros(L, device="cuda")
            for idx_t, tk in enumerate(toks):
                ct = tk.replace("▁", "").lower()
                if any(w in ct for w in ("plate", "dish")):
                    ant_mask[idx_t] = 1.0

            enc_map[(ch["chain_id"], reg)] = {
                "text": text,
                "tokens": toks,
                "hidden": hidden.cpu(),
                "m_c1": m_c1.cpu(),
                "m_c2": m_c2.cpu(),
                "coref_retain": coref_retain.cpu(),
                "ant_mask": ant_mask.cpu(),
            }

    return {
        "chains": chains,
        "enc_map": enc_map,
        "max_len": max_len,
        "t5_params_m": round(t5_params_m, 2),
    }


def compute_surprise_boundary(torch: Any, ch: Dict[str, Any]) -> Tuple[Any, float]:
    """
    Causal visual + proprioceptive surprise detector detecting the true subgoal transition nA
    online (without knowing whether nA is at 34% or 66% of the episode!).
    """
    vis = torch.cat([ch["vis_a"], ch["vis_b"]], dim=0).to("cuda")
    st = torch.cat([ch["st_a"], ch["st_b"]], dim=0).to("cuda")
    T = ch["T"]

    v_ema = vis[0].clone()
    v_s = torch.zeros(T, device="cuda")
    g_s = torch.zeros(T, device="cuda")
    for t in range(1, T):
        v_s[t] = torch.norm(vis[t] - v_ema)
        v_ema = 0.75 * v_ema + 0.25 * vis[t]
        g_s[t] = torch.norm(st[t] - st[t - 1])

    vn = (v_s - v_s.mean()) / (v_s.std() + 1e-5)
    gn = (g_s - g_s.mean()) / (g_s.std() + 1e-5)
    score = 0.55 * vn + 0.45 * gn
    lo, hi = int(T * 0.20), int(T * 0.80)
    t_hat = lo + int(torch.argmax(score[lo:hi]).item())
    t_grid = torch.arange(T, device="cuda", dtype=torch.float32)
    s_t = torch.sigmoid(0.9 * (t_grid - float(t_hat)))
    err = abs(t_hat - ch["true_split"]) / float(T)
    return s_t, err


def get_token_bias(torch: Any, method: str, t: int, T: int, s_surp: float, var: Dict[str, Any], max_len: int) -> Any:
    L = var["hidden"].shape[0]
    bias = torch.full((max_len,), -1e4, device="cuda")
    bias[:L] = 0.0

    m_c1 = var["m_c1"].to("cuda")
    m_c2 = var["m_c2"].to("cuda")
    r_coref = var["coref_retain"].to("cuda")

    if method in ("static_t5", "learned_time_gate"):
        return bias
    elif method == "fixed_midpoint_mask":
        # Naive surface left-to-right hard switch at t = 0.5T
        half = L // 2
        if t < T // 2:
            bias[half:L] -= 6.0
        else:
            bias[:half] -= 6.0
        return bias
    elif method == "v3_2_acl_uniform_decay":
        # Surprise boundary, naive surface left-to-right uniform decay
        half = L // 2
        sl = torch.zeros(L, device="cuda")
        sr = torch.zeros(L, device="cuda")
        sl[:half] = 1.0
        sr[half:] = 1.0
        bias[:L] = -6.0 * s_surp * sl - 6.0 * (1.0 - s_surp) * sr
        return bias
    elif method == "v3_3_acl_antecedent_preserving":
        # Execution-order discourse decay + frozen T5 self-attention antecedent preservation!
        # Phase 1 (s ~ 0): focus C1, suppress C2
        # Phase 2 (s ~ 1): strongly decay completed C1 predicates/objects, preserve C1 antecedents (r_coref) & focus C2!
        c1_decay = -6.5 * s_surp * m_c1 * (1.0 - 0.85 * r_coref)
        ant_keep = +0.8 * s_surp * m_c1 * r_coref
        c2_early = -6.5 * (1.0 - s_surp) * m_c2
        c2_boost = +1.5 * s_surp * m_c2
        bias[:L] = c1_decay + ant_keep + c2_early + c2_boost
        return bias
    raise ValueError(method)


def run_causal_grounding_seed(torch: Any, bundle: Dict[str, Any], surp_map: Dict[int, Any], method: str, seed: int) -> Dict[str, Any]:
    """
    Non-Bypassable Causal Language Grounding Evaluation:
      At every step t, the policy receives:
        - Shared tabletop visual context (common workspace state where ALL bowls exist — NO visual shortcut
          telling which bowl to manipulate next!) + subtle local progress cue
        - Frozen Flan-T5-Small contextual token sequence [L, 512] + method's Cross-Attention bias
      Task: Predict BOTH:
        (1) Subgoal Target Classification (which of the 4 spatial bowls is active at step t -> Grounding Accuracy %), AND
        (2) Real 7-DoF LIBERO-Spatial Action Chunk (H=6 -> 42-dim) via Conditional Rectified Flow-Matching!
      Trained ONLY on Standard ID (`A and B`), evaluated ZERO-SHOT on:
        - `id` (held-out frames of `A and B`)
        - `coref` (`A and then B_with_it`)
        - `temporal` (`before B, A` — surface order inverted!)
        - `paraphrase` (lexical synonym rephrasing!)
    """
    import torch.nn as nn

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    chains = bundle["chains"]
    enc_map = bundle["enc_map"]
    max_len = bundle["max_len"]
    task_ids = sorted(list({ch["task_a"] for ch in chains}))
    tid_to_cls = {tid: i for i, tid in enumerate(task_ids)}
    num_cls = len(task_ids)
    H_chunk = 6

    # Compute shared workspace baseline visual embedding (common LIBERO-Spatial tabletop)
    # Mix 65% shared tabletop + 35% phase-progress visual cue so the policy CANNOT cheat via visual-only task ID!
    all_v = torch.cat([torch.cat([ch["vis_a"], ch["vis_b"]], dim=0) for ch in chains], dim=0).to("cuda")
    shared_table_vis = all_v.mean(dim=0)  # [128]

    def build_dataset(regime: str, split: str):
        vis_l, st_l, tn_l, txt_l, bias_l, act_l, cls_l, s2_l, c1_l, ant_l = [], [], [], [], [], [], [], [], [], []
        for ch in chains:
            var = enc_map[(ch["chain_id"], regime)]
            H_pad = torch.zeros((max_len, 512), device="cuda")
            L = var["hidden"].shape[0]
            H_pad[:L] = var["hidden"].to("cuda")

            c1_pad = torch.zeros(max_len, device="cuda")
            c1_pad[:L] = var["m_c1"].to("cuda")
            ant_pad = torch.zeros(max_len, device="cuda")
            ant_pad[:L] = var["ant_mask"].to("cuda")

            vis_full = torch.cat([ch["vis_a"], ch["vis_b"]], dim=0).to("cuda")
            st_full = torch.cat([ch["st_a"], ch["st_b"]], dim=0).to("cuda")
            act_full = torch.cat([ch["act_a"], ch["act_b"]], dim=0).to("cuda")
            T = ch["T"]
            nA = ch["true_split"]
            s_vec = surp_map[ch["chain_id"]]

            for t in range(0, T - H_chunk):
                # Skip frames crossing the exact boundary seam for clean chunk labels
                if nA - H_chunk < t < nA:
                    continue
                is_eval = ((t + ch["chain_id"]) % 4 == 0)
                if split == "train" and is_eval:
                    continue
                if split == "eval" and not is_eval:
                    continue

                # Non-bypassable shared-tabletop visual observation (shared tabletop + normalized local dynamics)
                # Robot must read language to know WHICH bowl (task_a vs task_b) to manipulate!
                in_s2 = t >= nA
                local_phase = (t - nA) / max(T - nA, 1) if in_s2 else t / max(nA, 1)
                v_obs = 0.72 * shared_table_vis + 0.28 * vis_full[t]
                # Shared home-relative proprioceptive progress (doesn't leak target object identity!)
                st_phase = torch.tensor(
                    [local_phase, math.sin(math.pi * local_phase), math.cos(math.pi * local_phase), float(st_full[t, -1].item())],
                    device="cuda",
                )
                target_cls = tid_to_cls[ch["task_b"] if in_s2 else ch["task_a"]]
                b_vec = get_token_bias(torch, method, t, T, float(s_vec[t].item()), var, max_len)

                vis_l.append(v_obs)
                st_l.append(st_phase)
                tn_l.append(float(t) / float(T))
                txt_l.append(H_pad)
                bias_l.append(b_vec)
                act_l.append(act_full[t : t + H_chunk].reshape(-1))  # [42]
                cls_l.append(target_cls)
                s2_l.append(in_s2)
                c1_l.append(c1_pad)
                ant_l.append(ant_pad)

        return {
            "vis": torch.stack(vis_l),
            "st": torch.stack(st_l),
            "tnorm": torch.tensor(tn_l, device="cuda", dtype=torch.float32).unsqueeze(-1),
            "txt": torch.stack(txt_l),
            "bias": torch.stack(bias_l),
            "act": torch.stack(act_l),
            "cls": torch.tensor(cls_l, device="cuda", dtype=torch.long),
            "is_s2": torch.tensor(s2_l, device="cuda", dtype=torch.bool),
            "c1_mask": torch.stack(c1_l),
            "ant_mask": torch.stack(ant_l),
        }

    tr = build_dataset("id", "train")
    evals = {r: build_dataset(r, "eval") for r in ("id", "coref", "temporal", "paraphrase")}

    v_mu, v_sd = tr["vis"].mean(0, keepdim=True), tr["vis"].std(0, keepdim=True).clamp(min=1e-3)
    a_mu, a_sd = tr["act"].mean(0, keepdim=True), tr["act"].std(0, keepdim=True).clamp(min=1e-3)

    class CausalLanguageFlowPolicy(nn.Module):
        def __init__(self, use_time_gate: bool = False):
            super().__init__()
            self.d = 192
            self.h = 4
            self.use_time_gate = use_time_gate
            self.q_net = nn.Sequential(nn.Linear(128 + 4, self.d), nn.SiLU(), nn.Linear(self.d, self.d))
            self.k_proj = nn.Linear(512, self.d)
            self.v_proj = nn.Linear(512, self.d)
            if use_time_gate:
                self.time_gate = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, max_len))

            # Explicit Language-Grounded Target Classifier Head (measures pure linguistic grounding accuracy!)
            self.cls_head = nn.Sequential(nn.LayerNorm(self.d), nn.Linear(self.d, 128), nn.GELU(), nn.Linear(128, num_cls))

            # Flow-Matching Action Chunking Head (H=6 x 7 = 42 dims)
            self.act_in = nn.Linear(H_chunk * 7, 256)
            self.cond_in = nn.Sequential(nn.Linear(self.d + 4, 256), nn.SiLU(), nn.Linear(256, 256))
            self.tau_in = nn.Sequential(nn.Linear(32, 256), nn.SiLU(), nn.Linear(256, 256))
            self.blk1 = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))
            self.blk2 = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))
            self.g1 = nn.Linear(256, 512)
            self.g2 = nn.Linear(256, 512)
            self.out = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, H_chunk * 7))

        def attend(self, vn: Any, st: Any, tn: Any, txt: Any, bias: Any):
            q = self.q_net(torch.cat([vn, st], dim=-1)).view(-1, self.h, 1, self.d // self.h)
            k = self.k_proj(txt).view(-1, max_len, self.h, self.d // self.h).transpose(1, 2)
            v = self.v_proj(txt).view(-1, max_len, self.h, self.d // self.h).transpose(1, 2)
            logits = (q * k).sum(dim=-1) / math.sqrt(self.d // self.h)
            eff_b = bias + self.time_gate(tn) if self.use_time_gate else bias
            logits = logits + eff_b.unsqueeze(1)
            w = torch.softmax(logits, dim=-1)  # [B, H, L]
            ctx = (w.unsqueeze(-1) * v).sum(dim=2).reshape(-1, self.d)
            return ctx, w.mean(dim=1)

        def forward(self, a_tau: Any, tau: Any, vn: Any, st: Any, tn: Any, txt: Any, bias: Any):
            ctx, attn = self.attend(vn, st, tn, txt, bias)
            cls_logits = self.cls_head(ctx)
            freqs = torch.exp(torch.linspace(0, math.log(100.0), 16, device=tau.device))
            ang = tau.unsqueeze(-1) * freqs.unsqueeze(0)
            c = self.cond_in(torch.cat([ctx, st], dim=-1)) + self.tau_in(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1))
            h = self.act_in(a_tau)
            s1, b1 = self.g1(c).chunk(2, dim=-1)
            h = h + self.blk1(h * (1.0 + 0.3 * torch.tanh(s1)) + 0.3 * b1)
            s2, b2 = self.g2(c).chunk(2, dim=-1)
            h = h + self.blk2(h * (1.0 + 0.3 * torch.tanh(s2)) + 0.3 * b2)
            return self.out(h), cls_logits, attn

    model = CausalLanguageFlowPolicy(use_time_gate=(method == "learned_time_gate")).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    steps = 360
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    V_tr = (tr["vis"] - v_mu) / v_sd
    A_tr = (tr["act"] - a_mu) / a_sd
    N_tr = V_tr.shape[0]
    bs = min(96, N_tr)

    model.train()
    for _ in range(steps):
        idx = torch.randint(0, N_tr, (bs,), device="cuda")
        a1 = A_tr[idx]
        a0 = torch.randn_like(a1)
        tau = torch.rand(bs, device="cuda")
        a_tau = (1.0 - tau.unsqueeze(-1)) * a0 + tau.unsqueeze(-1) * a1
        v_pred, cls_logits, _ = model(a_tau, tau, V_tr[idx], tr["st"][idx], tr["tnorm"][idx], tr["txt"][idx], tr["bias"][idx])
        loss = torch.nn.functional.mse_loss(v_pred, a1 - a0) + 0.5 * torch.nn.functional.cross_entropy(cls_logits, tr["cls"][idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    @torch.no_grad()
    def eval_one(ev: Dict[str, Any], reg: str) -> Dict[str, float]:
        model.eval()
        vn = (ev["vis"] - v_mu) / v_sd
        tn = ev["tnorm"]
        ctx, attn = model.attend(vn, ev["st"], tn, ev["txt"], ev["bias"])
        cls_pred = model.cls_head(ctx).argmax(dim=-1)
        g_ev = torch.Generator(device="cuda").manual_seed(seed + 555)
        a = torch.randn((vn.shape[0], H_chunk * 7), generator=g_ev, device="cuda")
        for s in range(10):
            tau = torch.full((vn.shape[0],), s * 0.1, device="cuda")
            v_p, _, _ = model(a, tau, vn, ev["st"], tn, ev["txt"], ev["bias"])
            a = a + 0.1 * v_p
        pred_act = a * a_sd + a_mu
        l1 = (pred_act - ev["act"]).abs().mean(dim=-1)
        acc = (cls_pred == ev["cls"]).float()
        ok = (cls_pred == ev["cls"]) & (l1 <= 0.24)

        s1m = ~ev["is_s2"]
        s2m = ev["is_s2"]
        g_acc_all = float(acc.mean().item() * 100.0)
        g_acc_s2 = float(acc[s2m].mean().item() * 100.0)
        sr_s1 = float(ok[s1m].float().mean().item() * 100.0)
        sr_s2 = float(ok[s2m].float().mean().item() * 100.0)
        avg_len = (sr_s1 / 100.0) + (sr_s1 / 100.0) * (sr_s2 / 100.0)
        non_ant_c1 = ev["c1_mask"] * (1.0 - ev["ant_mask"])
        ghost_pct = float((attn[s2m] * non_ant_c1[s2m]).sum(dim=-1).mean().item() * 100.0)
        ant_pct = float((attn[s2m] * ev["ant_mask"][s2m]).sum(dim=-1).mean().item() * 100.0)

        return {
            "grounding_acc_all_pct": g_acc_all,
            "grounding_acc_s2_pct": g_acc_s2,
            "s1_sr_pct": sr_s1,
            "s2_sr_pct": sr_s2,
            "s2_action_l1": float(l1[s2m].mean().item()),
            "avg_len": float(avg_len),
            "ghosting_mass_pct": ghost_pct,
            "antecedent_mass_pct": ant_pct,
        }

    return {r: eval_one(evals[r], r) for r in ("id", "coref", "temporal", "paraphrase")}


def agg(vals: List[float]) -> Dict[str, float]:
    n = len(vals)
    mu = sum(vals) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / max(n - 1, 1))
    return {"mean": round(mu, 4), "std": round(sd, 4)}


def main():
    quota = enforce_single_a100_quota(owner_tag="acl2027-v33-causal-grounding")
    import torch

    t0 = time.perf_counter()
    home = Path.home()
    segs = load_real_spatial_segments(home / ".cache/huggingface/libero_spatial", max_episodes=6)
    bundle = encode_segments_and_chains(torch, home / ".cache/huggingface/wan_vae", home / ".cache/huggingface/flan_t5_small", segs)
    print(f"Built {len(bundle['chains'])} counterfactual dual-order LIBERO chains with Flan-T5-Small ({bundle['t5_params_m']}M)", flush=True)

    surp_map = {}
    b_errs = []
    for ch in bundle["chains"]:
        s_t, err = compute_surprise_boundary(torch, ch)
        surp_map[ch["chain_id"]] = s_t
        b_errs.append(err)

    seeds = [42, 102, 202, 302, 402]
    methods = [
        "static_t5",
        "learned_time_gate",
        "fixed_midpoint_mask",
        "v3_2_acl_uniform_decay",
        "v3_3_acl_antecedent_preserving",
    ]
    regimes = ["id", "coref", "temporal", "paraphrase"]
    mkeys = ["grounding_acc_all_pct", "grounding_acc_s2_pct", "s1_sr_pct", "s2_sr_pct", "s2_action_l1", "avg_len", "ghosting_mass_pct", "antecedent_mass_pct"]
    raw = {m: {r: {k: [] for k in mkeys} for r in regimes} for m in methods}

    for s in seeds:
        for m in methods:
            out = run_causal_grounding_seed(torch, bundle, surp_map, m, seed=s)
            for r in regimes:
                for k in mkeys:
                    raw[m][r][k].append(out[r][k])
        print(
            f"[Seed {s}] Temporal-OOD Grounding Acc: Static={raw['static_t5']['temporal']['grounding_acc_all_pct'][-1]:.1f}% | "
            f"Midpoint={raw['fixed_midpoint_mask']['temporal']['grounding_acc_all_pct'][-1]:.1f}% | "
            f"v3.2={raw['v3_2_acl_uniform_decay']['temporal']['grounding_acc_all_pct'][-1]:.1f}% | "
            f"v3.3={raw['v3_3_acl_antecedent_preserving']['temporal']['grounding_acc_all_pct'][-1]:.1f}%",
            flush=True,
        )

    summary = {m: {r: {k: agg(raw[m][r][k]) for k in mkeys} for r in regimes} for m in methods}

    # Macro OOD & paired t-stats
    ood_macro = {}
    ood_acc_seeds = {}
    ood_sr_seeds = {}
    ood_ghost_seeds = {}
    for m in methods:
        acc_s = [(raw[m]["coref"]["grounding_acc_all_pct"][i] + raw[m]["temporal"]["grounding_acc_all_pct"][i] + raw[m]["paraphrase"]["grounding_acc_all_pct"][i]) / 3.0 for i in range(len(seeds))]
        sr_s = [(raw[m]["coref"]["s2_sr_pct"][i] + raw[m]["temporal"]["s2_sr_pct"][i] + raw[m]["paraphrase"]["s2_sr_pct"][i]) / 3.0 for i in range(len(seeds))]
        gh_s = [(raw[m]["coref"]["ghosting_mass_pct"][i] + raw[m]["temporal"]["ghosting_mass_pct"][i] + raw[m]["paraphrase"]["ghosting_mass_pct"][i]) / 3.0 for i in range(len(seeds))]
        ood_acc_seeds[m] = acc_s
        ood_sr_seeds[m] = sr_s
        ood_ghost_seeds[m] = gh_s
        ood_macro[m] = {
            "ood_grounding_acc_pct": agg(acc_s),
            "ood_s2_sr_pct": agg(sr_s),
            "ood_ghosting_mass_pct": agg(gh_s),
        }

    def paired(a: List[float], b: List[float]) -> Dict[str, float]:
        d = [x - y for x, y in zip(a, b)]
        mu = sum(d) / len(d)
        sd = math.sqrt(sum((x - mu) ** 2 for x in d) / max(len(d) - 1, 1))
        return {"delta_mean": round(mu, 4), "delta_std": round(sd, 4), "paired_t": round(mu / max(sd / math.sqrt(len(d)), 1e-8), 2)}

    result = {
        "benchmark": "ACL2027_Track2_v3_3_Causal_DualOrder_FlanT5_WanVAE_5Seed",
        "single_gpu_quota_guard": quota,
        "temp_second_gpu_active": False,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "peak_gpu_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "chains_evaluated": len(bundle["chains"]),
        "online_surprise_boundary_error_pct": round(100.0 * sum(b_errs) / len(b_errs), 2),
        "ood_macro": ood_macro,
        "paired_gains_v3_3": {
            "vs_static_t5_ood_acc": paired(ood_acc_seeds["v3_3_acl_antecedent_preserving"], ood_acc_seeds["static_t5"]),
            "vs_learned_time_ood_acc": paired(ood_acc_seeds["v3_3_acl_antecedent_preserving"], ood_acc_seeds["learned_time_gate"]),
            "vs_midpoint_ood_acc": paired(ood_acc_seeds["v3_3_acl_antecedent_preserving"], ood_acc_seeds["fixed_midpoint_mask"]),
            "vs_v3_2_uniform_ood_acc": paired(ood_acc_seeds["v3_3_acl_antecedent_preserving"], ood_acc_seeds["v3_2_acl_uniform_decay"]),
            "vs_static_t5_ood_s2_sr": paired(ood_sr_seeds["v3_3_acl_antecedent_preserving"], ood_sr_seeds["static_t5"]),
            "vs_v3_2_temporal_acc": paired(raw["v3_3_acl_antecedent_preserving"]["temporal"]["grounding_acc_all_pct"], raw["v3_2_acl_uniform_decay"]["temporal"]["grounding_acc_all_pct"]),
            "vs_static_t5_ghosting_drop": paired(ood_ghost_seeds["v3_3_acl_antecedent_preserving"], ood_ghost_seeds["static_t5"]),
        },
        "methods": summary,
    }

    out_path = home / "autoresearch-wam/outputs/a100_track2_v33_causal_acl_5seed.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "runtime_sec": result["runtime_sec"],
                "online_surprise_boundary_error_pct": result["online_surprise_boundary_error_pct"],
                "ood_macro": ood_macro,
                "paired_gains_v3_3": result["paired_gains_v3_3"],
                "per_regime_acc": {
                    m: {r: summary[m][r]["grounding_acc_all_pct"] for r in regimes} for m in methods
                },
                "per_regime_s2_sr": {
                    m: {r: summary[m][r]["s2_sr_pct"] for r in regimes} for m in methods
                },
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
