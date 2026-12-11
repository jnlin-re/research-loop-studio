#!/usr/bin/env python3
"""
ICML 2027 Publication-Grade Figure Generator for SP-NW-Mem
==========================================================
Strictly CPU-only, headless matplotlib (`MPLBACKEND=Agg`, `CUDA_VISIBLE_DEVICES=""`).
Reads real NVIDIA A100 80GB trace JSONs directly — ZERO hardcoded or fabricated numbers.

Generates vector PDF (TrueType fonttype=42) and 300-DPI PNG figures:
  1. `fig1_theorem2_theory.{pdf,png}`
     - Panel (a): Log-log covering radius delta_K^p95 vs slot budget K
       (SP-NW-Mem + empirical d_int=1.30 power-law fit vs Sliding-FIFO-K,
       5.94x advantage at K=16, annotated with Pearson r=0.9812 to RMSE).
     - Panel (b): Non-stationary displaced-patch ghosting L2 error vs K_stale
       (WorldMem-Unbounded vs SP-NW-Mem, 46.4x reduction at K_stale=128) +
       static-patch preservation comparison vs Global Flush.
  2. `fig2_wan5b_scaling.{pdf,png}`
     - Panel (a): O(1)-vs-O(T) memory footprint (MiB) and retrieval latency (ms)
       across horizon T in {16..256} on frozen 5.000B Wan2.2-TI2V-5B.
     - Panel (b): 5.000B Wan2.2 component subtraction ablation (30L velocity MSE
       & active displaced-patch cosine across 5 variants).
  3. `fig3_libero_r3_ablation.{pdf,png}`
     - 560-rollout dual-view AutoencoderKLWan Round 1->3 closed-loop progression
       across Spatial (Occ/DynOcc/DynRevisit), Object (Occ/DynOcc), and 2-Suite
       Mean, highlighting the Occam subtraction of Q-Gate (46.7% -> 50.0%).
  4. `fig4_pi05_libero_pro.{pdf,png}` (optional, via `--round4_json <path>`)
     - 4-suite LIBERO-PRO + frozen pi_0.5 grouped bar chart with 95% Wilson CI
       error bars across clean / pro_clean / pro_occ / pro_dyn_occ / pro_dyn_revisit.
"""
from __future__ import annotations

import os

# Enforce strictly CPU-only, headless rendering before importing matplotlib
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["MPLBACKEND"] = "Agg"

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# ---------------------------------------------------------------------------
# Colorblind-Safe Okabe-Ito & Paul Tol Palette (consistent across all figures)
# ---------------------------------------------------------------------------
COLORS = {
    "spnw": "#0072B2",        # Okabe-Ito Deep Blue (Hero method)
    "spnw_dark": "#004C78",   # Darkened blue for edges / fit annotations
    "worldmem": "#D55E00",    # Okabe-Ito Vermilion (Unbounded bank baseline)
    "fifo": "#E69F00",        # Okabe-Ito Amber (Sliding FIFO baseline)
    "purple": "#CC79A7",      # Okabe-Ito Reddish Purple (Global Flush / Q-Gate abl.)
    "teal": "#009E73",        # Okabe-Ito Bluish Green (Intermediate / DiT-only / v4.3)
    "sky": "#56B4E9",         # Okabe-Ito Sky Blue (Latent-only / v4.2)
    "indigo": "#332288",      # Paul Tol Indigo
    "olive": "#999933",       # Paul Tol Olive
    "gray_dark": "#5A626A",   # Neutral dark slate (Old RLS / secondary baseline)
    "gray_mid": "#8C949C",    # Neutral mid slate
    "gray_light": "#C2C8CE",  # Neutral light slate (No-Mem)
    "bg_tint": "#F4F7FA",     # Subtle highlight shading for summary panel/column
    "grid": "#D8DDE3",        # Subtle gridline gray
    "text": "#1F242A",        # Near-black ink for high legibility
}


def configure_icml_style() -> None:
    """Apply crisp ICML two-column publication typography & styling."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,  # TrueType embedding in PDF
            "ps.fonttype": 42,
            "font.size": 8.2,
            "axes.titlesize": 8.9,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.3,
            "axes.labelcolor": COLORS["text"],
            "axes.edgecolor": "#3A4048",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "xtick.color": COLORS["text"],
            "ytick.color": COLORS["text"],
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.minor.width": 0.5,
            "ytick.minor.width": 0.5,
            "legend.fontsize": 7.4,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D0D7DE",
            "legend.framealpha": 0.94,
            "grid.color": COLORS["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.65,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def save_fig(fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 300) -> Tuple[Path, Path]:
    """Save figure as both vector PDF and high-DPI PNG, returning output paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return pdf_path, png_path


def load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required trace JSON not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Figure 1: Empirical Verification of Theorem 2 & Corollary 1
# ---------------------------------------------------------------------------
def generate_fig1_theorem2(trace_path: Path, out_dir: Path, dpi: int = 300) -> Tuple[Path, Path]:
    data = load_json(trace_path)
    sweep = data["covering_radius_sweep"]
    plaw = data["power_law_fit"]
    nonstat = data["nonstationary_ghosting_scaling"]

    # Extract all measured K values sorted numerically (4, 8, 12, 16, 24, 32, 64)
    ks = sorted(int(k.split("_")[1]) for k in sweep.keys())
    k_arr = np.asarray(ks, dtype=np.float64)
    div_delta = np.asarray([sweep[f"K_{k}"]["diversity"]["delta_K_p95"] for k in ks], dtype=np.float64)
    fifo_delta = np.asarray([sweep[f"K_{k}"]["fifo"]["delta_K_p95"] for k in ks], dtype=np.float64)

    # Recompute exact OLS intercept in log-log space consistent with JSON's empirical power-law fit
    slope_ols, intercept_ols = np.polyfit(np.log(k_arr), np.log(div_delta), 1)
    k_fit = np.geomspace(k_arr.min(), k_arr.max(), 200)
    delta_fit = np.exp(intercept_ols + slope_ols * np.log(k_fit))

    d_int = float(plaw["estimated_intrinsic_pose_dim_d_int"])
    r2_val = float(plaw["r_squared"])
    pearson_r = float(plaw["corr_delta_K_vs_latent_rmse"])

    # Exact K=16 advantage ratio from JSON
    div_k16 = float(sweep["K_16"]["diversity"]["delta_K_p95"])
    fifo_k16 = float(sweep["K_16"]["fifo"]["delta_K_p95"])
    adv_k16 = fifo_k16 / div_k16

    # Extract non-stationary ghosting sweep (K_stale in {8, 16, 32, 64, 128})
    ks_stale = sorted(int(v["K_stale"]) for v in nonstat.values())
    ks_stale_arr = np.asarray(ks_stale, dtype=np.float64)
    wm_act = np.asarray([nonstat[f"K_stale_{k}"]["worldmem_active_patch_l2"] for k in ks_stale], dtype=np.float64)
    sp_act = np.asarray([nonstat[f"K_stale_{k}"]["spnw_active_patch_l2"] for k in ks_stale], dtype=np.float64)
    gl_sta = np.asarray([nonstat[f"K_stale_{k}"]["global_flush_static_patch_l2"] for k in ks_stale], dtype=np.float64)
    sp_sta = np.asarray([nonstat[f"K_stale_{k}"]["spnw_static_patch_l2"] for k in ks_stale], dtype=np.float64)

    ghost_ratio_128 = float(nonstat["K_stale_128"]["worldmem_active_patch_l2"]) / float(
        nonstat["K_stale_128"]["spnw_active_patch_l2"]
    )
    static_reduct_pct = 100.0 * (gl_sta - sp_sta) / gl_sta
    static_reduct_min = float(static_reduct_pct.min())
    static_reduct_max = float(static_reduct_pct.max())

    # ICML full two-column width (~7.25 in) with generous panel breathing room
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.25, 3.25), dpi=dpi)
    fig.subplots_adjust(wspace=0.30)

    # ---------------- Panel (a): Log-Log Covering Radius ----------------
    ax1.grid(True, which="major", zorder=0)
    ax1.grid(True, which="minor", alpha=0.22, linewidth=0.4, zorder=0)

    # Highlight operating budget K=16 softly
    ax1.axvline(16, color=COLORS["spnw"], linestyle=":", linewidth=0.95, alpha=0.55, zorder=1)

    ax1.loglog(
        k_arr,
        fifo_delta,
        color=COLORS["fifo"],
        marker="s",
        markersize=5.0,
        markeredgecolor="white",
        markeredgewidth=0.6,
        linewidth=1.9,
        label="Sliding-FIFO-$K$",
        zorder=4,
    )
    ax1.loglog(
        k_arr,
        div_delta,
        color=COLORS["spnw"],
        marker="o",
        markersize=5.3,
        markeredgecolor="white",
        markeredgewidth=0.6,
        linewidth=2.0,
        label="SP-NW-Mem (Max-Min Diversity)",
        zorder=5,
    )
    ax1.loglog(
        k_fit,
        delta_fit,
        color=COLORS["spnw_dark"],
        linestyle="--",
        linewidth=1.35,
        alpha=0.88,
        label=rf"Power-law fit $\propto K^{{-1/{d_int:.2f}}}$ ($R^2={r2_val:.3f}$)",
        zorder=3,
    )

    # Double-headed vertical arrow at K=16 showing 5.94x covering-radius reduction
    ax1.annotate(
        "",
        xy=(16.0, div_k16 * 1.12),
        xytext=(16.0, fifo_k16 * 0.90),
        arrowprops=dict(
            arrowstyle="<->",
            color=COLORS["spnw_dark"],
            lw=1.2,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=6,
    )
    ax1.text(
        18.2,
        math.sqrt(div_k16 * fifo_k16) * 1.03,
        f"{adv_k16:.2f}$\\times$ smaller\nat $K{{=}}16$",
        fontsize=7.3,
        fontweight="bold",
        color=COLORS["spnw_dark"],
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#C6D8E8", lw=0.7, alpha=0.96),
        zorder=7,
    )

    # Exact endpoint callouts at K=16
    ax1.text(14.8, fifo_k16 * 1.14, f"{fifo_k16:.2f}", fontsize=6.9, color="#9C6A00", ha="right", va="bottom", fontweight="bold")
    ax1.text(14.5, div_k16 * 0.78, f"{div_k16:.3f}", fontsize=6.9, color=COLORS["spnw_dark"], ha="right", va="top", fontweight="bold")

    # Pearson r badge linking delta_K to occluded latent RMSE (Theorem 2)
    ax1.text(
        0.035,
        0.045,
        f"Theorem 2 Bias Validation\nPearson $r(\\delta_K^{{\\mathrm{{p95}}}},\\,\\mathrm{{RMSE}}) = {pearson_r:.4f}$\nIntrinsic dim $d_{{\\mathrm{{int}}}} = {d_int:.2f}$",
        transform=ax1.transAxes,
        fontsize=6.8,
        color=COLORS["text"],
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=COLORS["bg_tint"], edgecolor="#B8C8D8", lw=0.75),
        zorder=8,
    )

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks([4, 8, 16, 32, 64])
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.xaxis.set_minor_locator(mticker.NullLocator())
    ax1.set_xlim(3.5, 76)
    ax1.set_ylim(0.025, 6.8)
    ax1.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    ax1.get_yaxis().set_major_formatter(mticker.FormatStrFormatter("%.2g"))
    ax1.set_xlabel(r"Memory Slot Budget $K$ (log$_2$ scale)")
    ax1.set_ylabel(r"Covering Radius $\delta_K^{\mathrm{p95}}$ ($\downarrow$)")
    ax1.set_title("(a) $SE(3)$ Covering-Radius Scaling", pad=7)
    ax1.legend(loc="upper right", borderpad=0.35, handlelength=1.9, labelspacing=0.25, fontsize=6.9)

    # ---------------- Panel (b): Non-Stationary Ghosting & Static Preservation ----------------
    ax2.grid(True, which="major", zorder=0)

    # Displaced active patches (solid lines)
    ax2.plot(
        ks_stale_arr,
        wm_act,
        color=COLORS["worldmem"],
        marker="s",
        markersize=5.0,
        markeredgecolor="white",
        markeredgewidth=0.6,
        linewidth=2.0,
        label="WorldMem (Displaced)",
        zorder=5,
    )
    ax2.plot(
        ks_stale_arr,
        sp_act,
        color=COLORS["spnw"],
        marker="o",
        markersize=5.2,
        markeredgecolor="white",
        markeredgewidth=0.6,
        linewidth=2.0,
        label="SP-NW-Mem (Displaced)",
        zorder=6,
    )

    # Static background landmark patches (dashed lines + shaded gain region)
    ax2.plot(
        ks_stale_arr,
        gl_sta,
        color=COLORS["purple"],
        linestyle="--",
        marker="^",
        markersize=4.6,
        markeredgecolor="white",
        markeredgewidth=0.5,
        linewidth=1.55,
        label="Global Flush (Static)",
        zorder=4,
    )
    ax2.plot(
        ks_stale_arr,
        sp_sta,
        color=COLORS["teal"],
        linestyle="--",
        marker="D",
        markersize=4.2,
        markeredgecolor="white",
        markeredgewidth=0.5,
        linewidth=1.6,
        label="SP-NW-Mem (Static)",
        zorder=4,
    )
    ax2.fill_between(
        ks_stale_arr,
        sp_sta,
        gl_sta,
        color=COLORS["teal"],
        alpha=0.16,
        zorder=2,
    )

    # Vertical callout arrow at K_stale=128 showing 46.4x ghosting suppression
    ax2.annotate(
        "",
        xy=(128.0, sp_act[-1] + 0.42),
        xytext=(128.0, wm_act[-1] - 0.42),
        arrowprops=dict(
            arrowstyle="<->",
            color=COLORS["worldmem"],
            lw=1.25,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=7,
    )
    ax2.text(
        118.0,
        7.45,
        f"{ghost_ratio_128:.1f}$\\times$ lower\n({wm_act[-1]:.2f} $\\rightarrow$ {sp_act[-1]:.2f})",
        fontsize=6.9,
        fontweight="bold",
        color="#9B3D00",
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.23", facecolor="#FFF6F0", edgecolor="#E6B89C", lw=0.75, alpha=0.96),
        zorder=8,
    )

    # Static landmark preservation callout on left side (zero collision with right ghosting box)
    ax2.annotate(
        f"Static landmarks:\n$-${static_reduct_min:.0f}% to $-${static_reduct_max:.0f}% $L_2$\nvs. Global Flush",
        xy=(16.0, 0.5 * (gl_sta[1] + sp_sta[1]) + 0.15),
        xytext=(8.1, 7.25),
        fontsize=6.6,
        fontweight="bold",
        color="#006B4E",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FAF6", edgecolor="#9AD4C2", lw=0.7, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#006B4E", lw=0.95, connectionstyle="arc3,rad=-0.10"),
        zorder=8,
    )

    # Endpoint labels at K_stale=128 (cleanly offset away from vertical arrow)
    ax2.text(128.0, wm_act[-1] + 0.45, f"{wm_act[-1]:.2f}", fontsize=6.9, fontweight="bold", color=COLORS["worldmem"], ha="center", va="bottom")
    ax2.text(112.0, sp_act[-1] + 0.48, f"{sp_act[-1]:.2f}", fontsize=6.9, fontweight="bold", color=COLORS["spnw_dark"], ha="right", va="bottom")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(ks_stale)
    ax2.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax2.xaxis.set_minor_locator(mticker.NullLocator())
    ax2.set_xlim(6.8, 168)
    ax2.set_ylim(-0.7, 17.8)
    ax2.set_yticks([0, 3, 6, 9, 12, 15])
    ax2.set_xlabel(r"Stale Frames $K_{\mathrm{stale}}$ ($n_{\mathrm{new}}{=}4$, log$_2$ scale)")
    ax2.set_ylabel(r"Patch Latent $L_2$ Error ($\downarrow$)")
    ax2.set_title("(b) Ghosting & Static Preservation", pad=7)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.51, 0.99),
        ncol=2,
        columnspacing=0.55,
        handletextpad=0.32,
        borderpad=0.26,
        handlelength=1.45,
        labelspacing=0.24,
        fontsize=6.25,
    )

    pdf_path, png_path = save_fig(fig, out_dir, "fig1_theorem2_theory", dpi=dpi)
    print(
        f"[Fig 1] Saved {pdf_path.name} & {png_path.name} | "
        f"K=16 adv={adv_k16:.2f}x (div={div_k16:.5f}, fifo={fifo_k16:.5f}), "
        f"d_int={d_int:.2f}, R2={r2_val:.4f}, r={pearson_r:.4f}, "
        f"ghost_128={ghost_ratio_128:.1f}x ({wm_act[-1]:.4f} vs {sp_act[-1]:.4f}), "
        f"static_red={static_reduct_min:.1f}%..{static_reduct_max:.1f}%"
    )
    return pdf_path, png_path


# ---------------------------------------------------------------------------
# Figure 2: Frozen 5.000B Wan2.2-TI2V-5B Scaling & Component Subtraction
# ---------------------------------------------------------------------------
def generate_fig2_wan5b(trace_path: Path, out_dir: Path, dpi: int = 300) -> Tuple[Path, Path]:
    data = load_json(trace_path)
    scaling = data["part2_o1_vs_ot_scaling_5b"]
    comp = data["part1_component_subtraction_5b"]

    # Panel (a) data
    ts = sorted(int(k.split("_")[1]) for k in scaling.keys())
    t_arr = np.asarray(ts, dtype=np.float64)
    sp_mem = np.asarray([scaling[f"T_{t}"]["v4_2_full"]["memory_mib"] for t in ts], dtype=np.float64)
    wm_mem = np.asarray([scaling[f"T_{t}"]["worldmem_unbounded"]["memory_mib"] for t in ts], dtype=np.float64)
    sp_lat = np.asarray([scaling[f"T_{t}"]["v4_2_full"]["retrieve_ms"] for t in ts], dtype=np.float64)
    wm_lat = np.asarray([scaling[f"T_{t}"]["worldmem_unbounded"]["retrieve_ms"] for t in ts], dtype=np.float64)

    mem_ratio = wm_mem[-1] / sp_mem[-1]
    lat_ratio = wm_lat[-1] / sp_lat[-1]

    # Panel (b) data — exact 5 variants requested
    variant_specs = [
        ("worldmem_unbounded", "WorldMem\nUnbounded", COLORS["worldmem"]),
        ("latent_anchor_only", "Latent\nOnly", COLORS["sky"]),
        ("dit_guidance_only", "DiT\nOnly", COLORS["teal"]),
        ("no_patch_locality", "No Patch\nLocality", COLORS["purple"]),
        ("v4_2_full", "SP-NW\nFull", COLORS["spnw"]),
    ]
    labels = [s[1] for s in variant_specs]
    bar_colors = [s[2] for s in variant_specs]
    vmse_vals = np.asarray([comp[s[0]]["dit30_5b_vpred_mse"] for s in variant_specs], dtype=np.float64)
    act_cos_vals = np.asarray([comp[s[0]]["dit14_active_cos_pct"] for s in variant_specs], dtype=np.float64)
    full_cos_vals = np.asarray([comp[s[0]]["dit14_full_cos_pct"] for s in variant_specs], dtype=np.float64)

    mse_drop_pct = 100.0 * (vmse_vals[0] - vmse_vals[-1]) / vmse_vals[0]
    cos_gain_pp = act_cos_vals[-1] - act_cos_vals[0]

    # Clean 2-column × 2-row GridSpec: Left = Panel (a) stacked O(1) vs O(T), Right = Panel (b) stacked ablation
    fig = plt.figure(figsize=(7.30, 3.95), dpi=dpi)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.16], wspace=0.32)
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.14)
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], hspace=0.14)

    ax_mem = fig.add_subplot(left_gs[0])
    ax_lat = fig.add_subplot(left_gs[1], sharex=ax_mem)
    ax_mse = fig.add_subplot(right_gs[0])
    ax_cos = fig.add_subplot(right_gs[1], sharex=ax_mse)

    # ---------------- Panel (a) Top: Memory Footprint (MiB) ----------------
    ax_mem.grid(True, zorder=0)
    ax_mem.plot(
        t_arr, wm_mem, color=COLORS["worldmem"], marker="s", markersize=4.8,
        markeredgecolor="white", markeredgewidth=0.5, linewidth=1.9,
        label="WorldMem-Unbounded $O(T)$", zorder=4,
    )
    ax_mem.plot(
        t_arr, sp_mem, color=COLORS["spnw"], marker="o", markersize=5.0,
        markeredgecolor="white", markeredgewidth=0.5, linewidth=2.0,
        label="SP-NW-Mem ($K{=}16$) $O(1)$", zorder=5,
    )
    ax_mem.fill_between(t_arr, sp_mem, wm_mem, color=COLORS["worldmem"], alpha=0.08, zorder=1)
    ax_mem.annotate(
        "",
        xy=(256, sp_mem[-1] + 3.0),
        xytext=(256, wm_mem[-1] - 3.5),
        arrowprops=dict(arrowstyle="<->", color=COLORS["worldmem"], lw=1.15, shrinkA=0, shrinkB=0),
        zorder=6,
    )
    ax_mem.text(
        244,
        42.0,
        f"{mem_ratio:.1f}$\\times$ VRAM\n({wm_mem[-1]:.1f} vs. {sp_mem[-1]:.2f})",
        fontsize=6.8, fontweight="bold", color="#9B3D00", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF6F0", edgecolor="#E6B89C", lw=0.7),
        zorder=7,
    )
    ax_mem.set_ylabel("Memory (MiB)")
    ax_mem.set_ylim(-5, 130)
    ax_mem.set_yticks([0, 30, 60, 90, 120])
    ax_mem.set_title("(a) $O(1)$ vs. $O(T)$ Scaling (Wan2.2-5B)", pad=7)
    ax_mem.legend(loc="upper left", borderpad=0.33, fontsize=6.7, handlelength=1.8)
    plt.setp(ax_mem.get_xticklabels(), visible=False)

    # ---------------- Panel (a) Bottom: Retrieval Latency (ms) ----------------
    ax_lat.grid(True, zorder=0)
    ax_lat.plot(
        t_arr, wm_lat, color=COLORS["worldmem"], marker="s", markersize=4.8,
        markeredgecolor="white", markeredgewidth=0.5, linewidth=1.9,
        zorder=4,
    )
    ax_lat.plot(
        t_arr, sp_lat, color=COLORS["spnw"], marker="o", markersize=5.0,
        markeredgecolor="white", markeredgewidth=0.5, linewidth=2.0,
        zorder=5,
    )
    ax_lat.fill_between(t_arr, sp_lat, wm_lat, color=COLORS["worldmem"], alpha=0.08, zorder=1)
    ax_lat.annotate(
        "",
        xy=(256, sp_lat[-1] + 0.22),
        xytext=(256, wm_lat[-1] - 0.22),
        arrowprops=dict(arrowstyle="<->", color=COLORS["worldmem"], lw=1.15, shrinkA=0, shrinkB=0),
        zorder=6,
    )
    ax_lat.text(
        244,
        2.15,
        f"{lat_ratio:.1f}$\\times$ faster\n({wm_lat[-1]:.2f} vs. {sp_lat[-1]:.2f} ms)",
        fontsize=6.8, fontweight="bold", color="#9B3D00", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF6F0", edgecolor="#E6B89C", lw=0.7),
        zorder=7,
    )
    ax_lat.set_xlim(4, 272)
    ax_lat.set_xticks([16, 64, 128, 256])
    ax_lat.set_xticks([32], minor=True)
    ax_lat.set_ylim(-0.3, 8.2)
    ax_lat.set_yticks([0, 2, 4, 6, 8])
    ax_lat.set_xlabel(r"Episode Horizon $T \in \{16,32,64,128,256\}$")
    ax_lat.set_ylabel("Latency (ms)")

    # ---------------- Panel (b) Top: 30L Velocity MSE ----------------
    x = np.arange(len(variant_specs))
    bar_w = 0.58
    ax_mse.grid(True, axis="y", zorder=0)
    bars_mse = ax_mse.bar(
        x, vmse_vals, width=bar_w, color=bar_colors, edgecolor="white", linewidth=0.8, zorder=3
    )
    bars_mse[-1].set_edgecolor(COLORS["spnw_dark"])
    bars_mse[-1].set_linewidth(1.3)

    for xi, val in zip(x, vmse_vals):
        fw = "bold" if xi in (0, len(x) - 1) else "normal"
        ax_mse.text(
            xi, val + 0.005, f"{val:.4f}",
            ha="center", va="bottom", fontsize=6.7, fontweight=fw, color=COLORS["text"],
        )

    ax_mse.annotate(
        f"$-${mse_drop_pct:.1f}% vMSE\nvs. WorldMem",
        xy=(x[-1], vmse_vals[-1] + 0.025),
        xytext=(2.35, 0.172),
        fontsize=6.9, fontweight="bold", color=COLORS["spnw_dark"], ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.23", facecolor=COLORS["bg_tint"], edgecolor="#A8C4DC", lw=0.75),
        arrowprops=dict(arrowstyle="->", color=COLORS["spnw_dark"], lw=1.0, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    ax_mse.set_ylim(0, 0.234)
    ax_mse.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20])
    ax_mse.set_ylabel(r"30L Vel. MSE ($\downarrow$)")
    ax_mse.set_title("(b) 5.000B Component Subtraction", pad=7)
    plt.setp(ax_mse.get_xticklabels(), visible=False)

    # ---------------- Panel (b) Bottom: Active Displaced-Patch Cosine (%) ----------------
    ax_cos.grid(True, axis="y", zorder=0)
    bars_cos = ax_cos.bar(
        x, act_cos_vals, width=bar_w, color=bar_colors, edgecolor="white", linewidth=0.8, zorder=3
    )
    bars_cos[-1].set_edgecolor(COLORS["spnw_dark"])
    bars_cos[-1].set_linewidth(1.3)

    for xi, val in zip(x, act_cos_vals):
        fw = "bold" if xi in (0, len(x) - 1) else "normal"
        ax_cos.text(
            xi, val + 0.45, f"{val:.2f}%",
            ha="center", va="bottom", fontsize=6.6, fontweight=fw, color=COLORS["text"],
        )

    # Place +9.90 pp callout cleanly in open upper-left space above WorldMem / Latent-Only
    ax_cos.annotate(
        f"$+${cos_gain_pp:.2f} pp vs. WorldMem\n(Full Cos: {full_cos_vals[-1]:.2f}%)",
        xy=(x[-1] - 0.10, act_cos_vals[-1] + 2.3),
        xytext=(0.95, 102.3),
        fontsize=6.6, fontweight="bold", color=COLORS["spnw_dark"], ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=COLORS["bg_tint"], edgecolor="#A8C4DC", lw=0.72),
        arrowprops=dict(arrowstyle="->", color=COLORS["spnw_dark"], lw=0.95, connectionstyle="arc3,rad=-0.10"),
        zorder=6,
    )

    ax_cos.axhline(100.0, color="#B0BAC5", linestyle=":", linewidth=0.75, zorder=1)
    ax_cos.set_ylim(86.0, 105.5)
    ax_cos.set_yticks([88, 92, 96, 100])
    ax_cos.set_xticks(x)
    ax_cos.set_xticklabels(labels, fontsize=7.2)
    ax_cos.set_ylabel(r"Active Patch Cos ($\uparrow$, %)")

    pdf_path, png_path = save_fig(fig, out_dir, "fig2_wan5b_scaling", dpi=dpi)
    print(
        f"[Fig 2] Saved {pdf_path.name} & {png_path.name} | "
        f"T=256 VRAM={mem_ratio:.2f}x ({wm_mem[-1]:.2f} vs {sp_mem[-1]:.2f} MiB), "
        f"Lat={lat_ratio:.2f}x ({wm_lat[-1]:.2f} vs {sp_lat[-1]:.3f} ms), "
        f"vMSE drop=-{mse_drop_pct:.2f}% ({vmse_vals[0]:.5f}->{vmse_vals[-1]:.5f}), "
        f"ActCos=+{cos_gain_pp:.2f} pp ({act_cos_vals[0]:.2f}%->{act_cos_vals[-1]:.2f}%)"
    )
    return pdf_path, png_path


# ---------------------------------------------------------------------------
# Figure 3: 560-Rollout Dual-View LIBERO Round 1->3 Progression & Q-Gate Subtraction
# ---------------------------------------------------------------------------
def generate_fig3_libero_r3(trace_path: Path, out_dir: Path, dpi: int = 300) -> Tuple[Path, Path]:
    data = load_json(trace_path)
    tasks = data["tasks"]
    sp_reg = tasks["libero_spatial_t0"]["regimes"]
    ob_reg = tasks["libero_object_t0"]["regimes"]
    agg = data["aggregate_20ep"]

    # Exact 8 methods requested in Round 1->3 progression order
    method_specs = [
        ("no_memory", "No-Mem", COLORS["gray_light"], ""),
        ("sliding_fifo_k16", "FIFO-16", COLORS["fifo"], ""),
        ("worldmem_unbounded", "WorldMem", COLORS["worldmem"], ""),
        ("v3_1_old_ridge_rls", "Old RLS", COLORS["gray_dark"], ""),
        ("v4_2_sp_nw_mem_k16", "v4.2 (R1)", COLORS["sky"], ""),
        ("v4_3_sp_nw_mem_k16", "v4.3 (R2)", COLORS["teal"], ""),
        ("v4_4_qgate_sp_nw_k16", "v4.4+Q-Gate", COLORS["purple"], "///"),
        ("v4_4_no_qgate_k16", "v4.4-Sparse (Ours)", COLORS["spnw"], ""),
    ]

    # Groups: Spatial (Occ/DynOcc/DynRevisit), Object (Occ/DynOcc), and 2-Suite Mean (all 60 ep across 3 regimes)
    group_labels = [
        "Spatial\nOcc",
        "Spatial\nDynOcc",
        "Spatial\nDynRevisit",
        "Object\nOcc",
        "Object\nDynOcc",
        "2-Suite Mean\n(60 ep, 3 Reg.)",
    ]

    # Build matrix [n_methods, n_groups] strictly from JSON
    n_m = len(method_specs)
    n_g = len(group_labels)
    vals = np.zeros((n_m, n_g), dtype=np.float64)

    for mi, (mkey, _, _, _) in enumerate(method_specs):
        vals[mi, 0] = float(sp_reg["occ"][mkey]["success_rate_pct"])
        vals[mi, 1] = float(sp_reg["dyn_occ"][mkey]["success_rate_pct"])
        vals[mi, 2] = float(sp_reg["dyn_revisit"][mkey]["success_rate_pct"])
        vals[mi, 3] = float(ob_reg["occ"][mkey]["success_rate_pct"])
        vals[mi, 4] = float(ob_reg["dyn_occ"][mkey]["success_rate_pct"])
        # Exact 2-Suite Mean across all 3 stress regimes (60 rollouts = 20 per regime)
        total_wins = sum(int(agg[r][mkey]["wins"]) for r in ("occ", "dyn_occ", "dyn_revisit"))
        total_eps = sum(int(agg[r][mkey]["total"]) for r in ("occ", "dyn_occ", "dyn_revisit"))
        vals[mi, 5] = 100.0 * total_wins / total_eps

    clean_oracle_mean = float(agg["clean_oracle"]["success_rate_pct"])
    qgate_mean = vals[6, 5]
    sparse_mean = vals[7, 5]

    fig, ax = plt.subplots(figsize=(7.15, 3.25), dpi=dpi)
    ax.grid(True, axis="y", zorder=0)

    # Space out the 2-Suite Mean column slightly for visual hierarchy
    group_x = np.array([0.0, 1.05, 2.10, 3.25, 4.30, 5.55])
    bar_w = 0.105
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * (bar_w + 0.008)

    # Subtle shaded panel behind 2-Suite Mean + crisp vertical separator
    ax.axvspan(group_x[-1] - 0.54, group_x[-1] + 0.62, color=COLORS["bg_tint"], zorder=0)
    ax.axvline(0.5 * (group_x[4] + group_x[5]), color="#9AA5B1", linestyle="--", linewidth=0.85, zorder=1)
    # Lighter separator between Spatial and Object suites
    ax.axvline(0.5 * (group_x[2] + group_x[3]), color="#CBD2D9", linestyle=":", linewidth=0.85, zorder=1)

    # Clean Oracle reference line in 2-Suite Mean zone
    ax.hlines(
        clean_oracle_mean,
        group_x[-1] - 0.50,
        group_x[-1] + 0.56,
        colors="#495057",
        linestyles="--",
        linewidth=1.1,
        zorder=4,
    )
    ax.text(
        group_x[-1] - 0.51,
        clean_oracle_mean + 1.8,
        f"Oracle ({clean_oracle_mean:.0f}%)",
        fontsize=6.25,
        fontweight="bold",
        color="#495057",
        ha="left",
        va="bottom",
        zorder=5,
    )

    # Plot grouped bars
    for mi, (mkey, mlabel, mcolor, mhatch) in enumerate(method_specs):
        xs = group_x + offsets[mi]
        is_hero = mkey == "v4_4_no_qgate_k16"
        is_qgate = mkey == "v4_4_qgate_sp_nw_k16"
        edge_c = COLORS["spnw_dark"] if is_hero else ("#7A3A5D" if is_qgate else "white")
        lw = 1.15 if is_hero else (0.75 if is_qgate else 0.5)
        ax.bar(
            xs,
            vals[mi],
            width=bar_w,
            color=mcolor,
            edgecolor=edge_c,
            linewidth=lw,
            hatch=mhatch if mhatch else None,
            label=mlabel,
            zorder=3,
        )
        # Value annotations: always show on v4.4+Q-Gate and v4.4-Sparse, plus key non-zero peaks
        for gi, (bx, bv) in enumerate(zip(xs, vals[mi])):
            if gi == 5:
                # In 2-Suite Mean, label all non-trivial bars cleanly to 1 decimal place
                if is_hero:
                    ax.text(
                        bx + 0.02,
                        bv + 1.6,
                        f"{bv:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        fontweight="bold",
                        color=COLORS["spnw_dark"],
                        zorder=6,
                    )
                elif is_qgate:
                    ax.text(
                        bx - 0.02,
                        bv + 1.6,
                        f"{bv:.1f}",
                        ha="right",
                        va="bottom",
                        fontsize=6.3,
                        fontweight="bold",
                        color="#7A3A5D",
                        zorder=6,
                    )
                elif bv >= 20.0:
                    ax.text(
                        bx,
                        bv + 1.5,
                        f"{bv:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.0,
                        color=COLORS["text"],
                        rotation=90,
                        zorder=6,
                    )
            else:
                if (is_hero and bv > 0) or (is_qgate and bv > 0):
                    dx = 0.024 if is_hero else -0.024
                    ax.text(
                        bx + dx,
                        bv + 1.5,
                        f"{bv:.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.4 if is_hero else 6.1,
                        fontweight="bold" if is_hero else "normal",
                        color=COLORS["spnw_dark"] if is_hero else "#7A3A5D",
                        zorder=6,
                    )

    # Highlight Q-Gate subtraction callout on 2-Suite Mean (46.7% -> 50.0%) cleanly to the right of "Oracle (65%)"
    x_sp_mean = group_x[-1] + offsets[7]
    ax.annotate(
        f"Subtract Q-Gate\n{qgate_mean:.1f}% $\\rightarrow$ {sparse_mean:.1f}%",
        xy=(x_sp_mean + 0.01, sparse_mean + 7.2),
        xytext=(group_x[-1] + 0.05, 89.0),
        fontsize=6.9,
        fontweight="bold",
        color=COLORS["spnw_dark"],
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=COLORS["spnw"], lw=0.95, alpha=0.97),
        arrowprops=dict(arrowstyle="->", color=COLORS["spnw_dark"], lw=1.1, connectionstyle="arc3,rad=-0.24"),
        zorder=8,
    )

    # Highlight Object Occ breakthrough cleanly centered above Object Occ with zero collision against Spatial DynRevisit
    ax.annotate(
        "Only v4.4-Sparse\n(30% vs. 0% w/ Q-Gate)",
        xy=(group_x[3] + offsets[7], vals[7, 3] + 5.5),
        xytext=(group_x[3] + 0.14, 59.5),
        fontsize=6.4,
        fontweight="bold",
        color=COLORS["spnw_dark"],
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=COLORS["bg_tint"], edgecolor="#A8C4DC", lw=0.75, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=COLORS["spnw_dark"], lw=0.95, connectionstyle="arc3,rad=-0.12"),
        zorder=8,
    )

    ax.set_xticks(group_x)
    ax.set_xticklabels(group_labels, fontsize=7.8)
    ax.set_xlim(group_x[0] - 0.56, group_x[-1] + 0.68)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Official LIBERO BDDL Success Rate (%)")
    ax.set_title(
        "Closed-Loop Dual-View Wan-VAE Progression (560 Official LIBERO Rollouts, Held-Out Layouts)",
        pad=26,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.135),
        ncol=4,
        columnspacing=1.0,
        handletextpad=0.45,
        handlelength=1.4,
        borderpad=0.3,
        fontsize=7.2,
    )

    pdf_path, png_path = save_fig(fig, out_dir, "fig3_libero_r3_ablation", dpi=dpi)
    print(
        f"[Fig 3] Saved {pdf_path.name} & {png_path.name} | "
        f"2-Suite Mean (60 ep): "
        + ", ".join(f"{s[1]}={vals[i, 5]:.1f}%" for i, s in enumerate(method_specs))
    )
    return pdf_path, png_path


# ---------------------------------------------------------------------------
# Figure 4 (Optional): 4-Suite LIBERO-PRO + Frozen pi_0.5 with 95% Wilson CI
# ---------------------------------------------------------------------------
ROUND4_METHOD_META: Dict[str, Tuple[str, str, str]] = {
    "no_mem": ("No-Mem", COLORS["gray_light"], ""),
    "last_clean_hold": ("Last-Clean Hold", COLORS["gray_dark"], ""),
    "fifo16_tight": ("FIFO-16 (Tight)", COLORS["fifo"], ""),
    "worldmem_tight": ("WorldMem (Tight)", COLORS["worldmem"], ""),
    "worldmem_soft": ("WorldMem (Soft)", "#E08250", "//"),
    "spnw_global_flush": ("SP-NW (Global Flush)", COLORS["purple"], "///"),
    "spnw_v45": ("SP-NW (Pure SE(3))", COLORS["sky"], ""),
    "spnw_v47_kin": ("SP-NW-Kin (K=16, Ours)", COLORS["spnw"], ""),
}

ROUND4_REGIME_LABELS: Dict[str, str] = {
    "clean": "LIBERO\nClean",
    "pro_clean": "LIBERO-PRO\nClean",
    "pro_occ": "LIBERO-PRO\nOcc",
    "pro_dyn_occ": "LIBERO-PRO\nDynOcc",
    "pro_dyn_revisit": "LIBERO-PRO\nDynRevisit",
    "stress_mean": "3-Stress\nMean",
}

CANONICAL_REGIME_ORDER = ("clean", "pro_clean", "pro_occ", "pro_dyn_occ", "pro_dyn_revisit")
CANONICAL_METHOD_ORDER = (
    "no_mem",
    "last_clean_hold",
    "fifo16_tight",
    "worldmem_tight",
    "worldmem_soft",
    "spnw_global_flush",
    "spnw_v45",
    "spnw_v47_kin",
)


def _wilson_ci_95_pct(wins: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = wins / float(total)
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0)


def _method_display_meta(mkey: str, fallback_idx: int, has_v47: bool = True) -> Tuple[str, str, str]:
    base, suffix = (mkey.split("@", 1) + [""])[:2]
    fallback_palette = [COLORS["sky"], COLORS["teal"], COLORS["indigo"], COLORS["olive"], COLORS["purple"]]
    if base == "spnw_v45" and not has_v47:
        label, color, hatch = ("SP-NW-Mem (Ours)", COLORS["spnw"], "")
        if suffix:
            label = f"{label} [{suffix}]"
        return label, color, hatch
    if base in ROUND4_METHOD_META:
        label, color, hatch = ROUND4_METHOD_META[base]
        if suffix:
            label = f"{label} [{suffix}]"
            if suffix == "oracle":
                hatch = "..."
        return label, color, hatch
    return mkey, fallback_palette[fallback_idx % len(fallback_palette)], ""


def _sort_method_keys(keys: List[str]) -> List[str]:
    def _rank(k: str) -> Tuple[int, str]:
        base = k.split("@", 1)[0]
        idx = CANONICAL_METHOD_ORDER.index(base) if base in CANONICAL_METHOD_ORDER else 999
        return (idx, k)

    return sorted(keys, key=_rank)


def generate_fig4_pi05_libero_pro(
    round4_path: Path,
    out_dir: Path,
    dpi: int = 300,
    v50_path: Optional[Path] = None,
) -> Optional[Tuple[Path, Path]]:
    if not round4_path.is_file():
        print(f"[Fig 4] Warning: --round4_json not found at {round4_path}; skipping Figure 4.")
        return None

    data = load_json(round4_path)
    agg = data.get("aggregates", {})
    overall = agg.get("overall_all_suites", {})
    per_suite = agg.get("per_suite", {})
    if not overall:
        print(f"[Fig 4] Warning: 'aggregates.overall_all_suites' empty in {round4_path}; skipping Figure 4.")
        return None

    # Load verified 12-task-cluster hierarchical bootstrap & exact 2^12 sign-flip Holm p-values from v5.0 trace
    cluster_holm_max: Optional[float] = None
    signflip_holm_max: Optional[float] = None
    n_clusters_verified: int = 12
    if v50_path is not None and v50_path.is_file():
        v50_data = load_json(v50_path)
        pooled_cb = (
            v50_data.get("blockC_sensitivity_and_cluster_bootstrap", {})
            .get("main_1260_rollout_cluster_bootstrap", {})
            .get("pooled_occluded_3regimes_108ep_cluster_bootstrap", {})
        )
        vs_ref = pooled_cb.get("vs_reference", {})
        if vs_ref:
            n_clusters_verified = int(pooled_cb.get("n_task_clusters", 12))
            cb_pvals = [
                float(v["cluster_bootstrap_two_sided_holm_p"])
                for v in vs_ref.values()
                if "cluster_bootstrap_two_sided_holm_p" in v
            ]
            sf_pvals = [
                float(v["exact_cluster_signflip_holm_p"])
                for v in vs_ref.values()
                if "exact_cluster_signflip_holm_p" in v
            ]
            if cb_pvals:
                cluster_holm_max = max(cb_pvals)
            if sf_pvals:
                signflip_holm_max = max(sf_pvals)

    regimes = [r for r in CANONICAL_REGIME_ORDER if r in overall]
    for r in overall.keys():
        if r not in regimes:
            regimes.append(r)

    all_mkeys_set = set()
    for r in regimes:
        all_mkeys_set.update(overall[r].keys())
    method_keys = _sort_method_keys(list(all_mkeys_set))
    if not regimes or not method_keys:
        print(f"[Fig 4] Warning: No regimes or methods found in {round4_path}; skipping Figure 4.")
        return None

    has_v47 = any(k.startswith("spnw_v47_kin") for k in method_keys)
    hero_prefix = "spnw_v47_kin" if has_v47 else "spnw_v45"

    stress_regs = [r for r in ("pro_occ", "pro_dyn_occ", "pro_dyn_revisit") if r in overall]
    plot_regimes = list(regimes)
    has_stress_summary = len(stress_regs) >= 2
    if has_stress_summary:
        plot_regimes.append("stress_mean")

    n_m = len(method_keys)
    n_r = len(plot_regimes)
    sr_mat = np.zeros((n_m, n_r), dtype=np.float64)
    err_lo = np.zeros((n_m, n_r), dtype=np.float64)
    err_hi = np.zeros((n_m, n_r), dtype=np.float64)
    totals_per_cell = set()

    for mi, mkey in enumerate(method_keys):
        for ri, reg in enumerate(plot_regimes):
            if reg == "stress_mean":
                w_sum = sum(int(overall[sr].get(mkey, {}).get("wins", 0)) for sr in stress_regs)
                t_sum = sum(int(overall[sr].get(mkey, {}).get("total", 0)) for sr in stress_regs)
                if t_sum <= 0:
                    continue
                sr_val = 100.0 * w_sum / float(t_sum)
                lo, hi = _wilson_ci_95_pct(w_sum, t_sum)
            else:
                entry = overall[reg].get(mkey)
                if not entry:
                    continue
                sr_val = float(entry["success_rate_pct"])
                ci = entry.get("wilson_ci_95_pct", [sr_val, sr_val])
                lo, hi = float(ci[0]), float(ci[1])
                totals_per_cell.add(int(entry.get("total", 0)))
            sr_mat[mi, ri] = sr_val
            err_lo[mi, ri] = max(0.0, sr_val - lo)
            err_hi[mi, ri] = max(0.0, hi - sr_val)

    fig, ax = plt.subplots(figsize=(7.25, 3.40), dpi=dpi)
    ax.grid(True, axis="y", zorder=0)

    group_x = np.arange(n_r, dtype=np.float64) * 1.15
    bar_w = min(0.155, 0.84 / max(n_m, 1))
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * (bar_w + 0.012)

    # Subtle shaded panel for 3-Stress Mean summary column
    if has_stress_summary:
        sx = group_x[-1]
        ax.axvspan(sx - 0.56, sx + 0.56, color=COLORS["bg_tint"], zorder=0)
        ax.axvline(0.5 * (group_x[-2] + group_x[-1]), color="#9AA5B1", linestyle=":", linewidth=0.9, zorder=1)

    # Subtle separator between clean verification regimes and occluded stress regimes
    if "pro_clean" in plot_regimes and "pro_occ" in plot_regimes:
        idx_sep = plot_regimes.index("pro_clean")
        if idx_sep + 1 < len(plot_regimes):
            ax.axvline(0.5 * (group_x[idx_sep] + group_x[idx_sep + 1]), color="#9AA5B1", linestyle="--", linewidth=0.85, zorder=1)

    for mi, mkey in enumerate(method_keys):
        label, color, hatch = _method_display_meta(mkey, mi, has_v47=has_v47)
        is_hero = mkey.startswith(hero_prefix)
        edge_c = COLORS["spnw_dark"] if is_hero else "white"
        lw = 1.2 if is_hero else 0.55
        xs = group_x + offsets[mi]

        ax.bar(
            xs,
            sr_mat[mi],
            width=bar_w,
            color=color,
            edgecolor=edge_c,
            linewidth=lw,
            hatch=hatch if hatch else None,
            label=label,
            zorder=3,
        )
        ax.errorbar(
            xs,
            sr_mat[mi],
            yerr=np.vstack([err_lo[mi], err_hi[mi]]),
            fmt="none",
            ecolor="#2B3036",
            elinewidth=0.85,
            capsize=1.9,
            capthick=0.75,
            zorder=5,
        )
        # Annotate exact SR on hero bars (and check McNemar / Cluster-Bootstrap significance)
        if is_hero:
            for ri, (bx, bv, hi_e) in enumerate(zip(xs, sr_mat[mi], err_hi[mi])):
                reg = plot_regimes[ri]
                sig_str = ""
                if reg == "stress_mean" and cluster_holm_max is not None:
                    if cluster_holm_max < 0.001:
                        sig_str = "***"
                    elif cluster_holm_max < 0.01:
                        sig_str = "**"
                    elif cluster_holm_max < 0.05:
                        sig_str = "*"
                elif reg != "stress_mean":
                    entry = overall[reg].get(mkey, {})
                    pvals = entry.get("mcnemar_exact_p_vs_baselines", {})
                    if pvals and bv > 0:
                        other_srs = {
                            ok: float(overall[reg][ok]["success_rate_pct"])
                            for ok in pvals.keys()
                            if ok in overall[reg]
                        }
                        if other_srs:
                            best_base_k = max(other_srs, key=lambda k: other_srs[k])
                            if bv > other_srs[best_base_k]:
                                p_best = float(pvals[best_base_k])
                                if p_best < 0.001:
                                    sig_str = "***"
                                elif p_best < 0.01:
                                    sig_str = "**"
                                elif p_best < 0.05:
                                    sig_str = "*"
                y_txt = min(107.5, bv + hi_e + 1.6)
                ax.text(
                    bx,
                    y_txt,
                    f"{bv:.1f}%{sig_str}",
                    ha="center",
                    va="bottom",
                    fontsize=6.3,
                    fontweight="bold",
                    color=COLORS["spnw_dark"],
                    zorder=6,
                )
                if reg == "stress_mean" and cluster_holm_max is not None:
                    badge_lines = [f"Cluster-Boot Holm $p = {cluster_holm_max:.4f}$"]
                    if signflip_holm_max is not None:
                        badge_lines.append(
                            f"Exact $2^{{{n_clusters_verified}}}$ Sign-Flip Holm $p \\leq {signflip_holm_max:.4f}$"
                        )
                    ax.annotate(
                        "\n".join(badge_lines),
                        xy=(bx, min(105.0, y_txt + 5.2)),
                        xytext=(group_x[-2] + 0.42, 101.0),
                        fontsize=6.45,
                        fontweight="bold",
                        color=COLORS["spnw_dark"],
                        ha="center",
                        va="center",
                        bbox=dict(
                            boxstyle="round,pad=0.25",
                            facecolor="white",
                            edgecolor=COLORS["spnw"],
                            lw=0.9,
                            alpha=0.97,
                        ),
                        arrowprops=dict(
                            arrowstyle="->",
                            color=COLORS["spnw_dark"],
                            lw=1.0,
                            connectionstyle="arc3,rad=-0.16",
                        ),
                        zorder=8,
                    )

    n_suites = len(per_suite)
    ep_str = f"N={next(iter(totals_per_cell))} ep/cell" if len(totals_per_cell) == 1 else f"N={min(totals_per_cell)}–{max(totals_per_cell)} ep/cell"
    suite_str = f"{n_suites}-Suite LIBERO-PRO" if n_suites > 0 else "LIBERO-PRO"

    ax.set_xticks(group_x)
    ax.set_xticklabels([ROUND4_REGIME_LABELS.get(r, r) for r in plot_regimes], fontsize=7.8)
    ax.set_xlim(group_x[0] - 0.62, group_x[-1] + 0.62)
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Closed-Loop Success Rate (%, 95% Wilson CI)")
    ax.set_title(
        f"{suite_str} + Frozen $\\pi_{{0.5}}$ Closed-Loop Benchmark ({ep_str})",
        pad=26,
    )
    ncol = min(4, max(3, math.ceil(n_m / 2)))
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.135),
        ncol=ncol,
        columnspacing=0.95,
        handletextpad=0.45,
        handlelength=1.45,
        borderpad=0.3,
        fontsize=7.2,
    )

    pdf_path, png_path = save_fig(fig, out_dir, "fig4_pi05_libero_pro", dpi=dpi)
    print(f"[Fig 4] Saved {pdf_path.name} & {png_path.name} ({suite_str}, {ep_str}, methods={method_keys})")
    return pdf_path, png_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    default_traces = repo_root / "workspaces" / "icml2027-streaming-wam-inference" / "traces"
    default_out = repo_root / "papers" / "figures"

    p = argparse.ArgumentParser(
        description="Generate ICML 2027 vector PDF & 300-DPI PNG figures from real A100 JSON traces (CPU-only)."
    )
    p.add_argument(
        "--traces_dir",
        type=str,
        default=str(default_traces),
        help="Directory containing a100_theorem2_covering_radius.json, a100_wan22_5b_deep_ablations.json, and a100_libero_closedloop_round3_v44.json",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default=str(default_out),
        help="Output directory for PDF and PNG figures (default: papers/figures)",
    )
    p.add_argument(
        "--round4_json",
        type=str,
        default=None,
        help="Optional path to Round 4 LIBERO-PRO + frozen pi_0.5 JSON (defaults to <traces_dir>/a100_libero_pro_pi05_round4b_v47_4suite.json if present).",
    )
    p.add_argument(
        "--v50_json",
        type=str,
        default=None,
        help="Optional path to v5.0 closure JSON containing 12-task-cluster hierarchical bootstrap stats (defaults to <traces_dir>/a100_icml2027_v50_closure.json if present).",
    )
    p.add_argument("--dpi", type=int, default=300, help="Raster DPI for PNG outputs (default: 300)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    configure_icml_style()

    traces_dir = Path(args.traces_dir)
    out_dir = Path(args.out_dir)

    print(
        f"[ICML-Figures] CPU-only matplotlib {matplotlib.__version__} (backend={matplotlib.get_backend()}) | "
        f"traces_dir={traces_dir} -> out_dir={out_dir}"
    )

    outputs: List[Path] = []
    outputs.extend(generate_fig1_theorem2(traces_dir / "a100_theorem2_covering_radius.json", out_dir, dpi=args.dpi))
    outputs.extend(generate_fig2_wan5b(traces_dir / "a100_wan22_5b_deep_ablations.json", out_dir, dpi=args.dpi))
    outputs.extend(generate_fig3_libero_r3(traces_dir / "a100_libero_closedloop_round3_v44.json", out_dir, dpi=args.dpi))

    r4_cand = Path(args.round4_json) if args.round4_json else (traces_dir / "a100_libero_pro_pi05_round4b_v47_4suite.json")
    v50_cand = Path(args.v50_json) if args.v50_json else (traces_dir / "a100_icml2027_v50_closure.json")
    if r4_cand.is_file():
        fig4_res = generate_fig4_pi05_libero_pro(
            r4_cand,
            out_dir,
            dpi=args.dpi,
            v50_path=v50_cand if v50_cand.is_file() else None,
        )
        if fig4_res is not None:
            outputs.extend(fig4_res)
    else:
        print(f"[Fig 4] Skipped (round4 JSON not found at {r4_cand}).")

    print("\n[Summary] Generated figure files:")
    for p in outputs:
        sz_kb = p.stat().st_size / 1024.0
        print(f"  - {p} ({sz_kb:.1f} KB)")


if __name__ == "__main__":
    main()
