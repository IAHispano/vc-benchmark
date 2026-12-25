#!/usr/bin/env python3
"""Generate publication-grade vector figures for the vc-benchmark conference paper
using the exact HSVC plot_style.py design system (Inter typography, Okabe-Ito-aligned
Navy/Teal/Coral/Slate palette, rounded vector panel cards with semantic accent bars,
despined hairline grids, and callout pills)."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vc_benchmark.stats import bootstrap_ci, pairwise_matrix
from plot_style import (
    BG_BLUE,
    BG_CORAL,
    BG_SLATE,
    BG_TEAL,
    C_CARD_BG,
    C_CARD_EDGE,
    C_CORAL,
    C_GOLD,
    C_GRID,
    C_INK,
    C_NAVY,
    C_PURPLE,
    C_SKY,
    C_SLATE,
    C_SLATE_LT,
    C_SPINE,
    C_TEAL,
    C_TEAL_DK,
    C_ZEBRA,
    add_panel_cards,
    apply_paper_style,
    panel_header,
    pill,
    style_axes_clean,
)

PAPER = Path(__file__).resolve().parent
DATA = PAPER / "data"
FIGS = PAPER / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
S1_DIR = REPO / "results_rigorous/suite1_matrix"
S2_DIR = REPO / "results_rigorous/suite2_pitch_shift"

SHORT = {
    "HSVC V5 (48k, Multi-Spk)": "HSVC V5 (48k)",
    "HSVC V5 One-Shot (48k)": "HSVC V5 One-Shot",
    "YingMusic-SVC (44.1k, 25 ODE)": "YingMusic-SVC",
    "Seed-VC Singing (44.1k, 25 ODE)": "Seed-VC Sing",
    "HierSpeech++ (48k)": "HierSpeech++ 48k",
    "FACodec v2 (16k)": "FACodec v2",
    "FreeSVC (24k)": "FreeSVC",
    "Seed-VC Speech (22k, 25 ODE)": "Seed-VC Speech",
    "Seed-VC Speech (22k, Non-F0 Control)": "Seed-VC Speech (ctrl)",
    "Chatterbox S3Gen (24k)": "Chatterbox S3Gen",
    "FreeVC-24 (24k)": "FreeVC-24",
    "OpenVoice v2 (22k)": "OpenVoice v2",
    "vec2wav 2.0 (24k)": "vec2wav 2.0",
    "MeanVC 2 (1-NFE, 16k)": "MeanVC 2 (1-NFE)",
    "MeanVC 2 (3-NFE, 16k)": "MeanVC 2 (3-NFE)",
    "kNN-VC (16k)": "kNN-VC",
    "LinearVC (16k)": "LinearVC",
}

# Coherent HSVC sequential colormap: warm off-white -> soft sky -> teal -> deep navy
HSVC_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "hsvc_seq",
    ["#F8FAFC", "#D6EAF8", "#6EC6BE", C_TEAL, C_NAVY],
    N=256,
)


def load_jsonl(p: Path):
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    return [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]


def save_fig(fig, stem: str):
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIGS / f"{stem}.png", dpi=240, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,png}}")


def fig1_robustness_and_domains(s1):
    apply_paper_style()
    models = sorted(
        {r["model"] for r in s1},
        key=lambda m: -np.nanmean([r["vc_score"] for r in s1 if r["model"] == m]),
    )
    conds = ["clean", "quiet_m12db", "mic_bandlimit", "noisy_snr15", "reverb_room"]
    cond_lbls = ["Clean", "Quiet\n(-12 dB)", "Mic\nBand", "Noisy\n(+15 dB)", "Room\nReverb"]
    corpora = [
        "unseen_ears_speech", "unseen_uk", "unseen_ears_shout", "unseen_vctk",
        "unseen_spanish", "unseen_gtsinger", "unseen_m4singer", "unseen_vocalset", "unseen_ears_whisper",
    ]
    corp_lbls = ["EARS\nSpch", "UK/IE", "EARS\nShout", "VCTK", "Spanish", "GTSing", "M4Sing", "VocalSet", "EARS\nWhisp"]

    mat_c = np.zeros((len(models), len(conds)))
    mat_d = np.zeros((len(models), len(corpora)))
    for i, m in enumerate(models):
        for j, c in enumerate(conds):
            mat_c[i, j] = np.nanmean([r["vc_score"] for r in s1 if r["model"] == m and r["condition"] == c])
        for j, cp in enumerate(corpora):
            mat_d[i, j] = np.nanmean([r["vc_score"] for r in s1 if r["model"] == m and r["corpus"] == cp and r["condition"] == "clean"])

    fig = plt.figure(figsize=(11.6, 4.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.72], wspace=0.14)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    im1 = ax1.imshow(mat_c, cmap=HSVC_CMAP, vmin=22, vmax=84, aspect="auto")
    ax1.set_xticks(range(len(conds)))
    ax1.set_xticklabels(cond_lbls, fontsize=7.4)
    ax1.set_yticks(range(len(models)))
    ax1.set_yticklabels([SHORT.get(m, m) for m in models], fontsize=7.3)
    ax1.grid(False)
    for sp in ("top", "right", "bottom", "left"):
        ax1.spines[sp].set_color(C_CARD_EDGE)
        ax1.spines[sp].set_visible(True)
    panel_header(ax1, "A", "5-Condition Robustness (VC Score)", accent=C_NAVY, y=1.03, fontsize=9.0)
    for i in range(len(models)):
        for j in range(len(conds)):
            v = mat_c[i, j]
            ax1.text(
                j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                color="white" if v > 56 else C_INK,
                fontweight="bold" if i < 2 else "normal",
            )

    im2 = ax2.imshow(mat_d, cmap=HSVC_CMAP, vmin=22, vmax=84, aspect="auto")
    ax2.set_xticks(range(len(corpora)))
    ax2.set_xticklabels(corp_lbls, fontsize=7.3)
    ax2.set_yticks(range(len(models)))
    ax2.set_yticklabels([])
    ax2.tick_params(axis="y", length=0)
    ax2.grid(False)
    for sp in ("top", "right", "bottom", "left"):
        ax2.spines[sp].set_color(C_CARD_EDGE)
        ax2.spines[sp].set_visible(True)
    panel_header(ax2, "B", "9-Corpus Unseen Domain Breakdown (Clean)", accent=C_TEAL, y=1.03, fontsize=9.0)
    for i in range(len(models)):
        for j in range(len(corpora)):
            v = mat_d[i, j]
            ax2.text(
                j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                color="white" if v > 56 else C_INK,
                fontweight="bold" if i < 2 else "normal",
            )

    cbar = fig.colorbar(im2, ax=ax2, fraction=0.026, pad=0.018)
    cbar.set_label("VC Score (0-100)", fontsize=7.6, color=C_INK)
    cbar.ax.tick_params(labelsize=7.0, colors=C_INK)
    cbar.outline.set_edgecolor(C_CARD_EDGE)

    add_panel_cards(fig, [[ax1], [ax2, cbar.ax]], accents=[C_NAVY, C_TEAL], pad_top=0.026, pad_bottom=0.024)
    save_fig(fig, "fig_robustness_domains")


def fig2_pitch_transposition(s2):
    apply_paper_style()
    order = [
        ("HSVC V5 (48k, Multi-Spk)", C_TEAL, "*", "-", 2.1, 7.5),
        ("HSVC V5 One-Shot (48k)", C_NAVY, "D", "-", 1.8, 5.2),
        ("Seed-VC Singing (44.1k, 25 ODE)", C_CORAL, "^", "--", 1.7, 5.5),
        ("YingMusic-SVC (44.1k, 25 ODE)", C_PURPLE, "s", "--", 1.6, 5.0),
        ("FreeSVC (24k)", C_GOLD, "v", "-.", 1.5, 5.2),
        ("HierSpeech++ (48k)", C_SKY, "o", "-.", 1.5, 5.0),
        ("Seed-VC Speech (22k, Non-F0 Control)", C_SLATE_LT, "X", ":", 1.4, 5.2),
    ]
    shifts = [-6.0, 0.0, 6.0, 12.0]
    x_pos = np.arange(len(shifts))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.45))
    plt.subplots_adjust(wspace=0.22, bottom=0.22)

    for m, col, mk, ls, lw, ms in order:
        f1_m, f1_lo, f1_hi, oct_m = [], [], [], []
        for ps in shifts:
            rs = [r for r in s2 if r["model"] == m and abs(r.get("pitch_shift", 0) - ps) < 0.01]
            mu, lo, hi = bootstrap_ci([r["pitch_f1_50c"] for r in rs], n_resamples=1000, seed=42)
            f1_m.append(mu)
            f1_lo.append(lo)
            f1_hi.append(hi)
            oct_m.append(float(np.nanmean([r["octave_err_pct"] for r in rs])))
        ax1.plot(x_pos, f1_m, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=ms, label=SHORT.get(m, m))
        ax1.fill_between(x_pos, f1_lo, f1_hi, color=col, alpha=0.10)
        ax2.plot(x_pos, oct_m, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=ms, label=SHORT.get(m, m))

    for ax in (ax1, ax2):
        style_axes_clean(ax, grid_axis="y")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["-6 st", "0 st", "+6 st", "+12 st (Oct Up)"], fontsize=7.8)
        ax.set_xlabel("Pitch Transposition (Semitones)", fontsize=8.0)

    ax1.set_ylabel("Pitch Continuity F1@50c", fontsize=8.0)
    ax1.set_ylim(-0.04, 1.05)
    panel_header(ax1, "A", "Transposition Fidelity (95% Bootstrap CI)", accent=C_TEAL, y=1.04, fontsize=9.0)
    pill(ax1, 1.48, 0.24, "External SVC drops to\n0.12-0.66 at +12 st", color=C_CORAL, bg=BG_CORAL, fontsize=6.7)

    ax2.set_ylabel("Octave Error Rate (%)", fontsize=8.0)
    ax2.set_ylim(-2.5, 57)
    panel_header(ax2, "B", "Octave-Folding Failure Under Transposition", accent=C_CORAL, y=1.04, fontsize=9.0)
    pill(ax2, 1.82, 43.0, "17.0-50.5% oct err\nin external F0 models", color=C_CORAL, bg=BG_CORAL, fontsize=6.7)

    handles, labels = ax1.get_legend_handles_labels()
    add_panel_cards(fig, [[ax1], [ax2]], accents=[C_TEAL, C_CORAL], pad_top=0.026, pad_bottom=0.024)
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=7.3, bbox_to_anchor=(0.5, 0.02))
    save_fig(fig, "fig_pitch_transposition")


def fig3_forensics_battery(s1, stress):
    apply_paper_style()
    sel = sorted(
        {r["model"] for r in s1},
        key=lambda m: -np.nanmean([r["vc_score"] for r in s1 if r["model"] == m]),
    )
    y = np.arange(len(sel))
    lbls = [SHORT.get(m, m) for m in sel]

    sil = [stress[m]["silence_floor_dbfs"] for m in sel]
    pau = [stress[m]["pauses_leak_dbfs"] for m in sel]
    pnk = [stress[m]["pink_noise_voicing_pct"] for m in sel]
    lufs_sd = [
        float(np.std([r["lufs_db"] for r in s1 if r["model"] == m and np.isfinite(r.get("lufs_db", np.nan)) and r["lufs_db"] > -70]))
        for m in sel
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 4.15), sharey=True)
    plt.subplots_adjust(wspace=0.14)

    h = 0.36
    # Subtle zebra bands matching HSVC plot_style
    for ax in (ax1, ax2, ax3):
        style_axes_clean(ax, grid_axis="x")
        for i in range(0, len(sel), 2):
            ax.axhspan(i - 0.5, i + 0.5, color=C_ZEBRA, zorder=0)

    ax1.barh(y - h / 2, [-v for v in sil], height=h, color=C_TEAL, alpha=0.92, label="Pure Silence", zorder=3)
    ax1.barh(y + h / 2, [-v for v in pau], height=h, color=C_NAVY, alpha=0.88, label="Inter-Phrase Pause", zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=7.4)
    ax1.invert_yaxis()
    ax1.set_xlabel("Suppression (-dBFS, higher=quieter)", fontsize=7.8)
    ax1.set_xlim(0, 278)
    panel_header(ax1, "A", "Silence & Pause Leakage", accent=C_TEAL, y=1.04, fontsize=8.9)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_CARD_EDGE, fontsize=6.6)

    cols_p = [C_TEAL if v < 15 else (C_GOLD if v < 50 else C_CORAL) for v in pnk]
    ax2.barh(y, pnk, height=0.62, color=cols_p, alpha=0.90, zorder=3)
    for i, v in enumerate(pnk):
        ax2.text(v + 2.0, i, f"{v:.1f}%", va="center", fontsize=6.8, color=C_INK, fontweight="bold" if v >= 50 else "normal")
    ax2.set_xlim(0, 122)
    ax2.set_xlabel("Spurious Voiced Frames (%)", fontsize=7.8)
    panel_header(ax2, "B", "Pink-Noise Voicing Hallucination", accent=C_CORAL, y=1.04, fontsize=8.9)

    cols_l = [C_TEAL if v < 2.0 else (C_NAVY if v < 5.0 else C_CORAL) for v in lufs_sd]
    ax3.barh(y, lufs_sd, height=0.62, color=cols_l, alpha=0.90, zorder=3)
    for i, v in enumerate(lufs_sd):
        ax3.text(v + 0.16, i, f"{v:.2f} dB", va="center", fontsize=6.8, color=C_INK, fontweight="bold" if v < 2.0 else "normal")
    ax3.set_xlim(0, 11.4)
    ax3.set_xlabel("Cross-Utterance Loudness SD (dB)", fontsize=7.8)
    panel_header(ax3, "C", "Broadcast Loudness Spread", accent=C_NAVY, y=1.04, fontsize=8.9)

    add_panel_cards(fig, [[ax1], [ax2], [ax3]], accents=[C_TEAL, C_CORAL, C_NAVY], pad_top=0.026, pad_bottom=0.024)
    save_fig(fig, "fig_forensics_battery")


def fig4_significance_and_pareto(s1, speed):
    apply_paper_style()
    models = sorted(
        {r["model"] for r in s1},
        key=lambda m: -np.nanmean([r["vc_score"] for r in s1 if r["model"] == m]),
    )
    paired = {m: {} for m in models}
    for r in s1:
        k = f"{r['clip_id']}|{r['condition']}|{r['target_speaker']}"
        paired[r["model"]][k] = float(r["vc_score"])
    pm = pairwise_matrix(paired, alpha=0.05, higher_is_better=True)

    n = len(models)
    idx_map = {m: i for i, m in enumerate(models)}
    grid = np.zeros((n, n), dtype=float)
    for p in pm["pairs"]:
        i, j = idx_map[p["model_a"]], idx_map[p["model_b"]]
        if p["significant"]:
            if p["winner"] == p["model_a"]:
                grid[i, j] = 1.0
                grid[j, i] = -1.0
            elif p["winner"] == p["model_b"]:
                grid[i, j] = -1.0
                grid[j, i] = 1.0

    fig = plt.figure(figsize=(11.6, 4.15))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.24], wspace=0.24)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Coherent HSVC palette for significance: Soft Coral (Loss) / Cool Slate (Tie) / Teal (Win)
    cmap = mcolors.ListedColormap(["#F5C2A3", "#E2E8F0", C_TEAL])
    ax1.imshow(grid, cmap=cmap, vmin=-1, vmax=1, aspect="equal")
    lbls = [SHORT.get(m, m) for m in models]
    ax1.set_xticks(range(n))
    ax1.set_xticklabels(lbls, rotation=50, ha="right", fontsize=6.4)
    ax1.set_yticks(range(n))
    ax1.set_yticklabels(lbls, fontsize=6.6)
    ax1.grid(False)
    for sp in ("top", "right", "bottom", "left"):
        ax1.spines[sp].set_color(C_CARD_EDGE)
        ax1.spines[sp].set_visible(True)
    panel_header(ax1, "A", r"Pairwise Holm-Bonferroni Significance ($\alpha$=0.05)", accent=C_NAVY, y=1.03, fontsize=8.8)
    for i in range(n):
        for j in range(n):
            if i == j:
                ax1.text(j, i, "-", ha="center", va="center", fontsize=6.0, color=C_SLATE_LT)
            elif grid[i, j] > 0:
                ax1.text(j, i, "W", ha="center", va="center", fontsize=5.8, color="white", fontweight="bold")
            elif grid[i, j] < 0:
                ax1.text(j, i, "L", ha="center", va="center", fontsize=5.8, color="#8A3B00")
            else:
                ax1.text(j, i, ".", ha="center", va="center", fontsize=7.8, color=C_SLATE)

    style_axes_clean(ax2, grid_axis="both")
    sp_models = speed["models"]
    offsets = {
        "HSVC V5 (48k, Multi-Spk)": (-8, 8, "right"),
        "HSVC V5 One-Shot (48k)": (-8, -12, "right"),
        "YingMusic-SVC (44.1k, 25 ODE)": (6, 5, "left"),
        "Seed-VC Singing (44.1k, 25 ODE)": (6, -10, "left"),
        "HierSpeech++ (48k)": (6, 3, "left"),
        "FACodec v2 (16k)": (6, 4, "left"),
        "FreeSVC (24k)": (-6, 6, "right"),
        "Seed-VC Speech (22k, 25 ODE)": (6, 8, "left"),
        "Chatterbox S3Gen (24k)": (6, -12, "left"),
        "FreeVC-24 (24k)": (-6, -11, "right"),
        "OpenVoice v2 (22k)": (-6, -10, "right"),
        "vec2wav 2.0 (24k)": (-6, -9, "right"),
        "MeanVC 2 (1-NFE, 16k)": (6, 4, "left"),
        "MeanVC 2 (3-NFE, 16k)": (0, -12, "left"),
        "kNN-VC (16k)": (-6, 5, "right"),
        "LinearVC (16k)": (-6, -11, "right"),
    }
    for m in models:
        vc = float(np.nanmean([r["vc_score"] for r in s1 if r["model"] == m]))
        xrt = float(sp_models[m]["offline_xrt_med"])
        sr = int(sp_models[m]["meta"].get("native_sr", 16000))
        if "HSVC" in m:
            col = C_TEAL if "One-Shot" not in m else C_NAVY
            mk = "*" if "One-Shot" not in m else "D"
            sz = 185 if "One-Shot" not in m else 80
        elif sr >= 44100:
            col, mk, sz = C_CORAL, "^", 68
        elif sr >= 22000:
            col, mk, sz = C_SKY, "o", 56
        else:
            col, mk, sz = C_SLATE, "s", 52
        ax2.scatter(xrt, vc, c=col, marker=mk, s=sz, edgecolors=C_INK, linewidths=0.65, zorder=5)
        dx, dy, ha = offsets.get(m, (5, 3, "left"))
        ax2.annotate(
            SHORT.get(m, m),
            (xrt, vc),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.8,
            ha=ha,
            fontweight="bold" if "HSVC" in m else "normal",
            color=col if "HSVC" in m else C_INK,
        )

    ax2.set_xscale("log")
    ax2.set_xlim(1.6, 225)
    ax2.set_ylim(21, 74.5)
    ax2.set_xlabel("Offline Throughput on RTX 3060 Ti (xRT, log scale)", fontsize=8.0)
    ax2.set_ylabel("Overall VC Score (4,320 Paired Evals)", fontsize=8.0)
    panel_header(ax2, "B", "Quality vs. Speed Frontier (16 Systems)", accent=C_TEAL, y=1.03, fontsize=8.8)

    leg = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor=C_TEAL, markeredgecolor=C_INK, markersize=9.5, label="Affiliated ref. (48k, 80ms)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=C_CORAL, markeredgecolor=C_INK, markersize=6.4, label="External 44.1-48 kHz"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_SKY, markeredgecolor=C_INK, markersize=6.0, label="External 22-24 kHz"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_SLATE, markeredgecolor=C_INK, markersize=5.8, label="External 16 kHz"),
    ]
    ax2.legend(handles=leg, loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor=C_CARD_EDGE, fontsize=6.1, columnspacing=0.8, handletextpad=0.3)

    add_panel_cards(fig, [[ax1], [ax2]], accents=[C_NAVY, C_TEAL], pad_top=0.026, pad_bottom=0.024)
    save_fig(fig, "fig_significance_and_pareto")


def main():
    s1_path = S1_DIR / "accuracy_results.jsonl"
    if not s1_path.exists():
        s1_path = DATA / "suite1_accuracy_results.jsonl.gz"
    s2_path = S2_DIR / "accuracy_results.jsonl"
    if not s2_path.exists():
        s2_path = DATA / "suite2_pitch_shift_results.jsonl.gz"
    stress_path = S1_DIR / "stress_results.json"
    if not stress_path.exists():
        stress_path = DATA / "suite1_stress_results.json"
    speed_path = S1_DIR / "speed_results.json"
    if not speed_path.exists():
        speed_path = DATA / "suite1_speed_results.json"

    s1 = load_jsonl(s1_path)
    s2 = load_jsonl(s2_path)
    stress = json.load(open(stress_path, encoding="utf-8"))
    speed = json.load(open(speed_path, encoding="utf-8"))

    fig1_robustness_and_domains(s1)
    fig2_pitch_transposition(s2)
    fig3_forensics_battery(s1, stress)
    fig4_significance_and_pareto(s1, speed)


if __name__ == "__main__":
    main()
