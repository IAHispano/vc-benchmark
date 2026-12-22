#!/usr/bin/env python3
"""Generate publication-grade vector figures for the rigorous vc-benchmark report
directly from Suite 1 (4,320 paired evals), Suite 2 (448 pitch-shift evals),
5-probe acoustic forensics, isolated speed profiling, and the 18-system p225 ASR showdown."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from vc_benchmark.stats import bootstrap_ci, pairwise_matrix

PAPER = Path(__file__).resolve().parent
DATA = PAPER / "data"
FIGS = PAPER / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
S1_DIR = REPO / "results_rigorous/suite1_matrix"
S2_DIR = REPO / "results_rigorous/suite2_pitch_shift"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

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
    "MeanVC 2 (1-NFE, 16k)": "MeanVC2 (1-NFE)",
    "MeanVC 2 (3-NFE, 16k)": "MeanVC2 (3-NFE)",
    "kNN-VC (16k)": "kNN-VC",
    "LinearVC (16k)": "LinearVC",
}


def load_jsonl(p: Path):
    return [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]


def save_fig(fig, stem: str):
    fig.savefig(FIGS / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,png}}")


def fig1_robustness_and_domains(s1):
    models = sorted({r["model"] for r in s1}, key=lambda m: -np.nanmean([r["vc_score"] for r in s1 if r["model"] == m]))
    conds = ["clean", "quiet_m12db", "mic_bandlimit", "noisy_snr15", "reverb_room"]
    cond_lbls = ["Clean", "Quiet\n(-12 dB)", "Mic\nBandlimit", "Noisy\n(+15 dB)", "Room\nReverb"]
    corpora = [
        "unseen_ears_speech", "unseen_uk", "unseen_ears_shout", "unseen_vctk",
        "unseen_spanish", "unseen_gtsinger", "unseen_m4singer", "unseen_vocalset", "unseen_ears_whisper",
    ]
    corp_lbls = ["EARS\nSpeech", "UK/IE", "EARS\nShout", "VCTK", "Spanish", "GTSinger", "M4Singer", "VocalSet", "EARS\nWhisper"]

    mat_c = np.zeros((len(models), len(conds)))
    mat_d = np.zeros((len(models), len(corpora)))
    for i, m in enumerate(models):
        for j, c in enumerate(conds):
            mat_c[i, j] = np.nanmean([r["vc_score"] for r in s1 if r["model"] == m and r["condition"] == c])
        for j, cp in enumerate(corpora):
            mat_d[i, j] = np.nanmean([r["vc_score"] for r in s1 if r["model"] == m and r["corpus"] == cp and r["condition"] == "clean"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15), gridspec_kw={"width_ratios": [1.0, 1.65], "wspace": 0.12})
    im1 = ax1.imshow(mat_c, cmap="YlGnBu", vmin=22, vmax=84, aspect="auto")
    ax1.set_xticks(range(len(conds)))
    ax1.set_xticklabels(cond_lbls, fontsize=7.6)
    ax1.set_yticks(range(len(models)))
    ax1.set_yticklabels([SHORT.get(m, m) for m in models], fontsize=7.5)
    ax1.set_title("(a) Clean vs. Degraded (VC Score)", fontsize=9.0)
    for i in range(len(models)):
        for j in range(len(conds)):
            v = mat_c[i, j]
            ax1.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.6, color="white" if v > 56 else "#1A2530")

    im2 = ax2.imshow(mat_d, cmap="YlGnBu", vmin=22, vmax=84, aspect="auto")
    ax2.set_xticks(range(len(corpora)))
    ax2.set_xticklabels(corp_lbls, fontsize=7.5)
    ax2.set_yticks(range(len(models)))
    ax2.set_yticklabels([])
    ax2.set_title("(b) 9 Unseen Domains (Clean VC Score)", fontsize=9.0)
    for i in range(len(models)):
        for j in range(len(corpora)):
            v = mat_d[i, j]
            ax2.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.6, color="white" if v > 56 else "#1A2530")

    cbar = fig.colorbar(im2, ax=[ax1, ax2], fraction=0.016, pad=0.018)
    cbar.set_label("Composite VC Score (0-100)", fontsize=8.0)
    save_fig(fig, "fig_robustness_domains")


def fig2_pitch_transposition(s2):
    order = [
        ("HSVC V5 One-Shot (48k)", "#0B4F6C", "D", "-"),
        ("HSVC V5 (48k, Multi-Spk)", "#0E8A7D", "*", "-"),
        ("Seed-VC Singing (44.1k, 25 ODE)", "#6C5CE7", "^", "--"),
        ("YingMusic-SVC (44.1k, 25 ODE)", "#A29BFE", "s", "--"),
        ("FreeSVC (24k)", "#D97706", "v", "-."),
        ("HierSpeech++ (48k)", "#E11D48", "o", "-."),
        ("Seed-VC Speech (22k, Non-F0 Control)", "#64748B", "X", ":"),
    ]
    shifts = [-6.0, 0.0, 6.0, 12.0]
    x_pos = np.arange(len(shifts))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.25))
    for m, col, mk, ls in order:
        f1_m, f1_lo, f1_hi = [], [], []
        oct_m = []
        for ps in shifts:
            rs = [r for r in s2 if r["model"] == m and abs(r.get("pitch_shift", 0) - ps) < 0.01]
            mu, lo, hi = bootstrap_ci([r["pitch_f1_50c"] for r in rs], n_resamples=1000, seed=42)
            f1_m.append(mu)
            f1_lo.append(lo)
            f1_hi.append(hi)
            oct_m.append(float(np.nanmean([r["octave_err_pct"] for r in rs])))
        lw = 1.9 if "HSVC" in m else 1.5
        ms = 7 if mk == "*" else 5.2
        ax1.plot(x_pos, f1_m, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=ms, label=SHORT.get(m, m))
        ax1.fill_between(x_pos, f1_lo, f1_hi, color=col, alpha=0.10)
        ax2.plot(x_pos, oct_m, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=ms, label=SHORT.get(m, m))

    for ax in (ax1, ax2):
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["-6 st", "0 st", "+6 st", "+12 st (Oct Up)"])
        ax.set_xlabel("Requested Pitch Transposition (Semitones)")
        ax.grid(True, linestyle="--", alpha=0.28)

    ax1.set_ylabel("Pitch F1@50c (higher=better)")
    ax1.set_ylim(-0.03, 1.03)
    ax1.set_title("(a) Transposition Fidelity Across 1.5 Octaves (95% CI)")

    ax2.set_ylabel("Octave Error Rate (%, lower=better)")
    ax2.set_ylim(-2, 56)
    ax2.set_title("(b) Octave-Folding Failure Rate Under Transposition")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.10))
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save_fig(fig, "fig_pitch_transposition")


def fig3_forensics_battery(s1, stress, speed):
    models = sorted({r["model"] for r in s1}, key=lambda m: -np.nanmean([r["vc_score"] for r in s1 if r["model"] == m]))
    # Pick top/representative 12 spanning all 10 paradigms for clean readability
    sel = [
        "HSVC V5 (48k, Multi-Spk)",
        "HSVC V5 One-Shot (48k)",
        "YingMusic-SVC (44.1k, 25 ODE)",
        "Seed-VC Singing (44.1k, 25 ODE)",
        "HierSpeech++ (48k)",
        "FACodec v2 (16k)",
        "FreeSVC (24k)",
        "Seed-VC Speech (22k, 25 ODE)",
        "Chatterbox S3Gen (24k)",
        "OpenVoice v2 (22k)",
        "vec2wav 2.0 (24k)",
        "MeanVC 2 (1-NFE, 16k)",
    ]
    y = np.arange(len(sel))
    lbls = [SHORT.get(m, m) for m in sel]

    sil = [stress[m]["silence_floor_dbfs"] for m in sel]
    pau = [stress[m]["pauses_leak_dbfs"] for m in sel]
    pnk = [stress[m]["pink_noise_voicing_pct"] for m in sel]
    lufs_sd = [
        float(np.std([r["lufs_db"] for r in s1 if r["model"] == m and np.isfinite(r.get("lufs_db", np.nan)) and r["lufs_db"] > -70]))
        for m in sel
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.0, 3.45), sharey=True)
    h = 0.36
    ax1.barh(y - h / 2, [-v for v in sil], height=h, color="#0E8A7D", alpha=0.9, label="Pure Silence")
    ax1.barh(y + h / 2, [-v for v in pau], height=h, color="#1B4F72", alpha=0.8, label="Inter-Phrase Pauses")
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Silence Suppression (-dBFS, higher=quieter)")
    ax1.set_xlim(0, 275)
    ax1.set_title("(a) Silence & Pause Leakage")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=6.9)
    ax1.grid(axis="x", linestyle="--", alpha=0.25)

    cols_p = ["#0E8A7D" if v < 15 else ("#D97706" if v < 50 else "#DC2626") for v in pnk]
    ax2.barh(y, pnk, color=cols_p, alpha=0.88, edgecolor="#1F2937", linewidth=0.5)
    for i, v in enumerate(pnk):
        ax2.text(v + 1.8, i, f"{v:.1f}%", va="center", fontsize=7.0)
    ax2.set_xlim(0, 120)
    ax2.set_xlabel("Spurious Voiced Frames on Pink Noise (%)")
    ax2.set_title("(b) Noise Voicing Hallucination")
    ax2.grid(axis="x", linestyle="--", alpha=0.25)

    cols_l = ["#0E8A7D" if v < 2.0 else ("#6366F1" if v < 5.0 else "#DC2626") for v in lufs_sd]
    ax3.barh(y, lufs_sd, color=cols_l, alpha=0.88, edgecolor="#1F2937", linewidth=0.5)
    for i, v in enumerate(lufs_sd):
        ax3.text(v + 0.15, i, f"{v:.2f} dB", va="center", fontsize=7.0)
    ax3.set_xlim(0, 11.4)
    ax3.set_xlabel("Cross-Utterance Loudness SD (dB LUFS)")
    ax3.set_title("(c) Broadcast Loudness Spread")
    ax3.grid(axis="x", linestyle="--", alpha=0.25)

    fig.tight_layout()
    save_fig(fig, "fig_forensics_battery")


def fig4_significance_and_pareto(s1, speed):
    models = sorted({r["model"] for r in s1}, key=lambda m: -np.nanmean([r["vc_score"] for r in s1 if r["model"] == m]))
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.15), gridspec_kw={"width_ratios": [1.0, 1.2], "wspace": 0.25})
    cmap = matplotlib.colors.ListedColormap(["#FCA5A5", "#E5E7EB", "#10B981"])
    ax1.imshow(grid, cmap=cmap, vmin=-1, vmax=1, aspect="equal")
    lbls = [SHORT.get(m, m) for m in models]
    ax1.set_xticks(range(n))
    ax1.set_xticklabels(lbls, rotation=52, ha="right", fontsize=6.5)
    ax1.set_yticks(range(n))
    ax1.set_yticklabels(lbls, fontsize=6.7)
    ax1.set_title("(a) Pairwise Holm-Bonferroni Significance (alpha = 0.05)", fontsize=9.0)
    for i in range(n):
        for j in range(n):
            if i == j:
                ax1.text(j, i, "-", ha="center", va="center", fontsize=6.2, color="#6B7280")
            elif grid[i, j] > 0:
                ax1.text(j, i, "W", ha="center", va="center", fontsize=5.9, color="white", fontweight="bold")
            elif grid[i, j] < 0:
                ax1.text(j, i, "L", ha="center", va="center", fontsize=5.9, color="#7F1D1D")
            else:
                ax1.text(j, i, ".", ha="center", va="center", fontsize=8.0, color="#6B7280")

    # Panel (b): Speed (xRT, log) vs Overall VC Score (4,320 evals), marker size = VRAM, color = SR tier
    sp_models = speed["models"]
    offsets = {
        "HSVC V5 (48k, Multi-Spk)": (-6, 7, "right"),
        "HSVC V5 One-Shot (48k)": (-6, -12, "right"),
        "YingMusic-SVC (44.1k, 25 ODE)": (6, 5, "left"),
        "Seed-VC Singing (44.1k, 25 ODE)": (6, -11, "left"),
        "HierSpeech++ (48k)": (6, 3, "left"),
        "FACodec v2 (16k)": (6, 4, "left"),
        "FreeSVC (24k)": (-6, 5, "right"),
        "Seed-VC Speech (22k, 25 ODE)": (6, 5, "left"),
        "Chatterbox S3Gen (24k)": (6, -10, "left"),
        "FreeVC-24 (24k)": (-6, -10, "right"),
        "OpenVoice v2 (22k)": (-6, -9, "right"),
        "vec2wav 2.0 (24k)": (-6, -9, "right"),
        "MeanVC 2 (1-NFE, 16k)": (6, 4, "left"),
        "MeanVC 2 (3-NFE, 16k)": (6, -10, "left"),
        "kNN-VC (16k)": (-6, 4, "right"),
        "LinearVC (16k)": (-6, -10, "right"),
    }
    for m in models:
        vc = float(np.nanmean([r["vc_score"] for r in s1 if r["model"] == m]))
        xrt = float(sp_models[m]["offline_xrt_med"])
        sr = int(sp_models[m]["meta"].get("native_sr", 16000))
        if "HSVC" in m:
            col, mk, sz = ("#0E8A7D" if "One-Shot" not in m else "#0B4F6C"), ("*" if "One-Shot" not in m else "D"), (190 if "One-Shot" not in m else 85)
        elif sr >= 44100:
            col, mk, sz = "#6C5CE7", "^", 72
        elif sr >= 22000:
            col, mk, sz = "#3B82F6", "o", 56
        else:
            col, mk, sz = "#E11D48", "s", 54
        ax2.scatter(xrt, vc, c=col, marker=mk, s=sz, edgecolors="#111827", linewidths=0.7, zorder=4)
        dx, dy, ha = offsets.get(m, (5, 3, "left"))
        ax2.annotate(
            SHORT.get(m, m),
            (xrt, vc),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.8,
            ha=ha,
            fontweight="bold" if "HSVC" in m else "normal",
            color=col if "HSVC" in m else "#1F2937",
        )

    ax2.set_xscale("log")
    ax2.set_xlim(1.6, 220)
    ax2.set_ylim(28, 74)
    ax2.set_xlabel("Offline Throughput on RTX 3060 Ti (xRT, log scale)")
    ax2.set_ylabel("Overall VC Score (9 Corpora x 5 Conds x 3 Targets)")
    ax2.set_title("(b) Quality vs. Speed Frontier (16 Systems)", fontsize=9.0)
    ax2.grid(True, which="both", linestyle="--", alpha=0.25)

    from matplotlib.lines import Line2D
    leg = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#0E8A7D", markeredgecolor="#111", markersize=10, label="Affiliated ref. (48k, 80ms stream)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#6C5CE7", markeredgecolor="#111", markersize=6.8, label="External 44.1-48 kHz"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#3B82F6", markeredgecolor="#111", markersize=6.8, label="External 22-24 kHz"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#E11D48", markeredgecolor="#111", markersize=6.3, label="External 16 kHz"),
    ]
    ax2.legend(handles=leg, loc="lower left", frameon=True, framealpha=0.92, fontsize=6.6)
    fig.tight_layout()
    save_fig(fig, "fig_significance_and_pareto")


def main():
    s1 = load_jsonl(S1_DIR / "accuracy_results.jsonl")
    s2 = load_jsonl(S2_DIR / "accuracy_results.jsonl")
    stress = json.load(open(S1_DIR / "stress_results.json"))
    speed = json.load(open(S1_DIR / "speed_results.json"))

    fig1_robustness_and_domains(s1)
    fig2_pitch_transposition(s2)
    fig3_forensics_battery(s1, stress, speed)
    fig4_significance_and_pareto(s1, speed)


if __name__ == "__main__":
    main()
