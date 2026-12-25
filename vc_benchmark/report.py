"""Generate a publication-grade BENCHMARK.md leaderboard with bootstrap 95% CIs and Holm-Bonferroni significance."""

import argparse
import gzip
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from vc_benchmark.metrics import composite_vc_score_nof0
from vc_benchmark.stats import bootstrap_ci, clustered_bootstrap_ci, pairwise_significance, rank_correlation


def _fmt_ci(vals: List[Optional[float]], fmt: str = ".1f", mult: float = 1.0) -> str:
    clean = [float(v) for v in vals if v is not None and not np.isnan(float(v))]
    if not clean:
        return "—"
    m, lo, hi = bootstrap_ci(clean)
    if np.isnan(m):
        return "—"
    hw = max(hi - m, m - lo) * mult
    return f"{m * mult:{fmt}} ± {hw:{fmt}}"


def _fmt_cluster_ci(rows: List[Dict[str, Any]], key: str = "vc_score", cluster_key: str = "clip_id", fmt: str = ".1f") -> str:
    clusters: Dict[str, List[float]] = {}
    for r in rows:
        v = r.get(key)
        if v is not None and np.isfinite(float(v)):
            clusters.setdefault(str(r.get(cluster_key, "")), []).append(float(v))
    if not clusters:
        return "—"
    m, lo, hi = clustered_bootstrap_ci(clusters)
    if np.isnan(m):
        return "—"
    hw = max(hi - m, m - lo)
    return f"± {hw:{fmt}}"


def _fmt_num(val: Optional[float], fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{val:{fmt}}{suffix}"


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    if not os.path.exists(path):
        gz_path = path + ".gz"
        if not os.path.exists(gz_path):
            return rows
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def generate_report(results_dir: str, output_md: str) -> str:
    acc_rows = _load_jsonl(os.path.join(results_dir, "accuracy_results.jsonl"))
    stress_path = os.path.join(results_dir, "stress_results.json")
    speed_path = os.path.join(results_dir, "speed_results.json")

    stress_data = json.load(open(stress_path, encoding="utf-8")) if os.path.exists(stress_path) else {}
    speed_data = json.load(open(speed_path, encoding="utf-8")) if os.path.exists(speed_path) else {}

    models = sorted({r["model"] for r in acc_rows} | set(stress_data.keys()) | set(speed_data.get("models", {}).keys()))
    corpora = sorted({r["corpus"] for r in acc_rows})
    conditions = sorted({r["condition"] for r in acc_rows}, key=lambda c: (0 if c == "clean" else 1, c))

    by_model: Dict[str, List[Dict[str, Any]]] = {m: [] for m in models}
    for r in acc_rows:
        by_model[r["model"]].append(r)

    paired_vc: Dict[str, Dict[str, float]] = {m: {} for m in models}
    paired_nof0: Dict[str, Dict[str, float]] = {m: {} for m in models}
    for r in acc_rows:
        ps = round(float(r.get("pitch_shift", 0.0)), 3)
        item_key = f"{r['clip_id']}|{r['condition']}|{r['target_speaker']}|{ps}"
        vc_val = r.get("vc_score")
        paired_vc[r["model"]][item_key] = float(vc_val) if vc_val is not None else float("nan")
        paired_nof0[r["model"]][item_key] = float(composite_vc_score_nof0(r))
    sig = pairwise_significance(paired_vc, alpha=0.05, higher_is_better=True)
    sig_nof0 = pairwise_significance(paired_nof0, alpha=0.05, higher_is_better=True)

    def _sort_key(m: str) -> float:
        vals = [
            float(r["vc_score"])
            for r in by_model[m]
            if r.get("vc_score") is not None and not np.isnan(float(r["vc_score"]))
        ]
        return float(np.mean(vals)) if vals else -1e9

    models_ranked = sorted(models, key=_sort_key, reverse=True)

    lines: List[str] = []
    lines.append("# Voice Conversion Benchmark Report (`vc-benchmark`)\n")
    lines.append(
        f"_Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} — "
        f"{len(models_ranked)} models · {len(corpora)} corpora · {len(conditions)} acoustic conditions · "
        f"{len(acc_rows)} total evaluations._\n"
    )
    if speed_data.get("hardware"):
        hw = speed_data["hardware"]
        lines.append(
            f"**Hardware**: `{hw.get('device')}` | GPU: `{hw.get('gpu')}` | "
            f"CPU: `{hw.get('cpu')}` (threads={hw.get('threads')}) | PyTorch `{hw.get('torch')}`\n"
        )

    lines.append("## 1. Overall Leaderboard (All Corpora & Conditions)\n")
    lines.append(
        "_Confidence intervals are 95% non-parametric bootstrap (`1,000` resamples); `Clip CI` additionally reports source-clip clustered bootstrap half-widths (`2,000` resamples across independent source clips). "
        "`Beats / Loses / Undet.` and `NoF0 B/L/U` are pairwise two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction (`α = 0.05`)._\n"
    )
    has_ws = any(r.get("wespeaker_target") is not None and not np.isnan(float(r["wespeaker_target"])) for r in acc_rows)
    has_lufs = any(r.get("lufs_db") is not None and not np.isnan(float(r["lufs_db"])) for r in acc_rows)
    ws_hdr = " WeSpeaker ↑ |" if has_ws else ""
    ws_sep = "---:|" if has_ws else ""
    lufs_hdr = " LUFS SD ↓ |" if has_lufs else ""
    lufs_sep = "---:|" if has_lufs else ""
    lines.append(
        "| Model | VC Score ↑ | Clip CI | VC-NoF0 ↑ | NoF0 B/L/U | Beats ↑ | Loses ↓ | Undet. | CV Phonetic ↑ | Pitch F1@50c ↑ | F0 Cents ↓ | Oct Err% ↓ | RMS Corr ↑ | SV Target ↑ | SV Shift ↑ |" + ws_hdr + lufs_hdr
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|" + ws_sep + lufs_sep)
    for m in models_ranked:
        rs = by_model[m]
        st = sig.get(m, {"beats": 0, "loses": 0, "undetermined": 0})
        sn = sig_nof0.get(m, {"beats": 0, "loses": 0, "undetermined": 0})
        ws_cell = f" {_fmt_ci([r.get('wespeaker_target') for r in rs], '.3f')} |" if has_ws else ""
        if has_lufs:
            lufs_vals = [float(r["lufs_db"]) for r in rs if r.get("lufs_db") is not None and np.isfinite(float(r["lufs_db"])) and float(r["lufs_db"]) > -70.0]
            lufs_sd = f"{float(np.std(lufs_vals)):.2f}" if len(lufs_vals) >= 2 else "—"
            lufs_cell = f" {lufs_sd} |"
        else:
            lufs_cell = ""
        lines.append(
            f"| **{m}** "
            f"| {_fmt_ci([r['vc_score'] for r in rs], '.1f')} "
            f"| {_fmt_cluster_ci(rs, 'vc_score', 'clip_id', '.1f')} "
            f"| {_fmt_ci([composite_vc_score_nof0(r) for r in rs], '.1f')} "
            f"| {sn['beats']}/{sn['loses']}/{sn['undetermined']} "
            f"| {st['beats']} | {st['loses']} | {st['undetermined']} "
            f"| {_fmt_ci([r['contentvec_sim'] for r in rs], '.3f')} "
            f"| {_fmt_ci([r['pitch_f1_50c'] for r in rs], '.3f')} "
            f"| {_fmt_ci([r['f0_cents_med'] for r in rs], '.1f')} "
            f"| {_fmt_ci([r.get('octave_err_pct') for r in rs], '.2f')} "
            f"| {_fmt_ci([r['rms_corr'] for r in rs], '.3f')} "
            f"| {_fmt_ci([r['sv_target'] for r in rs], '.3f')} "
            f"| {_fmt_ci([r['sv_shift'] for r in rs], '+.3f')} |"
            + ws_cell
            + lufs_cell
        )
    lines.append("")

    if conditions:
        lines.append("## 2. Clean vs. Degraded Robustness (VC Score ↑)\n")
        header = "| Model | " + " | ".join(conditions) + " |"
        sep = "|---|" + "|".join(["---:"] * len(conditions)) + "|"
        lines.append(header)
        lines.append(sep)
        for m in models_ranked:
            cells = []
            for c in conditions:
                vals = [r["vc_score"] for r in by_model[m] if r["condition"] == c]
                cells.append(_fmt_ci(vals, ".1f"))
            lines.append(f"| **{m}** | " + " | ".join(cells) + " |")
        lines.append("")

    if corpora:
        lines.append("## 3. Per-Corpus Unseen Breakdown (Clean Condition, VC Score ↑)\n")
        header = "| Model | " + " | ".join(corpora) + " |"
        sep = "|---|" + "|".join(["---:"] * len(corpora)) + "|"
        lines.append(header)
        lines.append(sep)
        for m in models_ranked:
            cells = []
            for corp in corpora:
                vals = [r["vc_score"] for r in by_model[m] if r["corpus"] == corp and r["condition"] == "clean"]
                if not vals:
                    vals = [r["vc_score"] for r in by_model[m] if r["corpus"] == corp]
                cells.append(_fmt_ci(vals, ".1f"))
            lines.append(f"| **{m}** | " + " | ".join(cells) + " |")
        lines.append("")

    lines.append("## 4. Acoustic Stress Probes, Footprint & Realtime Latency\n")
    lines.append(
        "| Model | Params (M) | FP16 (MB) | Silence (dBFS ↓) | Pauses Leak (dBFS ↓) | 200Hz Comb (dB ↓) | HF 8-16k (dB ↑) | Pink Voicing (% ↓) | Click ΔCrest (dB) | Offline Speed (xRT ↑) | 80ms Stream p50 / p95 (ms ↓) | Peak VRAM (MB ↓) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    sp_models = speed_data.get("models", {})
    for m in models_ranked:
        sd = stress_data.get(m, {})
        sp = sp_models.get(m, {})
        meta = sp.get("meta") or sd.get("meta") or {}
        st_info = sp.get("streaming")
        stream_str = f"{st_info['p50_ms']:.1f} / {st_info['p95_ms']:.1f}" if st_info else "—"
        xrt_str = f"{sp['offline_xrt_med']:.1f} ± {sp['offline_xrt_mad']:.1f}×" if "offline_xrt_med" in sp else "—"
        hf_val = sd.get("sweep_hf_8_16_db") if sd.get("sweep_hf_8_16_db") is not None else sd.get("sweep_hf_ratio_db")
        lines.append(
            f"| **{m}** "
            f"| {_fmt_num(meta.get('params_m'), '.2f')} "
            f"| {_fmt_num(meta.get('fp16_mb'), '.1f')} "
            f"| {_fmt_num(sd.get('silence_floor_dbfs'), '.1f')} "
            f"| {_fmt_num(sd.get('pauses_leak_dbfs'), '.1f')} "
            f"| {_fmt_num(sd.get('sweep_comb_200hz_db'), '.2f')} "
            f"| {_fmt_num(hf_val, '.1f')} "
            f"| {_fmt_num(sd.get('pink_noise_voicing_pct'), '.1f')} "
            f"| {_fmt_num(sd.get('click_crest_delta_db'), '+.1f')} "
            f"| {xrt_str} "
            f"| {stream_str} "
            f"| {_fmt_num(sp.get('peak_vram_mb'), '.0f')} |"
        )
    lines.append("")

    # Section 5: Cross-Domain & Condition Rank Stability (Kendall tau / Spearman rho)
    if len(models_ranked) >= 3 and len(acc_rows) > 0:
        def _mean_by(pred, key="vc_score"):
            out_map: Dict[str, float] = {}
            for m in models_ranked:
                vals = [
                    float(r[key]) for r in by_model[m]
                    if pred(r) and r.get(key) is not None and not np.isnan(float(r[key]))
                ]
                out_map[m] = float(np.mean(vals)) if vals else float("nan")
            return out_map

        rank_pairs = [
            ("Clean vs. Degraded (VC Score)", _mean_by(lambda r: r["condition"] == "clean"), _mean_by(lambda r: r["condition"] != "clean")),
            ("Speech vs. Singing (VC Score)", _mean_by(lambda r: any(k in r["corpus"] for k in ("vctk", "spanish", "uk", "ears_speech"))), _mean_by(lambda r: any(k in r["corpus"] for k in ("gtsinger", "m4singer", "vocalset", "sing")))),
            ("Speech vs. Whisper/Shout (VC Score)", _mean_by(lambda r: any(k in r["corpus"] for k in ("vctk", "spanish", "uk", "ears_speech"))), _mean_by(lambda r: any(k in r["corpus"] for k in ("whisper", "shout")))),
            ("WavLM-SV vs. WeSpeaker", _mean_by(lambda r: True, "sv_target"), _mean_by(lambda r: True, "wespeaker_target")),
            ("ContentVec vs. WavLM-SV", _mean_by(lambda r: True, "contentvec_sim"), _mean_by(lambda r: True, "sv_target")),
            ("Pitch F1 vs. WavLM-SV", _mean_by(lambda r: True, "pitch_f1_50c"), _mean_by(lambda r: True, "sv_target")),
        ]
        valid_pairs = []
        for label, a, b in rank_pairs:
            rc = rank_correlation(a, b)
            if rc["n"] >= 3 and np.isfinite(rc["kendall_tau"]):
                valid_pairs.append((label, rc))
        if valid_pairs:
            lines.append("## 5. Cross-Domain & Metric Rank Stability\n")
            lines.append("| Comparison | Models ($n$) | Kendall's $\\tau$ | Spearman's $\\rho$ | $p$-value ($\\rho$) |")
            lines.append("|---|---:|---:|---:|---:|")
            for label, rc in valid_pairs:
                lines.append(
                    f"| {label} | {rc['n']} | {rc['kendall_tau']:+.3f} | {rc['spearman_rho']:+.3f} | {rc['spearman_p']:.3g} |"
                )
            lines.append("")

    md_text = "\n".join(lines)
    os.makedirs(os.path.dirname(os.path.abspath(output_md)), exist_ok=True)
    with open(output_md, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(f"[vc-benchmark] Wrote report -> {output_md}")
    return output_md


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Generate a Markdown leaderboard or offline HTML report.")
    ap.add_argument("--results-dir", type=str, default="results")
    ap.add_argument("--output", type=str)
    ap.add_argument("--format", choices=("markdown", "html"))
    args = ap.parse_args(argv)
    html = args.format == "html" or (args.format is None and (args.output or "").lower().endswith(".html"))
    if html:
        from vc_benchmark.html_report import generate_html

        generate_html(args.results_dir, args.output or os.path.join(args.results_dir, "index.html"))
    else:
        generate_report(args.results_dir, args.output or "BENCHMARK.md")


if __name__ == "__main__":
    main()
