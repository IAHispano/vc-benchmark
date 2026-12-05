"""Generate an offline HTML benchmark report with comparative audio figures."""

from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median
from urllib.parse import quote

LABELS = {
    "pitch_accuracy_50c_pct": "Pitch within 50 cents (%) ↑",
    "high_pitch_accuracy_50c_pct": "Pitch ≥700 Hz within 50 cents (%) ↑",
    "octave_down_pct": "Octave-down errors (%) ↓",
    "octave_up_pct": "Octave-up errors (%) ↓",
    "voicing_recall_pct": "Voiced frames recovered (%) ↑",
    "false_voicing_pct": "False voicing (%) ↓",
    "pitch_median_abs_cents": "Median pitch error (cents) ↓",
    "pitch_p95_abs_cents": "95th percentile pitch error (cents) ↓",
    "source_f0_p95_hz": "Source 95th percentile F0 (Hz)",
    "output_f0_p95_hz": "Output 95th percentile F0 (Hz)",
    "source_voiced_frames": "Source voiced frames",
    "high_pitch_frames": "Source frames ≥700 Hz",
    "high_pitch_subharmonic_ratio_db": "Energy below the source fundamental (dB) ↓",
    "sv_target": "Target speaker cosine ↑",
    "sv_source": "Source speaker cosine",
    "sv_margin": "Target − source speaker cosine ↑",
    "contentvec_cos": "ContentVec cosine ↑",
    "asr_word_disagreement_pct": "ASR word disagreement (%) ↓",
    "envelope_lag_ms": "Envelope lag (ms, signed)",
    "active_output_gain_db": "Output minus source active level (dB)",
    "active_level_mae_db": "Active loudness error after gain matching (dB) ↓",
    "clipped_pct": "Near-full-scale samples (%) ↓",
    "silence_rms_dbfs": "Silence RMS (dBFS) ↓",
    "silence_peak_dbfs": "Silence peak (dBFS) ↓",
    "silence_p95_frame_dbfs": "Silence 95th percentile frame RMS (dBFS) ↓",
    "silence_coverage_pct": "Declared silence returned (%) ↑",
    "active_dropout_pct": "Active frames classified as dropout (%) ↓",
    "longest_dropout_ms": "Longest dropout (ms) ↓",
    "duration_delta_ms": "Output minus input duration (ms)",
    "source_hf_ratio_db": "Source high-band power density ratio (dB)",
    "output_hf_ratio_db": "Output high-band power density ratio (dB)",
}

LABELS.update({
    "conversion_rtf": "Conversion real-time factor ↓",
    "asr_wer_pct": "ASR word error rate against supplied text (%) ↓",
    "vc_score": "VC score ↑",
    "contentvec_sim": "ContentVec cosine ↑",
    "pitch_f1_50c": "Pitch F1 within 50 cents ↑",
    "f0_cents_med": "Median F0 error (cents) ↓",
    "rms_corr": "RMS envelope correlation ↑",
    "offline_xrt_med": "Offline speed (× realtime) ↑",
    "peak_vram_mb": "Peak VRAM (MB) ↓",
    "silence_floor_dbfs": "Silence floor (dBFS) ↓",
    "stream_p95_ms": "Streaming chunk p95 (ms) ↓",
})

OVERVIEW = (
    "pitch_accuracy_50c_pct", "high_pitch_accuracy_50c_pct", "octave_down_pct",
    "active_dropout_pct", "silence_rms_dbfs", "sv_target", "conversion_rtf",
)


def number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def format_value(key, value):
    if not number(value):
        return "—"
    digits = 0 if key.endswith("_frames") else 3 if key.startswith(("sv_", "contentvec", "conversion_rtf", "cold_rtf")) else 1
    return f"{value:,.{digits}f}"


def href(path, root, output):
    path = (root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Report asset falls outside the results directory: {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return quote(Path(os.path.relpath(path, output.parent)).as_posix(), safe="/")


def metric_table(keys, rows, models):
    used = [key for key in dict.fromkeys(keys) if any(number(row.get(key)) for row in rows.values())]
    if not used:
        return ""
    headers = "".join(f'<th scope="col">{escape(label)}</th>' for label in models.values())
    body = []
    for key in used:
        cells = "".join(f"<td>{format_value(key, rows.get(model, {}).get(key))}</td>" for model in models)
        body.append(f'<tr><th scope="row">{escape(LABELS.get(key, key))}</th>{cells}</tr>')
    return f'<div class="table"><table><thead><tr><th scope="col">Metric</th>{headers}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def comparison_charts(keys, cases, models):
    charts = []
    for key in keys:
        observations = [
            [rows.get(model, {}).get(key) for model in models]
            for rows in cases
        ]
        paired = [values for values in observations if values and all(map(number, values))]
        if not paired:
            continue
        values = [median(column) for column in zip(*paired)]
        is_percent = key.endswith("_pct") and all(0 <= value <= 100 for value in values)
        # Anchor positive and negative scales at zero so bar lengths represent magnitudes.
        low, high = (0, 100) if is_percent else (min(0, *values), max(0, *values))
        span = high - low or 1
        zero = 100 * -low / span
        bars = []
        for index, (label, value) in enumerate(zip(models.values(), values)):
            point = 100 * (value - low) / span
            bars.append(f"""
              <div class="bar-label"><span>{escape(label)}</span><strong>{format_value(key, value)}</strong></div>
              <div class="bar-track" aria-hidden="true">
                <i class="zero" style="left:{zero:.3f}%"></i>
                <i class="bar" style="left:{min(zero, point):.3f}%;width:{abs(point-zero):.3f}%;--series:{index % 6}"></i>
              </div>""")
        charts.append(f"""
          <section class="chart">
            <h3>{escape(LABELS.get(key, key))}</h3>
            <p class="meta">Median · {len(paired)} paired item{'s' if len(paired) != 1 else ''}</p>
            {''.join(bars)}
            <div class="axis"><span>{low:,.1f}</span><span>{high:,.1f}</span></div>
          </section>""")
    return f'<div class="charts">{"".join(charts)}</div>' if charts else ""


def listening_box(tracks):
    options = "".join(f'<option value="{path}">{escape(label)}</option>' for label, path in tracks)
    links = "".join(f'<a href="{path}">{escape(label)}</a>' for label, path in tracks)
    return f"""
      <div class="listen">
        <label>Listening track <select>{options}</select></label>
        <audio controls preload="none" src="{tracks[0][1]}" aria-label="Listening track"></audio>
        <p class="meta">Switch between aligned tracks at the same timestamp.</p>
        <div class="links" aria-label="Audio files">{links}</div>
      </div>"""


def plot_case(path, tracks, case):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import signal

    from vc_benchmark.corpora import BENCH_SR
    from vc_benchmark.diagnostic_metrics import HOP, pitch_track

    waves = [(label, wav) for label, wav in tracks if len(wav)]
    duration = max(len(wav) for _, wav in waves) / BENCH_SR
    peak = max(.01, *(float(np.max(np.abs(wav))) for _, wav in waves))
    fig, axes = plt.subplots(
        len(waves), 2, figsize=(12, max(2.4, 1.8 * len(waves))),
        sharex=True, squeeze=False, layout="constrained",
    )
    fig.suptitle("Waveform envelope and spectrogram")
    for (wave_axis, spec_axis), (label, wav) in zip(axes, waves):
        block = max(1, math.ceil(len(wav) / 1800))
        whole = len(wav) // block * block
        segments = wav[:whole].reshape(-1, block)
        times = (np.arange(len(segments)) + .5) * block / BENCH_SR
        wave_axis.fill_between(times, segments.min(axis=1), segments.max(axis=1), color="#167d91")
        wave_axis.set_ylabel(label, fontsize=8)
        wave_axis.set_ylim(-peak, peak)

        nperseg = min(1536, len(wav))
        hz, seconds, spectrum = signal.stft(wav, BENCH_SR, nperseg=nperseg,
                                             noverlap=max(0, nperseg - 240), nfft=2048)
        keep = hz <= case.get("plot_hz", 8000)
        step = max(1, math.ceil(len(seconds) / 1800))
        db = 20 * np.log10(np.maximum(np.abs(spectrum[keep, ::step]), 1e-8))
        pixel = spec_axis.pcolormesh(seconds[::step], hz[keep], db, shading="auto",
                                      cmap="magma", vmin=-110, vmax=-20, rasterized=True)
        if case.get("score_pitch", True):
            f0 = pitch_track(wav, len(wav) // HOP, floor=case.get("pitch_floor", 50))
            if np.any(f0 > 0):
                spec_axis.plot((np.arange(len(f0)) + .5) * HOP / BENCH_SR,
                               np.where(f0 > 0, f0, np.nan), color="#59e9d8", lw=.85)
        for start, end in case["intervals"]:
            wave_axis.axvspan(start, end, color="#e1a130", alpha=.20, lw=0)
            spec_axis.axvspan(start, end, color="white", alpha=.18, lw=0)
        spec_axis.set_ylabel("Hz")
        spec_axis.set_ylim(0, case.get("plot_hz", 8000))

    for axis in axes[-1]:
        axis.set(xlabel="Time (s)", xlim=(0, duration))
    fig.colorbar(pixel, ax=axes[:, 1], label="Magnitude (dBFS)", pad=.02, shrink=.88)
    fig.savefig(path, dpi=125)
    plt.close(fig)


def render_case(case, models, root, output):
    from vc_benchmark.corpora import load_audio_48k

    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", case["id"]):
        raise ValueError(f'Invalid diagnostic case ID: {case["id"]}')
    audios = [("Converter input", case["input_audio"])]
    if case.get("clean_audio"):
        audios.append(("Clean source", case["clean_audio"]))
    for model in case["models"]:
        if model.get("audio"):
            audios.append((models[model["model_id"]], model["audio"]))
    errors = [
        f'<li><strong>{escape(models[row["model_id"]])}</strong> {escape(row["error"])}</li>'
        for row in case["models"] if row.get("error")
    ]
    error_html = f'<ul class="errors">{"".join(errors)}</ul>' if errors else ""
    plot_path = f'spectrograms/{case["id"]}.png'
    # Resolve each audio asset before passing it to the decoder.
    tracks = [(label, href(path, root, output)) for label, path in audios]
    plot_case(root / plot_path, [(label, load_audio_48k(root / path)) for label, path in audios], case)
    rows = {model["model_id"]: model["metrics"] for model in case["models"]}
    interesting = metric_table(case["primary"], rows, models)
    keys = sorted(set().union(*rows.values()) - set(case["primary"]))
    rest = metric_table(keys, rows, models)
    metadata = " · ".join(str(value) for value in (
        case["domain"], case.get("source_split"), case.get("condition"), case.get("language"),
        case.get("target"), f'{case["duration_sec"]:.2f} s',
    ) if value)
    transcripts = ""
    if case.get("source_asr_transcript") is not None:
        text_rows = [("Supplied transcript" if "transcript" in case else "Source ASR", case["source_asr_transcript"])]
        text_rows.extend((models[row["model_id"]], row["asr_transcript"])
                         for row in case["models"] if row.get("asr_transcript") is not None)
        transcripts = '<h3>Transcripts</h3><dl>' + "".join(
            f'<dt>{escape(label)}</dt><dd>{escape(text or "∅")}</dd>' for label, text in text_rows
        ) + '</dl>'
    note = f'<p>{escape(case["listen_for"])}</p>' if case.get("listen_for") else ""
    image_path = href(plot_path, root, output)
    return f"""
    <section class="case" id="{escape(case["id"], quote=True)}" data-domain="{escape(case["domain"], quote=True)}">
      <h2>{escape(case["label"])}</h2>
      <p class="meta">{escape(metadata)}</p>{note}
      {listening_box(tracks)}{error_html}{interesting}
      <details>
        <summary>Waveforms, spectrograms and full metrics</summary>
        <a href="{image_path}"><img loading="lazy" src="{image_path}" alt="Aligned waveforms and spectrograms for {escape(case["label"], quote=True)}"></a>
        <p class="meta">Teal lines show estimated F0. Shaded spans mark measured silence.</p>
        {rest}{transcripts}
      </details>
    </section>"""


def diagnostic_page(report, root, output):
    models = {model["id"]: model["label"] for model in report["models"]}
    cases = report["results"]
    rows = [{row["model_id"]: row["metrics"] for row in case["models"]} for case in cases]
    charts = comparison_charts(OVERVIEW, rows, models)
    panels = "".join(render_case(case, models, root, output) for case in cases)
    jump = "".join(f'<a href="#{escape(case["id"], quote=True)}">{escape(case["label"])}</a>' for case in cases)
    domains = sorted({case["domain"] for case in cases})
    filters = "".join(f'<option value="{escape(domain, quote=True)}">{escape(domain.title())}</option>' for domain in domains)
    enrollment = "".join(
        f'<a href="{href(ref["audio"], root, output)}">{escape(target)} · {index + 1}</a>'
        for target, refs in report["target_refs"].items() for index, ref in enumerate(refs)
    )
    conditioning = "".join(
        f'<a href="{href(ref["audio"], root, output)}">{escape(target)}</a>'
        for target, ref in report.get("conditioning_refs", {}).items()
    )
    errors = "".join(f'<li>{escape(model["label"])} · {escape(model["error"])}</li>'
                     for model in report["models"] if model.get("error"))
    status = ""
    if not report.get("complete") or report.get("failures"):
        status = '<p class="errors" role="status">Some conversions are missing. Review the run status and per-case errors.</p>'
    overview = f'<h2>Paired summary</h2>{charts}' if charts else ""
    return f"""
      <header>
        <h1>{escape(report["name"])}</h1>
        <p class="meta">{len(cases)} cases · {len(models)} models · {report["sample_rate"] // 1000} kHz mono · {escape(report.get("gpu") or report["device"])}</p>
        <p>{escape(report.get("reference_scope", ""))}</p>
        <a href="{href("diagnostics.json", root, output)}">Numerical results and provenance</a>
      </header>
      {status}{f'<ul class="errors">{errors}</ul>' if errors else ""}
      {overview}
      {f'<h2>Target enrollment</h2><div class="links">{enrollment}</div>' if enrollment else ""}
      {f'<h2>Conversion references</h2><div class="links">{conditioning}</div>' if conditioning else ""}
      <h2>Listening bank</h2>
      <label id="domain-filter" hidden>Filter cases <select><option value="">All domains</option>{filters}</select></label>
      <nav class="links" aria-label="Test cases">{jump}</nav>
      {panels}
      <footer>
        <h2>Metric definitions</h2>
        <p>Pitch is scored on the original timeline using independent Praat autocorrelation at 10 ms resolution.
          The generated register ladder has a known pitch reference. Missing voiced frames and truncated tails count against pitch accuracy.
          High-register scores use source frames at or above 700 Hz. See each case for the frame count.</p>
        <p>Silence scores use declared time intervals. Truncated intervals show coverage with empty floor values.
          Digital zero is displayed at the RMS numerical floor of −240 dBFS.
          Waveforms and spectrograms share level, time and frequency scales within each case.
          High-band power density compares 8–20 kHz with 0.1–8 kHz.
          Subharmonic energy measures output energy below the expected source fundamental on high notes.</p>
        <p>Speaker and content embeddings are similarity proxies. ASR uses supplied text where available and reports source transcript disagreement otherwise.
          Conversion real-time factor is wall time divided by input duration. It excludes runner setup and includes runner I/O.
          Aggregate bars use case medians over the items scored for every listed model.</p>
      </footer>"""


def matrix_page(root, output):
    from vc_benchmark.report import _load_jsonl

    source = root / "accuracy_results.jsonl"
    rows = _load_jsonl(str(source))
    stress_path, speed_path = root / "stress_results.json", root / "speed_results.json"
    stress = json.loads(stress_path.read_text(encoding="utf-8")) if stress_path.is_file() else {}
    speed = json.loads(speed_path.read_text(encoding="utf-8")) if speed_path.is_file() else {}
    speed_models = speed.get("models", {})
    names = sorted({row["model"] for row in rows} | stress.keys() | speed_models.keys())
    if not names:
        raise ValueError(f"No benchmark results in {root}")
    models = dict(zip(names, names))
    groups = defaultdict(dict)
    for row in rows:
        key = (row["corpus"], row["condition"], row["clip_id"], row["target_speaker"], row.get("pitch_shift"))
        groups[key][row["model"]] = row
    keys = ("vc_score", "contentvec_sim", "pitch_f1_50c", "f0_cents_med", "rms_corr", "sv_target")
    stress_rows = {}
    for model in models:
        measured = speed_models.get(model, {})
        stress_rows[model] = {
            **stress.get(model, {}), **measured,
            "stream_p95_ms": (measured.get("streaming") or {}).get("p95_ms"),
        }
    speed_keys = ("silence_floor_dbfs", "offline_xrt_med", "stream_p95_ms", "peak_vram_mb")
    slices = defaultdict(list)
    for (corpus, condition, *_), scores in groups.items():
        slices[(corpus, condition)].append(scores)
    sections = []
    for (corpus, condition), scores in sorted(slices.items()):
        charts = comparison_charts(("vc_score",), scores, models)
        if charts:
            sections.append(f"<details><summary>{escape(corpus)} · {escape(condition)}</summary>{charts}</details>")
    links = "".join(f'<a href="{href(path.name, root, output)}">{path.name}</a>'
                    for path in (source, stress_path, speed_path) if path.is_file())
    return f"""
      <header><h1>Voice conversion benchmark</h1>
        <p class="meta">{len(models)} models · {len(groups)} matched clip, condition and target groups</p>
        <nav class="links" aria-label="Raw results">{links}</nav>
      </header>
      <h2>Paired matrix results</h2>
      <p>Charts show medians over items scored for every listed model.</p>
      {comparison_charts(keys, list(groups.values()), models)}
      {f'<h2>Corpus and condition breakdown</h2>{"".join(sections)}' if sections else ""}
      <h2>Stress and speed results</h2>
      {comparison_charts(speed_keys, [stress_rows], models)}
      {metric_table(speed_keys, stress_rows, models)}
      <p class="meta">Run a case manifest to add time-aligned audio and spectrograms.</p>"""


def generate_html(results_dir, output_html):
    root, output = Path(results_dir).resolve(), Path(output_html).resolve()
    diagnostics = root / "diagnostics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if diagnostics.is_file():
        payload = json.loads(diagnostics.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1:
            raise ValueError("Unsupported diagnostic result schema")
        (root / "spectrograms").mkdir(exist_ok=True)
        title = payload["name"]
        body = diagnostic_page(payload, root, output)
    else:
        title = "Voice conversion benchmark"
        body = matrix_page(root, output)
    assets = Path(__file__).with_name("report_assets")
    css = (assets / "report.css").read_text(encoding="utf-8")
    script = (assets / "report.js").read_text(encoding="utf-8")
    output.write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>{css}</style>
</head>
<body><main>{body}</main><script>{script}</script></body>
</html>
""", encoding="utf-8")
    print(f"HTML report written to {output}")
    return str(output)
