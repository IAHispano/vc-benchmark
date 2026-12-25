"""Double-blind ITU-R BS.1534 MUSHRA / ITU-T P.800 MOS & SMOS listening test suite.

Provides two standalone, zero-server scientific tools:
  1. ``build_listening_test`` (CLI: ``vc-bench-listen``):
     Takes a JSON trial manifest of converted WAVs (and optional source / disjoint
     target enrollment WAVs), equalizes loudness to prevent level bias, optionally
     synthesizes a 3.5 kHz zero-phase low-pass ITU-R BS.1534 anchor and hidden
     reference, randomizes per-trial candidate order into opaque labels (A, B, ...),
     stores the private mapping in ``blinding_key.json``, and outputs a clean,
     self-contained HTML5 listening interface with mandatory playback verification.
  2. ``analyze_listening_results`` (CLI: ``vc-bench-listen-analyze``):
     Unblinds one or more rater JSON files using ``blinding_key.json``, applies
     ITU-R BS.1534 hidden-reference rater screening, computes Krippendorff's alpha
     (interval) inter-rater reliability, 95% bootstrap CIs (item and trial-clustered),
     paired Holm-Bonferroni Wilcoxon significance, and rank-biserial effect sizes.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, sosfiltfilt

from vc_benchmark.metrics import integrated_lufs
from vc_benchmark.stats import (
    bootstrap_ci,
    clustered_bootstrap_ci,
    pairwise_matrix,
    pairwise_significance,
)

HIDDEN_REF_KEY = "__hidden_reference__"
ANCHOR_3500_KEY = "__anchor_3500hz__"
LISTEN_SR = 48000


def make_lowpass_anchor(wav: np.ndarray, sr: int = LISTEN_SR, cutoff_hz: float = 3500.0) -> np.ndarray:
    """Create a zero-phase 6th-order 3.5 kHz low-pass ITU-R BS.1534 anchor."""
    x = np.asarray(wav, dtype=np.float64)
    if len(x) < 32 or cutoff_hz >= 0.48 * sr:
        return x.astype(np.float32)
    sos = butter(6, cutoff_hz, btype="lowpass", fs=float(sr), output="sos")
    y = sosfiltfilt(sos, x)
    # Match RMS to original to prevent loudness cues on the anchor
    rms_x = float(np.sqrt(np.mean(x * x) + 1e-18))
    rms_y = float(np.sqrt(np.mean(y * y) + 1e-18))
    if rms_y > 1e-9:
        y = y * (rms_x / rms_y)
    peak = float(np.max(np.abs(y)))
    if peak > 0.98:
        y = y * (0.98 / peak)
    return y.astype(np.float32)


def _load_mono_48k(path: str, sr_out: int = LISTEN_SR) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != sr_out:
        wav = soxr.resample(wav, sr, sr_out, quality="VHQ").astype(np.float32)
    return wav.astype(np.float32)


def _normalize_lufs(wav: np.ndarray, target_lufs: Optional[float], sr: int = LISTEN_SR) -> np.ndarray:
    if target_lufs is None or len(wav) < 16:
        return wav
    cur = integrated_lufs(wav, sr=sr)
    if not np.isfinite(cur) or cur < -65.0:
        return wav
    gain = float(10.0 ** ((target_lufs - cur) / 20.0))
    y = wav.astype(np.float64) * gain
    peak = float(np.max(np.abs(y)))
    if peak > 0.98:
        y = y * (0.98 / peak)
    return y.astype(np.float32)


def krippendorff_alpha_interval(ratings_matrix: np.ndarray) -> float:
    """Compute Krippendorff's alpha (interval metric) for a [n_raters, n_units] matrix with NaNs allowed."""
    mat = np.asarray(ratings_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 2:
        return float("nan")

    # Collect per-unit valid ratings (units with >= 2 ratings contribute to observed disagreement)
    unit_vals: List[np.ndarray] = []
    all_vals: List[float] = []
    for u in range(mat.shape[1]):
        v = mat[:, u]
        v = v[np.isfinite(v)]
        if len(v) >= 2:
            unit_vals.append(v)
            all_vals.extend(v.tolist())

    n_total = len(all_vals)
    if n_total < 4 or len(unit_vals) < 2:
        return float("nan")

    # Observed disagreement Do
    do_num = 0.0
    for v in unit_vals:
        m_u = len(v)
        # sum_{i != j} (v_i - v_j)^2 / (m_u - 1) = 2 * m_u * var(v) / (m_u - 1)
        do_num += float(2.0 * m_u * np.var(v) / (m_u - 1.0))
    d_obs = do_num / float(n_total)

    # Expected disagreement De over pooled values
    pooled = np.asarray(all_vals, dtype=np.float64)
    d_exp = float(2.0 * n_total * np.var(pooled) / (n_total - 1.0))
    if d_exp <= 1e-12:
        return 1.0 if d_obs <= 1e-12 else 0.0
    return float(1.0 - d_obs / d_exp)


def _render_html(study_cfg: Dict[str, Any]) -> str:
    cfg_json = json.dumps(study_cfg, indent=None)
    title_esc = html.escape(study_cfg.get("title", "Blind Voice Conversion Listening Test"))
    mode = study_cfg.get("mode", "mushra")
    is_mushra = mode == "mushra"
    scale_desc = (
        "Rate each stimulus from 0 (Bad) to 100 (Excellent) relative to the reference. "
        "At least one clip may be the hidden reference (rate 100 if indistinguishable)."
        if is_mushra
        else "Rate Naturalness (MOS) and Target Speaker Similarity (SMOS) from 1.0 (Bad) to 5.0 (Excellent)."
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{title_esc}</title>
<style>
  :root {{ --navy:#1B4F72; --teal:#0E8A7D; --coral:#D95F02; --bg:#F8FAFC; --ink:#0F172A; --muted:#475569; --border:#CBD5E1; }}
  * {{ box-sizing:border-box; }}
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--ink); margin:0; padding:24px; }}
  .wrap {{ max-width:960px; margin:0 auto; }}
  .card {{ background:#fff; border:1px solid var(--border); border-radius:12px; padding:20px; margin-bottom:16px; box-shadow:0 2px 6px rgba(15,23,42,.04); }}
  h1 {{ margin:0 0 6px; font-size:1.35rem; color:var(--navy); }}
  .sub {{ color:var(--muted); font-size:0.92rem; margin:0 0 12px; }}
  .row {{ display:flex; gap:12px; flex-wrap:wrap; align-items:center; }}
  label {{ font-size:0.86rem; font-weight:600; color:var(--muted); }}
  input[type=text], select {{ padding:6px 10px; border:1px solid var(--border); border-radius:6px; font-size:0.9rem; }}
  .progress {{ height:8px; background:#E2E8F0; border-radius:99px; overflow:hidden; margin:12px 0; }}
  .progress > div {{ height:100%; background:var(--teal); transition:width .25s ease; }}
  .ref-box {{ background:#EFF6FF; border:1px solid #93C5FD; border-radius:10px; padding:12px 14px; margin-bottom:14px; }}
  .cand {{ border:1px solid var(--border); border-radius:10px; padding:12px 14px; margin-bottom:10px; background:#fff; }}
  .cand.played {{ border-color:#5EEAD4; background:#F2FBF9; }}
  .cand-hdr {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; }}
  .badge {{ font-size:0.75rem; font-weight:700; padding:2px 8px; border-radius:99px; background:#E2E8F0; color:var(--ink); }}
  .badge.ok {{ background:#CCFBF1; color:#0B6E64; }}
  audio {{ width:100%; height:36px; }}
  .slider-row {{ display:grid; grid-template-columns:150px 1fr 56px; gap:10px; align-items:center; margin-top:8px; }}
  input[type=range] {{ width:100%; accent-color:var(--navy); }}
  .val {{ font-weight:700; text-align:right; font-variant-numeric:tabular-nums; color:var(--navy); }}
  button {{ background:var(--navy); color:#fff; border:none; border-radius:8px; padding:10px 18px; font-weight:600; cursor:pointer; font-size:0.92rem; }}
  button.secondary {{ background:#E2E8F0; color:var(--ink); }}
  button:disabled {{ opacity:0.45; cursor:not-allowed; }}
  .warn {{ color:var(--coral); font-size:0.86rem; font-weight:600; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>{title_esc}</h1>
    <p class="sub">{html.escape(scale_desc)}</p>
    <div class="row">
      <label>Rater ID <input id="raterId" type="text" placeholder="e.g. rater_01" /></label>
      <label>Listening Device
        <select id="deviceType">
          <option value="studio_headphones">Studio Headphones</option>
          <option value="consumer_headphones">Consumer Headphones / IEMs</option>
          <option value="studio_monitors">Studio Monitors</option>
          <option value="laptop_speakers">Laptop Speakers</option>
        </select>
      </label>
      <span id="trialCounter" style="margin-left:auto;font-weight:700;color:var(--navy);"></span>
    </div>
    <div class="progress"><div id="progBar" style="width:0%"></div></div>
  </div>
  <div id="trialHost"></div>
  <div class="card row" style="justify-content:space-between;">
    <button class="secondary" id="prevBtn" onclick="go(-1)">Previous</button>
    <span id="gateMsg" class="warn"></span>
    <div class="row">
      <button id="nextBtn" onclick="go(1)">Next Trial</button>
      <button id="dlBtn" style="display:none;background:var(--teal);" onclick="downloadResults()">Download Ratings JSON</button>
    </div>
  </div>
</div>
<script>
const STUDY = {cfg_json};
let idx = 0;
const state = {{ played: {{}}, scores: {{}} }};
for (const t of STUDY.trials) {{
  state.played[t.trial_id] = {{}};
  state.scores[t.trial_id] = {{}};
  for (const c of t.candidates) {{
    state.played[t.trial_id][c.code] = false;
    state.scores[t.trial_id][c.code] = STUDY.mode === "mushra"
      ? {{ naturalness: 50 }}
      : {{ mos: 3.0, smos: 3.0 }};
  }}
}}

function stopOthers(cur) {{
  document.querySelectorAll("audio").forEach(a => {{ if (a !== cur) a.pause(); }});
}}

function allPlayed(t) {{
  return t.candidates.every(c => state.played[t.trial_id][c.code]);
}}

function render() {{
  const t = STUDY.trials[idx];
  document.getElementById("trialCounter").textContent = `Trial ${{idx + 1}} / ${{STUDY.trials.length}} · ${{t.domain || "general"}}`;
  document.getElementById("progBar").style.width = `${{100 * (idx + 1) / STUDY.trials.length}}%`;
  const host = document.getElementById("trialHost");
  let h = `<div class="card"><h2 style="margin:0 0 10px;font-size:1.08rem;">${{t.label || t.trial_id}}</h2>`;
  if (t.source_audio || t.target_ref_audio) {{
    h += `<div class="ref-box"><div class="row" style="gap:18px;">`;
    if (t.source_audio) {{
      h += `<div style="flex:1;min-width:260px;"><label>Source Reference (Content / Melody)</label><audio controls src="${{t.source_audio}}" onplay="stopOthers(this)"></audio></div>`;
    }}
    if (t.target_ref_audio) {{
      h += `<div style="flex:1;min-width:260px;"><label>Target Voice Reference (Disjoint Enrollment)</label><audio controls src="${{t.target_ref_audio}}" onplay="stopOthers(this)"></audio></div>`;
    }}
    h += `</div></div>`;
  }}
  for (const c of t.candidates) {{
    const p = state.played[t.trial_id][c.code];
    const sc = state.scores[t.trial_id][c.code];
    h += `<div class="cand ${{p ? "played" : ""}}" id="cand_${{c.code}}">
      <div class="cand-hdr"><strong>System ${{c.code}}</strong><span class="badge ${{p ? "ok" : ""}}" id="badge_${{c.code}}">${{p ? "Listened" : "Not played"}}</span></div>
      <audio controls src="${{c.audio}}" onplay="stopOthers(this)" onended="markPlayed('${{t.trial_id}}','${{c.code}}')"></audio>`;
    if (STUDY.mode === "mushra") {{
      h += `<div class="slider-row"><span>Quality (0–100)</span>
        <input type="range" min="0" max="100" step="1" value="${{sc.naturalness}}" oninput="setScore('${{t.trial_id}}','${{c.code}}','naturalness',Number(this.value))" />
        <span class="val" id="val_${{c.code}}_naturalness">${{sc.naturalness}}</span></div>`;
    }} else {{
      h += `<div class="slider-row"><span>Naturalness (MOS)</span>
        <input type="range" min="1" max="5" step="0.5" value="${{sc.mos}}" oninput="setScore('${{t.trial_id}}','${{c.code}}','mos',Number(this.value))" />
        <span class="val" id="val_${{c.code}}_mos">${{sc.mos.toFixed(1)}}</span></div>`;
      if (t.target_ref_audio) {{
        h += `<div class="slider-row"><span>Speaker Sim. (SMOS)</span>
          <input type="range" min="1" max="5" step="0.5" value="${{sc.smos}}" oninput="setScore('${{t.trial_id}}','${{c.code}}','smos',Number(this.value))" />
          <span class="val" id="val_${{c.code}}_smos">${{sc.smos.toFixed(1)}}</span></div>`;
      }}
    }}
    h += `</div>`;
  }}
  h += `</div>`;
  host.innerHTML = h;
  updateNav();
}}

function markPlayed(tid, code) {{
  state.played[tid][code] = true;
  const el = document.getElementById("cand_" + code);
  const bg = document.getElementById("badge_" + code);
  if (el) el.classList.add("played");
  if (bg) {{ bg.classList.add("ok"); bg.textContent = "Listened"; }}
  updateNav();
}}

function setScore(tid, code, field, val) {{
  state.scores[tid][code][field] = val;
  const el = document.getElementById(`val_${{code}}_${{field}}`);
  if (el) el.textContent = STUDY.mode === "mushra" ? String(val) : val.toFixed(1);
}}

function updateNav() {{
  const t = STUDY.trials[idx];
  const ready = allPlayed(t);
  document.getElementById("prevBtn").disabled = idx === 0;
  const isLast = idx === STUDY.trials.length - 1;
  document.getElementById("nextBtn").style.display = isLast ? "none" : "inline-block";
  document.getElementById("nextBtn").disabled = !ready;
  document.getElementById("dlBtn").style.display = isLast ? "inline-block" : "none";
  document.getElementById("dlBtn").disabled = !ready;
  document.getElementById("gateMsg").textContent = ready ? "" : "Play every candidate completely to unlock submission.";
}}

function go(delta) {{
  idx = Math.max(0, Math.min(STUDY.trials.length - 1, idx + delta));
  render();
}}

function downloadResults() {{
  const payload = {{
    study_id: STUDY.study_id,
    mode: STUDY.mode,
    rater_id: (document.getElementById("raterId").value || "anonymous").trim(),
    device: document.getElementById("deviceType").value,
    submitted_utc: new Date().toISOString(),
    ratings: state.scores,
  }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `ratings_${{payload.rater_id.replace(/[^a-zA-Z0-9_-]/g, "_")}}.json`;
  a.click();
}}

render();
</script>
</body>
</html>
"""


def build_listening_test(
    manifest: Dict[str, Any],
    out_dir: str,
    mode: str = "mushra",
    seed: int = 42,
    include_hidden_ref: bool = True,
    include_anchor: bool = True,
    loudness_norm_lufs: Optional[float] = -20.0,
) -> Dict[str, str]:
    """Generate a self-contained double-blind listening study package + private blinding key."""
    if mode not in ("mushra", "mos"):
        raise ValueError(f"Unsupported listening test mode: {mode}")

    out_root = Path(out_dir)
    audio_dir = out_root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    trials_in = manifest.get("trials", [])
    if not trials_in:
        raise ValueError("Manifest must contain a non-empty 'trials' list.")

    study_id = hashlib.sha256(
        json.dumps({"seed": seed, "mode": mode, "n": len(trials_in)}, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]

    public_trials: List[Dict[str, Any]] = []
    blinding_map: Dict[str, Dict[str, str]] = {}

    for t_idx, tr in enumerate(trials_in, start=1):
        tid = str(tr.get("trial_id", f"trial_{t_idx:02d}"))
        t_pub: Dict[str, Any] = {
            "trial_id": tid,
            "label": str(tr.get("label", f"Trial {t_idx}")),
            "domain": str(tr.get("domain", "general")),
            "candidates": [],
        }

        src_wav: Optional[np.ndarray] = None
        if tr.get("source_wav"):
            src_wav = _normalize_lufs(_load_mono_48k(tr["source_wav"]), loudness_norm_lufs)
            rel_src = f"audio/t{t_idx:02d}_ref_source.wav"
            sf.write(out_root / rel_src, src_wav, LISTEN_SR, subtype="PCM_16")
            t_pub["source_audio"] = rel_src

        if tr.get("target_ref_wav"):
            tgt_wav = _normalize_lufs(_load_mono_48k(tr["target_ref_wav"]), loudness_norm_lufs)
            rel_tgt = f"audio/t{t_idx:02d}_ref_target.wav"
            sf.write(out_root / rel_tgt, tgt_wav, LISTEN_SR, subtype="PCM_16")
            t_pub["target_ref_audio"] = rel_tgt

        entries: List[Tuple[str, np.ndarray]] = []
        for sys_name, wav_path in sorted(tr.get("systems", {}).items()):
            entries.append((str(sys_name), _normalize_lufs(_load_mono_48k(wav_path), loudness_norm_lufs)))

        if mode == "mushra" and src_wav is not None:
            if include_hidden_ref:
                entries.append((HIDDEN_REF_KEY, src_wav))
            if include_anchor:
                entries.append((ANCHOR_3500_KEY, make_lowpass_anchor(src_wav, LISTEN_SR, 3500.0)))

        perm = rng.permutation(len(entries))
        blinding_map[tid] = {}
        for pos, p_i in enumerate(perm):
            sys_name, wav = entries[int(p_i)]
            code = chr(ord("A") + pos) if pos < 26 else f"S{pos + 1}"
            rel_cand = f"audio/t{t_idx:02d}_cand_{code}.wav"
            sf.write(out_root / rel_cand, wav, LISTEN_SR, subtype="PCM_16")
            t_pub["candidates"].append({"code": code, "audio": rel_cand})
            blinding_map[tid][code] = sys_name

        public_trials.append(t_pub)

    study_cfg = {
        "study_id": study_id,
        "title": str(manifest.get("title", "vc-benchmark Blind Listening Evaluation")),
        "mode": mode,
        "loudness_norm_lufs": loudness_norm_lufs,
        "trials": public_trials,
    }
    html_path = out_root / "index.html"
    html_path.write_text(_render_html(study_cfg), encoding="utf-8")

    key_payload = {
        "study_id": study_id,
        "mode": mode,
        "seed": seed,
        "blinding_map": blinding_map,
    }
    key_path = out_root / "blinding_key.json"
    key_path.write_text(json.dumps(key_payload, indent=2) + "\n", encoding="utf-8")
    return {"html": str(html_path), "blinding_key": str(key_path), "study_id": study_id}


def analyze_listening_results(
    blinding_key_path: str,
    rater_json_paths: Sequence[str],
    metric_field: Optional[str] = None,
    screen_hidden_ref_min: float = 80.0,
    screen_max_fail_frac: float = 0.15,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Unblind rater files, screen per ITU-R BS.1534, and compute CIs, reliability, and significance."""
    key_data = json.loads(Path(blinding_key_path).read_text(encoding="utf-8"))
    mode = key_data["mode"]
    bmap: Dict[str, Dict[str, str]] = key_data["blinding_map"]
    field = metric_field or ("naturalness" if mode == "mushra" else "mos")

    raters_raw = [json.loads(Path(p).read_text(encoding="utf-8")) for p in rater_json_paths]
    screened_out: List[str] = []
    valid_raters: List[Dict[str, Any]] = []

    for r_idx, rdata in enumerate(raters_raw):
        rid = str(rdata.get("rater_id", f"rater_{r_idx + 1}"))
        ratings = rdata.get("ratings", {})
        # ITU-R BS.1534 hidden-reference post-screening (MUSHRA mode)
        if mode == "mushra":
            href_total = 0
            href_fail = 0
            for tid, code_map in bmap.items():
                for code, sys_name in code_map.items():
                    if sys_name == HIDDEN_REF_KEY and tid in ratings and code in ratings[tid]:
                        val = ratings[tid][code].get(field)
                        if val is not None:
                            href_total += 1
                            if float(val) < screen_hidden_ref_min:
                                href_fail += 1
            if href_total > 0 and (href_fail / float(href_total)) > screen_max_fail_frac:
                screened_out.append(rid)
                continue
        valid_raters.append({"rater_id": rid, "ratings": ratings})

    # Unblind into per-system values, paired (rater, trial) keys, and Krippendorff matrix
    sys_values: Dict[str, List[float]] = {}
    sys_by_trial: Dict[str, Dict[str, List[float]]] = {}
    paired_scores: Dict[str, Dict[str, float]] = {}
    unit_keys: List[Tuple[str, str]] = []
    seen_units = set()

    for r_i, r in enumerate(valid_raters):
        for tid, code_map in sorted(bmap.items()):
            tr_ratings = r["ratings"].get(tid, {})
            for code, sys_name in code_map.items():
                if code not in tr_ratings or field not in tr_ratings[code]:
                    continue
                val = float(tr_ratings[code][field])
                sys_values.setdefault(sys_name, []).append(val)
                sys_by_trial.setdefault(sys_name, {}).setdefault(tid, []).append(val)
                paired_scores.setdefault(sys_name, {})[f"{r['rater_id']}|{r_i}|{tid}"] = val
                if (tid, sys_name) not in seen_units:
                    seen_units.add((tid, sys_name))
                    unit_keys.append((tid, sys_name))

    unit_keys.sort()
    mat = np.full((len(valid_raters), len(unit_keys)), np.nan, dtype=np.float64)
    unit_idx = {u: j for j, u in enumerate(unit_keys)}
    for r_i, r in enumerate(valid_raters):
        for tid, code_map in bmap.items():
            tr_ratings = r["ratings"].get(tid, {})
            for code, sys_name in code_map.items():
                if code in tr_ratings and field in tr_ratings[code]:
                    mat[r_i, unit_idx[(tid, sys_name)]] = float(tr_ratings[code][field])

    alpha_k = krippendorff_alpha_interval(mat)
    sig = pairwise_significance(paired_scores, alpha=alpha, higher_is_better=True)
    pmatrix = pairwise_matrix(paired_scores, alpha=alpha, higher_is_better=True)

    summary = []
    for sys_name in sorted(sys_values.keys(), key=lambda s: -float(np.mean(sys_values[s]))):
        m, lo, hi = bootstrap_ci(sys_values[sys_name])
        cm, clo, chi = clustered_bootstrap_ci(sys_by_trial[sys_name])
        st = sig.get(sys_name, {"beats": 0, "loses": 0, "undetermined": 0})
        summary.append({
            "system": sys_name,
            "n_ratings": len(sys_values[sys_name]),
            "mean": round(m, 3),
            "ci95_lo": round(lo, 3),
            "ci95_hi": round(hi, 3),
            "trial_clustered_ci95_hw": round(max(chi - cm, cm - clo), 3) if np.isfinite(cm) else None,
            "beats": st["beats"],
            "loses": st["loses"],
            "undetermined": st["undetermined"],
        })

    return {
        "study_id": key_data["study_id"],
        "mode": mode,
        "metric_field": field,
        "n_raters_total": len(raters_raw),
        "n_raters_retained": len(valid_raters),
        "screened_out_raters": screened_out,
        "krippendorff_alpha": round(alpha_k, 4) if np.isfinite(alpha_k) else None,
        "systems": summary,
        "pairwise": pmatrix,
    }


def format_listening_markdown(result: Dict[str, Any]) -> str:
    lines = [
        f"# Blind Listening Study Analysis (`{result['mode'].upper()}`, metric: `{result['metric_field']}`)\n",
        f"- **Raters:** {result['n_raters_retained']} retained / {result['n_raters_total']} total"
        + (f" (screened out: {', '.join(result['screened_out_raters'])})" if result["screened_out_raters"] else ""),
        f"- **Inter-rater reliability (Krippendorff's $\\alpha$):** {result['krippendorff_alpha'] if result['krippendorff_alpha'] is not None else '—'}\n",
        "| System | Ratings ($n$) | Mean (95% CI) ↑ | Trial-Clustered ± | Beats ↑ | Loses ↓ | Undet. |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in result["systems"]:
        hw = max(s["ci95_hi"] - s["mean"], s["mean"] - s["ci95_lo"])
        chw = f"± {s['trial_clustered_ci95_hw']:.2f}" if s["trial_clustered_ci95_hw"] is not None else "—"
        lines.append(
            f"| **{s['system']}** | {s['n_ratings']} | {s['mean']:.2f} ± {hw:.2f} | {chw} | {s['beats']} | {s['loses']} | {s['undetermined']} |"
        )
    return "\n".join(lines) + "\n"


def main_build(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Build a double-blind HTML5 MUSHRA or MOS/SMOS listening test.")
    ap.add_argument("--manifest", required=True, help="Path to trials JSON manifest.")
    ap.add_argument("--out-dir", required=True, help="Output directory for index.html, audio/, and blinding_key.json.")
    ap.add_argument("--mode", choices=("mushra", "mos"), default="mushra")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-hidden-ref", action="store_true")
    ap.add_argument("--no-anchor", action="store_true")
    ap.add_argument("--lufs", type=float, default=-20.0, help="Target loudness in LUFS (set <= -90 to disable).")
    args = ap.parse_args(argv)

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    res = build_listening_test(
        manifest=manifest,
        out_dir=args.out_dir,
        mode=args.mode,
        seed=args.seed,
        include_hidden_ref=not args.no_hidden_ref,
        include_anchor=not args.no_anchor,
        loudness_norm_lufs=None if args.lufs <= -90.0 else args.lufs,
    )
    print(f"[vc-bench-listen] Built blind study ({res['study_id']}) -> {res['html']}")
    print(f"[vc-bench-listen] Keep private blinding key separate -> {res['blinding_key']}")


def main_analyze(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Unblind and statistically analyze listening-test JSON ratings.")
    ap.add_argument("--key", required=True, help="Path to private blinding_key.json.")
    ap.add_argument("--ratings", nargs="+", required=True, help="One or more rater JSON files.")
    ap.add_argument("--metric", default=None, help="Rating field (default: naturalness for MUSHRA, mos for MOS).")
    ap.add_argument("--screen-ref-min", type=float, default=80.0, help="ITU-R BS.1534 hidden-ref screening floor.")
    ap.add_argument("--out-json", default="", help="Optional path to write full statistical JSON.")
    ap.add_argument("--out-md", default="", help="Optional path to write Markdown summary.")
    args = ap.parse_args(argv)

    result = analyze_listening_results(
        blinding_key_path=args.key,
        rater_json_paths=args.ratings,
        metric_field=args.metric,
        screen_hidden_ref_min=args.screen_ref_min,
    )
    md = format_listening_markdown(result)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    print(md)
