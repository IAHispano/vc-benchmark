"""Unit tests for the double-blind MUSHRA / MOS listening test suite."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from vc_benchmark.listening_test import (
    ANCHOR_3500_KEY,
    HIDDEN_REF_KEY,
    LISTEN_SR,
    analyze_listening_results,
    build_listening_test,
    format_listening_markdown,
    krippendorff_alpha_interval,
    make_lowpass_anchor,
)


def _tone(freq: float, sec: float = 0.6, sr: int = LISTEN_SR) -> np.ndarray:
    t = np.arange(int(round(sec * sr)), dtype=np.float64) / sr
    sig = 0.25 * np.sin(2.0 * np.pi * freq * t) + 0.12 * np.sin(2.0 * np.pi * 6000.0 * t)
    return sig.astype(np.float32)


def test_lowpass_anchor_attenuates_high_frequencies():
    wav = _tone(220.0)
    anc = make_lowpass_anchor(wav, LISTEN_SR, cutoff_hz=3500.0)
    spec_in = np.abs(np.fft.rfft(wav))
    spec_an = np.abs(np.fft.rfft(anc))
    freqs = np.fft.rfftfreq(len(wav), d=1.0 / LISTEN_SR)
    hi = (freqs > 5500.0) & (freqs < 6500.0)
    assert float(np.max(spec_an[hi])) < 0.05 * float(np.max(spec_in[hi]))


def test_build_and_analyze_mushra_double_blind_with_screening(tmp_path: Path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    manifest = {"title": "Test Blind MUSHRA", "trials": []}
    for i in range(6):
        s_wav = src_dir / f"src_{i}.wav"
        a_wav = src_dir / f"sysA_{i}.wav"
        b_wav = src_dir / f"sysB_{i}.wav"
        sf.write(s_wav, _tone(200.0 + 20.0 * i), LISTEN_SR)
        sf.write(a_wav, _tone(205.0 + 20.0 * i), LISTEN_SR)
        sf.write(b_wav, _tone(215.0 + 20.0 * i), LISTEN_SR)
        manifest["trials"].append({
            "trial_id": f"trial_{i:02d}",
            "label": f"Clip {i + 1}",
            "domain": "singing",
            "source_wav": str(s_wav),
            "systems": {"SystemAlpha": str(a_wav), "SystemBeta": str(b_wav)},
        })

    out_dir = tmp_path / "study"
    built = build_listening_test(manifest, str(out_dir), mode="mushra", seed=42)
    html_text = Path(built["html"]).read_text(encoding="utf-8")
    # Blinding guarantee: real model names must never leak into public HTML
    assert "SystemAlpha" not in html_text
    assert "SystemBeta" not in html_text
    assert HIDDEN_REF_KEY not in html_text
    assert ANCHOR_3500_KEY not in html_text

    key = json.loads(Path(built["blinding_key"]).read_text(encoding="utf-8"))
    bmap = key["blinding_map"]

    # Create 4 reliable raters + 1 unreliable rater failing hidden-reference check
    rater_paths = []
    score_truth = {HIDDEN_REF_KEY: 96, "SystemAlpha": 82, "SystemBeta": 64, ANCHOR_3500_KEY: 22}
    for r_i in range(4):
        ratings = {}
        for tid, cmap in bmap.items():
            ratings[tid] = {
                code: {"naturalness": min(100, max(0, score_truth[sname] + (r_i - 1) * 2))}
                for code, sname in cmap.items()
            }
        rp = tmp_path / f"rater_{r_i}.json"
        rp.write_text(json.dumps({"rater_id": f"good_{r_i}", "ratings": ratings}), encoding="utf-8")
        rater_paths.append(str(rp))

    # Bad rater scores hidden ref at 40 across all trials
    bad_ratings = {
        tid: {code: {"naturalness": 40} for code in cmap}
        for tid, cmap in bmap.items()
    }
    bad_p = tmp_path / "rater_bad.json"
    bad_p.write_text(json.dumps({"rater_id": "bad_rater", "ratings": bad_ratings}), encoding="utf-8")
    rater_paths.append(str(bad_p))

    res = analyze_listening_results(built["blinding_key"], rater_paths, screen_hidden_ref_min=80.0)
    assert res["n_raters_total"] == 5
    assert res["n_raters_retained"] == 4
    assert res["screened_out_raters"] == ["bad_rater"]
    assert res["krippendorff_alpha"] is not None and res["krippendorff_alpha"] > 0.95
    order = [s["system"] for s in res["systems"]]
    assert order == [HIDDEN_REF_KEY, "SystemAlpha", "SystemBeta", ANCHOR_3500_KEY]
    # Verify rank-biserial effect sizes present in pairwise matrix
    assert all("effect_size_rb" in p for p in res["pairwise"]["pairs"])
    md = format_listening_markdown(res)
    assert "SystemAlpha" in md and "Krippendorff" in md


def test_krippendorff_alpha_agreement_bounds():
    perfect = np.array([[10, 50, 90], [10, 50, 90], [10, 50, 90]], dtype=np.float64)
    assert abs(krippendorff_alpha_interval(perfect) - 1.0) < 1e-9
