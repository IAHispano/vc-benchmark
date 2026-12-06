"""Regression tests for diagnostic scoring and offline reports."""

import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pytest

from vc_benchmark.diagnostic_metrics import pitch_metrics, silence_metrics
from vc_benchmark.diagnostics import run_diagnostics, token_error
from vc_benchmark.html_report import generate_html


def test_missed_and_octave_shifted_high_notes_count_against_accuracy():
    ref = np.array([880, 880, 880, 220, 0])
    result = np.array([880, 440, 0, 220, 0])
    scores = pitch_metrics(ref, result)
    assert scores["high_pitch_frames"] == 3
    assert scores["high_pitch_accuracy_50c_pct"] == pytest.approx(100 / 3)
    assert scores["octave_down_pct"] == 25
    assert scores["voicing_recall_pct"] == 75
    assert silence_metrics(np.zeros(24_000), [[0, 1]]) == {"silence_coverage_pct": 50}
    assert token_error("¡Hola, mundo!", "Hola") == 50


def test_offline_bank_on_calibration_probes(tmp_path):
    pytest.importorskip("parselmouth")
    pytest.importorskip("matplotlib")
    manifest = Path(__file__).resolve().parents[1] / "configs" / "diagnostics_smoke.json"
    cfg = json.loads(manifest.read_text())
    out = tmp_path / "with spaces"
    assert run_diagnostics(cfg, manifest, out, "cpu", contentvec=False, wavlm=False) == 0
    data = json.loads((out / "diagnostics.json").read_text())
    ladder, silence = data["results"]
    assert ladder["models"][0]["metrics"]["high_pitch_accuracy_50c_pct"] == 100
    assert silence["models"][0]["metrics"]["silence_rms_dbfs"] < -110
    assert -36 < silence["models"][1]["metrics"]["silence_rms_dbfs"] < -32

    page = Path(generate_html(out, tmp_path / "index.html"))
    html = page.read_text()
    assert "Paired summary" in html
    assert "Waveforms, spectrograms and full metrics" in html
    assert "with%20spaces/" in html

    class Assets(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for attr, value in attrs:
                if attr in ("src", "href") and value and not value.startswith("#"):
                    assert (page.parent / unquote(value)).is_file()

    Assets().feed(html)


def test_failed_conversion_keeps_source_and_completion_state(tmp_path):
    pytest.importorskip("parselmouth")
    cfg = {
        "models": [{"id": "missing", "kind": "rendered", "outputs": {"silence": "absent.wav"}}],
        "cases": [{"id": "silence", "construct": "silence"}],
    }
    manifest = tmp_path / "config.json"
    manifest.write_text(json.dumps(cfg))
    assert run_diagnostics(cfg, manifest, tmp_path, "cpu", contentvec=False, wavlm=False) == 1
    data = json.loads((tmp_path / "diagnostics.json").read_text())
    case = data["results"][0]
    assert data["complete"] is True and data["failures"] == 1
    assert (tmp_path / case["input_audio"]).is_file()
    assert case["models"][0]["error"].startswith(("LibsndfileError", "FileNotFoundError"))
