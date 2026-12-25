"""Tests for the unified, reproducible `vc-bench-eval` evaluation pipeline."""

import json
from pathlib import Path

from vc_benchmark.pipeline import (
    discover_checkpoints,
    import_legacy_results,
    main as pipeline_main,
)


def test_discover_checkpoints_natural_step_order_and_streaming(tmp_path: Path):
    for name in (
        "hsvc_base_48k_v4_rc1_100k.pth",
        "hsvc_base_48k_v4_rc1_20k.pth",
        "hsvc_base_48k_v4_rc1_10k.pth",
        "unrelated.bin",
    ):
        (tmp_path / name).write_bytes(b"stub")

    models = discover_checkpoints(
        checkpoint_dir=str(tmp_path),
        pattern="hsvc_base_48k_v4_rc1_*k.pth",
        kind="hsvc",
        name_template="HSVC-Base-48k v4 RC.1 ({tag})",
        targets=["spk_a", "spk_b"],
        include_streaming=True,
        chunk_frames=8,
    )
    names = [m["name"] for m in models]
    assert names == [
        "HSVC-Base-48k v4 RC.1 (10k)",
        "HSVC-Base-48k v4 RC.1 (10k) Stream 80ms",
        "HSVC-Base-48k v4 RC.1 (20k)",
        "HSVC-Base-48k v4 RC.1 (20k) Stream 80ms",
        "HSVC-Base-48k v4 RC.1 (100k)",
        "HSVC-Base-48k v4 RC.1 (100k) Stream 80ms",
    ]
    assert models[0].get("streaming") is None
    assert models[1]["streaming"] is True
    assert models[1]["chunk_frames"] == 8
    assert models[0]["targets"] == ["spk_a", "spk_b"]


def test_import_legacy_results_is_idempotent(tmp_path: Path):
    legacy = tmp_path / "legacy"
    out = tmp_path / "unified"
    legacy.mkdir()

    row = {
        "model": "HSVC-Base-48k v1 (100k)",
        "clip_id": "clip_0",
        "corpus": "unseen_vctk",
        "source_speaker": "p225",
        "target_speaker": "exp_ex01",
        "condition": "clean",
        "duration_s": 3.0,
        "infer_s": 0.04,
        "vc_score": 71.2,
        "contentvec_sim": 0.85,
        "pitch_f1_50c": 0.81,
        "f0_cents_med": 12.1,
        "rms_corr": 0.91,
        "sv_target": 0.84,
        "sv_shift": 0.11,
    }
    (legacy / "HSVC-Base-48k_v1__100k_.jsonl").write_text(json.dumps(row) + "\n")
    (legacy / "HSVC-Base-48k_v1__100k_.stress.json").write_text(
        json.dumps(
            {
                "model": "HSVC-Base-48k v1 (100k)",
                "silence_floor_dbfs": -240.0,
                "sweep_comb_200hz_db": 0.88,
                "sweep_hf_ratio_db": -12.3,
            }
        )
    )
    (legacy / "speed.json").write_text(
        json.dumps(
            {
                "HSVC-Base-48k v1 (100k)": {
                    "params_m": 19.57,
                    "fp16_mb": 39.1,
                    "offline_x_rt_median": 84.5,
                    "offline_x_rt_mad": 0.2,
                    "stream_chunk_ms": 80,
                    "stream_p50_ms": 9.8,
                    "stream_p95_ms": 10.2,
                    "stream_max_ms": 10.4,
                    "peak_vram_mb": 1670.2,
                }
            }
        )
    )

    first = import_legacy_results(str(legacy), str(out))
    assert first == {"accuracy_rows": 1, "stress_models": 1, "speed_models": 1}

    second = import_legacy_results(str(legacy), str(out))
    assert second == {"accuracy_rows": 0, "stress_models": 0, "speed_models": 0}

    speed = json.loads((out / "speed_results.json").read_text())
    m = speed["models"]["HSVC-Base-48k v1 (100k)"]
    assert m["offline_xrt_med"] == 84.5
    assert m["streaming"]["p50_ms"] == 9.8
    assert m["meta"]["params_m"] == 19.57


def test_pipeline_synthetic_showdown_and_resume(tmp_path: Path):
    res_dir = tmp_path / "showdown"
    md_out = res_dir / "BENCHMARK.md"

    args = [
        "--synthetic",
        "--device", "cpu",
        "--clips-per-corpus", "2",
        "--no-contentvec",
        "--no-rmvpe",
        "--no-wavlm-sv",
        "--rounds", "1",
        "--duration-sec", "1.0",
        "--threads", "1",
        "--results-dir", str(res_dir),
        "--output", str(md_out),
    ]
    pipeline_main(args)

    assert md_out.is_file()
    assert (res_dir / "accuracy_results.jsonl").is_file()
    assert (res_dir / "stress_results.json").is_file()
    assert (res_dir / "speed_results.json").is_file()
    meta = json.loads((res_dir / "run_metadata.json").read_text())
    assert meta["mode"] == "showdown"
    assert len(meta["config_sha256"]) == 64
    assert "Passthrough (Oracle)" in meta["models"]

    # Re-running with resume must not duplicate accuracy rows or fail
    before_lines = len((res_dir / "accuracy_results.jsonl").read_text().splitlines())
    pipeline_main(args)
    after_lines = len((res_dir / "accuracy_results.jsonl").read_text().splitlines())
    assert after_lines == before_lines


def test_pipeline_diagnostics_auto_routing(tmp_path: Path):
    import pytest

    pytest.importorskip("parselmouth")
    pytest.importorskip("matplotlib")
    res_dir = tmp_path / "diag"
    cfg = Path(__file__).resolve().parent.parent / "configs/diagnostics_smoke.json"
    pipeline_main(
        [
            "--config", str(cfg),
            "--device", "cpu",
            "--no-contentvec",
            "--no-wavlm-sv",
            "--results-dir", str(res_dir),
        ]
    )
    assert (res_dir / "index.html").is_file()
    meta = json.loads((res_dir / "run_metadata.json").read_text())
    assert meta["mode"] == "diagnostics"
