"""CPU-only unit and end-to-end tests for vc-benchmark (zero GPU usage)."""

import os
import sys
import tempfile

import numpy as np
import soundfile as sf

from vc_benchmark.corpora import (
    ALL_CONDITIONS,
    BENCH_SR,
    apply_condition,
    load_corpora_from_folder,
    make_clicks_stress,
    make_log_sweep_stress,
    make_pauses_stress,
    make_pink_noise_stress,
    make_silence_stress,
    make_synthetic_benchmark_suite,
)
from vc_benchmark.metrics import (
    band_energy_ratio_db,
    click_crest_delta_db,
    comb_200hz_prominence_db,
    composite_vc_score,
    composite_vc_score_nof0,
    hf_bandwidth_ratio_db,
    integrated_lufs,
    pauses_leak_dbfs,
    pitch_f1_and_cents,
    rms_dynamics_corr,
    silence_floor_dbfs,
)
from vc_benchmark.report import generate_report
from vc_benchmark.run import run_benchmark
from vc_benchmark.runners import CLIRunner
from vc_benchmark.speed import run_speed_benchmark
from vc_benchmark.stats import bootstrap_ci, clustered_bootstrap_ci, pairwise_matrix, pairwise_significance, rank_biserial_r, rank_correlation


def test_conditions_deterministic():
    w = make_log_sweep_stress(1.0, sr=BENCH_SR)
    for cond in ALL_CONDITIONS:
        a = apply_condition(w, cond, clip_id="clip_01", sr=BENCH_SR)
        b = apply_condition(w, cond, clip_id="clip_01", sr=BENCH_SR)
        assert a.shape == w.shape and np.allclose(a, b, atol=1e-6)
        assert np.isfinite(a).all()


def test_acoustic_metrics():
    sil = make_silence_stress(1.0, sr=BENCH_SR)
    assert silence_floor_dbfs(sil) <= -110.0

    swp = make_log_sweep_stress(2.0, sr=BENCH_SR)
    assert rms_dynamics_corr(swp, swp, sr=BENCH_SR) > 0.99
    assert abs(comb_200hz_prominence_db(swp, sr=BENCH_SR)) < 3.0
    assert np.isfinite(hf_bandwidth_ratio_db(swp, sr=BENCH_SR))

    f0_ref = np.array([0.0, 220.0, 220.0, 440.0, 440.0], dtype=np.float32)
    f0_est = np.array([0.0, 221.0, 219.0, 441.0, 439.0], dtype=np.float32)
    pm = pitch_f1_and_cents(f0_ref, f0_est)
    assert pm["pitch_f1_50c"] == 1.0 and pm["f0_cents_med"] < 10.0
    assert pm["octave_err_pct"] == 0.0 and pm["vuv_miss_pct"] == 0.0

    # Test register-invariant intonation contour metrics (octave shift preserves melody)
    f0_mel = np.array([150.0, 180.0, 210.0, 240.0, 200.0, 170.0], dtype=np.float32)
    f0_shifted = f0_mel * 2.0  # pure +12 st register shift
    pm_shift = pitch_f1_and_cents(f0_mel, f0_shifted)
    assert pm_shift["f0_cents_mean_shifted"] < 1e-3
    assert pm_shift["f0_corr_znorm"] > 0.999

    # Test octave error detection & vuv miss
    f0_oct = np.array([0.0, 440.0, 220.0, 0.0, 440.0], dtype=np.float32)
    pm_oct = pitch_f1_and_cents(f0_ref, f0_oct)
    assert abs(pm_oct["octave_err_pct"] - 100.0 / 3.0) < 1e-3
    assert abs(pm_oct["vuv_miss_pct"] - 25.0) < 1e-3

    # Test expanded forensic probes (pauses, pink noise, clicks, matched-band HF, LUFS)
    pauses = make_pauses_stress(sr=BENCH_SR)
    assert pauses_leak_dbfs(pauses, sr=BENCH_SR) <= -120.0
    pink = make_pink_noise_stress(1.0, sr=BENCH_SR)
    assert -23.0 < silence_floor_dbfs(pink) < -17.0
    clicks = make_clicks_stress(1.0, sr=BENCH_SR)
    assert abs(click_crest_delta_db(clicks, clicks)) < 1e-6
    assert np.isfinite(band_energy_ratio_db(swp, sr=BENCH_SR, band_lo=8000.0, band_hi=16000.0))
    assert np.isfinite(integrated_lufs(swp, sr=BENCH_SR))

    score = composite_vc_score({"contentvec_sim": 0.95, "pitch_f1_50c": 0.98, "rms_corr": 0.97, "sv_target": 0.85})
    assert 80.0 < score <= 100.0
    score_nof0 = composite_vc_score_nof0({"contentvec_sim": 0.95, "pitch_f1_50c": 0.0, "rms_corr": 0.97, "sv_target": 0.85})
    assert 80.0 < score_nof0 <= 100.0


def test_stats():
    m, lo, hi = bootstrap_ci([80.0, 82.0, 84.0, 86.0, 88.0], n_resamples=500, seed=42)
    assert lo <= m <= hi and abs(m - 84.0) < 1e-6

    rng = np.random.default_rng(0)
    keys = [f"k{i}" for i in range(25)]
    scores = {
        "A_best": {k: float(90.0 + rng.normal(0, 1.0)) for k in keys},
        "B_mid": {k: float(78.0 + rng.normal(0, 1.0)) for k in keys},
        "C_low": {k: float(65.0 + rng.normal(0, 1.0)) for k in keys},
    }
    sig = pairwise_significance(scores, alpha=0.05)
    assert sig["A_best"]["beats"] == 2 and sig["A_best"]["loses"] == 0
    assert sig["C_low"]["loses"] == 2 and sig["C_low"]["beats"] == 0

    mat = pairwise_matrix(scores, alpha=0.05)
    assert mat["n_tests"] == 3 and all(p["significant"] for p in mat["pairs"])
    assert all(abs(p["effect_size_rb"]) > 0.9 for p in mat["pairs"])
    assert abs(rank_biserial_r(np.array([1.0, 2.0, 3.0, 4.0])) - 1.0) < 1e-9

    cm, clo, chi = clustered_bootstrap_ci({"c1": [70.0, 72.0], "c2": [80.0, 82.0], "c3": [90.0, 92.0]}, seed=42)
    assert clo <= cm <= chi and abs(cm - 81.0) < 1e-6

    rc = rank_correlation({"A": 90.0, "B": 80.0, "C": 70.0, "D": 60.0}, {"A": 95.0, "B": 82.0, "C": 68.0, "D": 50.0})
    assert rc["n"] == 4 and abs(rc["kendall_tau"] - 1.0) < 1e-6 and abs(rc["spearman_rho"] - 1.0) < 1e-6


def test_cli_runner_and_folder_loader():
    with tempfile.TemporaryDirectory() as td:
        cdir = os.path.join(td, "corpus_a")
        os.makedirs(cdir, exist_ok=True)
        wav = make_log_sweep_stress(1.0, sr=BENCH_SR)
        sf.write(os.path.join(cdir, "sample1.wav"), wav, BENCH_SR)

        clips = load_corpora_from_folder(td, clips_per_corpus=5)
        assert len(clips) == 1 and clips[0].corpus == "corpus_a"

        # Test CLIRunner using a portable python one-liner that scales waveform by 0.5
        cmd = (
            f"{sys.executable} -c "
            "\"import sys, soundfile as sf; w, sr = sf.read(sys.argv[1]); sf.write(sys.argv[2], w * 0.5, sr)\" "
            "{input} {output}"
        )
        runner = CLIRunner("CLI Half-Gain", {"kind": "cli", "cmd": cmd}, device="cpu")
        out = runner.convert(wav, sr=BENCH_SR)
        assert len(out) == len(wav)
        assert np.allclose(out, wav * 0.5, atol=1e-3)


def test_end_to_end_synthetic_pipeline():
    with tempfile.TemporaryDirectory() as td:
        synth_dir = os.path.join(td, "audio")
        res_dir = os.path.join(td, "results")
        clips, ref_paths = make_synthetic_benchmark_suite(synth_dir, clips_per_corpus=4)
        cmd = (
            f"{sys.executable} -c "
            "\"import sys, soundfile as sf; w, sr = sf.read(sys.argv[1]); sf.write(sys.argv[2], w, sr)\" "
            "{input} {output}"
        )
        cfg = {
            "conditions": ["clean", "noisy_snr15"],
            "models": [
                {"name": "Passthrough (Oracle)", "kind": "passthru", "targets": ["synth_tgt_0"]},
                {"name": "CLI Copy Model", "kind": "cli", "cmd": cmd, "params_m": 12.3, "fp16_mb": 24.6, "targets": ["synth_tgt_0"]},
                {"name": "Heavy Noise Baseline", "kind": "degraded_baseline", "noise_level": 0.12, "targets": ["synth_tgt_0"]},
            ],
        }
        run_benchmark(
            cfg=cfg,
            results_dir=res_dir,
            device="cpu",
            clips=clips,
            target_refs={},
            enable_contentvec=False,
            enable_rmvpe=False,
            enable_wavlm_sv=False,
            resume=False,
        )
        run_speed_benchmark(cfg=cfg, results_dir=res_dir, device="cpu", rounds=2, duration_sec=1.0, threads=1)
        md_path = os.path.join(td, "BENCHMARK.md")
        generate_report(res_dir, md_path)
        text = open(md_path, encoding="utf-8").read()
        assert "CLI Copy Model" in text and "Heavy Noise Baseline" in text
        assert "## 1. Overall Leaderboard" in text and "## 4. Acoustic Stress Probes" in text

        from vc_benchmark.html_report import generate_html

        html_path = generate_html(res_dir, os.path.join(res_dir, "index.html"))
        with open(html_path, encoding="utf-8") as file:
            html = file.read()
        assert "Paired matrix results" in html and "Streaming chunk p95" not in html
        assert "Peak VRAM" in html and "CLI Copy Model" in html


if __name__ == "__main__":
    test_conditions_deterministic()
    test_acoustic_metrics()
    test_stats()
    test_cli_runner_and_folder_loader()
    test_end_to_end_synthetic_pipeline()
    print("ALL vc-benchmark CPU TESTS PASSED!")
