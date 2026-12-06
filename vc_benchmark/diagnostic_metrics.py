"""Metrics for targeted VC probes, scored on the original timeline."""

from __future__ import annotations

import numpy as np
from scipy import signal

from vc_benchmark.corpora import BENCH_SR
from vc_benchmark.metrics import hf_bandwidth_ratio_db, silence_floor_dbfs

HOP = BENCH_SR // 100
HIGH_F0_HZ = 700


def frame_db(wav):
    """10 ms RMS on a fixed grid, with sample zero at the first frame start."""
    n = len(wav) // HOP
    frames = wav[: n * HOP].astype(np.float64).reshape(n, HOP)
    return 10 * np.log10(np.maximum(np.mean(frames**2, axis=1), 1e-20))


def pitch_track(wav, n_frames, floor=50):
    """Use Praat independently of the converter's pitch extractor."""
    import parselmouth

    track = np.zeros(n_frames, dtype=np.float64)
    if len(wav) < 3 * BENCH_SR / floor or np.max(np.abs(wav), initial=0) < 1e-6:
        return track
    pitch = parselmouth.Sound(wav, BENCH_SR).to_pitch_ac(
        time_step=0.01, pitch_floor=floor, pitch_ceiling=2100,
    )
    grid = (np.arange(n_frames) + 0.5) * 0.01
    times = pitch.xs()
    if not len(times):
        return track
    right = np.searchsorted(times, grid).clip(0, len(times) - 1)
    left = (right - 1).clip(0)
    position = np.where(np.abs(times[left] - grid) < np.abs(times[right] - grid), left, right)
    valid = np.abs(times[position] - grid) <= 0.0051
    track[valid] = pitch.selected_array["frequency"][position[valid]]
    return track


def pitch_metrics(ref_pitch, out_pitch, shift_semitones=0, *, valid_reference=True):
    """Score omissions as misses, including a missing end of the output."""
    ref_voiced = ref_pitch > 0
    out_voiced = out_pitch > 0
    both = ref_voiced & out_voiced
    cents = np.full(len(ref_pitch), np.nan)
    cents[both] = 1200 * np.log2(out_pitch[both] / ref_pitch[both]) - 100 * shift_semitones
    hits = np.abs(cents) <= 50
    high = ref_voiced & (ref_pitch >= HIGH_F0_HZ)

    def rate(flags, population):
        n = int(np.count_nonzero(population))
        return 100 * int(np.count_nonzero(flags & population)) / n if n else None

    abs_cents = np.abs(cents[both])
    return {
        "source_voiced_frames": int(ref_voiced.sum()),
        "high_pitch_frames": int(high.sum()),
        "pitch_accuracy_50c_pct": rate(hits, ref_voiced),
        "high_pitch_accuracy_50c_pct": rate(hits, high),
        "voicing_recall_pct": rate(out_voiced, ref_voiced),
        "false_voicing_pct": rate(out_voiced, ~ref_voiced) if valid_reference else None,
        "octave_down_pct": rate(np.abs(cents + 1200) <= 150, ref_voiced),
        "octave_up_pct": rate(np.abs(cents - 1200) <= 150, ref_voiced),
        "pitch_median_abs_cents": float(np.median(abs_cents)) if abs_cents.size else None,
        "pitch_p95_abs_cents": float(np.percentile(abs_cents, 95)) if abs_cents.size else None,
        "source_f0_p95_hz": float(np.percentile(ref_pitch[ref_voiced], 95)) if ref_voiced.any() else None,
        "output_f0_p95_hz": float(np.percentile(out_pitch[out_voiced], 95)) if out_voiced.any() else None,
    }


def dynamics_metrics(source, output):
    levels = frame_db(source)
    raw_output = frame_db(output)
    measured = min(len(levels), len(raw_output))
    observed = np.arange(len(levels)) < measured
    out = np.full(len(levels), -200.0)
    out[:measured] = raw_output[:measured]
    if not len(levels) or np.max(levels) < -75:
        return {}
    active = levels >= max(-75, float(np.percentile(levels, 95)) - 32)
    usable = active & observed & (out > -85)
    if not active.any():
        return {}
    gain = float(np.median(out[usable] - levels[usable])) if usable.any() else 0
    normalized = out - gain
    gaps = active & (~observed | (normalized < levels - 24) | (out < -85))
    edges = np.diff(np.r_[False, gaps, False].astype(np.int8))
    longest = np.max(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1), initial=0)
    src_envelope = np.maximum(levels, -80)
    out_envelope = np.maximum(out, -80)
    if np.ptp(src_envelope) > 0 and np.ptp(out_envelope) > 0:
        lags = signal.correlation_lags(len(out_envelope), len(src_envelope))
        corr = signal.correlate(out_envelope - out_envelope.mean(), src_envelope - src_envelope.mean())
        mask = np.abs(lags) <= 25
        lag = int(lags[mask][np.argmax(corr[mask])]) * 10
    else:
        lag = None
    return {
        "envelope_lag_ms": lag,
        "active_output_gain_db": gain if usable.any() else None,
        "active_level_mae_db": float(np.mean(np.abs(normalized[active] - levels[active]))),
        "active_dropout_pct": 100 * int(gaps.sum()) / int(active.sum()),
        "longest_dropout_ms": int(longest) * 10,
        "duration_delta_ms": 1000 * (len(output) - len(source)) / BENCH_SR,
    }


def silence_metrics(output, intervals):
    """Measure only declared intervals that the converter actually returned."""
    chunks = [output[round(start * BENCH_SR):round(end * BENCH_SR)] for start, end in intervals]
    expected = sum(round(end * BENCH_SR) - round(start * BENCH_SR) for start, end in intervals)
    if not expected:
        return {}
    covered = sum(len(chunk) for chunk in chunks)
    if covered < expected:
        return {"silence_coverage_pct": 100 * covered / expected}
    audio = np.concatenate(chunks)
    levels = np.concatenate([frame_db(chunk) for chunk in chunks])
    return {
        "silence_coverage_pct": 100.0,
        "silence_rms_dbfs": silence_floor_dbfs(audio),
        "silence_p95_frame_dbfs": float(np.percentile(levels, 95)) if len(levels) else None,
        "silence_peak_dbfs": float(20 * np.log10(max(1e-12, np.max(np.abs(audio))))),
    }


def spectral_metrics(source, output, ref_f0, shift_semitones=0):
    observed = min(len(ref_f0), len(output) // HOP)
    high = np.flatnonzero(ref_f0[:observed] >= HIGH_F0_HZ)
    result = {
        "source_hf_ratio_db": hf_bandwidth_ratio_db(source, BENCH_SR) if np.max(np.abs(source), initial=0) >= 1e-6 else None,
        "output_hf_ratio_db": hf_bandwidth_ratio_db(output, BENCH_SR) if np.max(np.abs(output), initial=0) >= 1e-6 else None,
        "clipped_pct": float(100 * np.mean(np.abs(output) >= 0.999)) if len(output) else None,
    }
    if high.size and len(output) >= 2048:
        frequencies, times, z = signal.stft(output, BENCH_SR, nperseg=2048, noverlap=1568, nfft=4096)
        grid = (high + 0.5) * 0.01
        indices = np.searchsorted(times, grid).clip(0, len(times) - 1)
        previous = (indices - 1).clip(0)
        indices = np.where(np.abs(times[previous] - grid) < np.abs(times[indices] - grid), previous, indices)
        pwr = np.abs(z[:, indices]) ** 2
        f0 = ref_f0[high] * 2 ** (shift_semitones / 12)
        low = (frequencies[:, None] >= 40) & (frequencies[:, None] < f0[None, :] * 0.75)
        audible = (frequencies >= 40) & (frequencies <= 8000)
        total = pwr[audible].sum(axis=0)
        valid = total >= 1e-10
        if valid.any():
            ratios = 10 * np.log10((np.sum(pwr * low, axis=0)[valid] + 1e-12) / total[valid])
            result["high_pitch_subharmonic_ratio_db"] = float(np.median(ratios))
    return result
