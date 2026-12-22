"""Multi-corpus dataset loader and deterministic acoustic degradation suite for VC benchmarking."""

import glob
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, fftconvolve, sosfiltfilt

BENCH_SR = 48000

ALL_CONDITIONS = (
    "clean",
    "noisy_snr15",
    "reverb_room",
    "mic_bandlimit",
    "quiet_m12db",
)

DEFAULT_CORPORA_ORDER = (
    "unseen_vctk",
    "unseen_ears_speech",
    "unseen_ears_whisper",
    "unseen_ears_shout",
    "unseen_spanish",
    "unseen_uk",
    "unseen_gtsinger",
    "unseen_m4singer",
    "unseen_vocalset",
)


@dataclass
class BenchmarkClip:
    clip_id: str
    corpus: str
    speaker: str
    path: str
    duration: float
    style: str = ""
    lang: str = "en"


def _seed_from_id(clip_id: str, salt: str) -> int:
    h = hashlib.md5(f"{clip_id}:{salt}".encode("utf-8")).hexdigest()[:8]
    return int(h, 16)


def load_audio_48k(path: str, sr_out: int = BENCH_SR) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != sr_out:
        wav = soxr.resample(wav, sr, sr_out, quality="HQ").astype(np.float32)
    return wav.astype(np.float32)


def make_pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / BENCH_SR)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    pink /= float(np.sqrt(np.mean(pink * pink) + 1e-12))
    return pink


def make_synthetic_rir(sr: int = BENCH_SR, rt60: float = 0.35, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    rng = rng or np.random.default_rng(1234)
    n = int(round(sr * rt60))
    t = np.arange(n, dtype=np.float32) / float(sr)
    decay = np.exp(-6.907755 * t / rt60).astype(np.float32)
    rir = rng.standard_normal(n).astype(np.float32) * decay
    rir[0] = 1.0
    sos = butter(2, 6000.0, btype="lowpass", fs=sr, output="sos")
    rir[1:] = sosfiltfilt(sos, rir[1:]).astype(np.float32) * 0.22
    rir /= float(np.sqrt(np.sum(rir * rir) + 1e-12))
    return rir


def apply_condition(wav: np.ndarray, condition: str, clip_id: str = "clip", sr: int = BENCH_SR) -> np.ndarray:
    """Apply a deterministic acoustic condition to a 48 kHz mono waveform."""
    w = wav.astype(np.float32).copy()
    if condition == "clean":
        return w
    rng = np.random.default_rng(_seed_from_id(clip_id, condition))
    if condition == "noisy_snr15":
        rms_sig = float(np.sqrt(np.mean(w * w) + 1e-12))
        noise = make_pink_noise(len(w), rng)
        out = w + noise * (rms_sig * (10.0 ** (-15.0 / 20.0)))
        return np.clip(out, -0.99, 0.99).astype(np.float32)
    if condition == "reverb_room":
        rir = make_synthetic_rir(sr=sr, rt60=0.35, rng=rng)
        out = fftconvolve(w, rir, mode="full")[: len(w)].astype(np.float32)
        rms_in = float(np.sqrt(np.mean(w * w) + 1e-12))
        rms_out = float(np.sqrt(np.mean(out * out) + 1e-12))
        out *= rms_in / max(rms_out, 1e-6)
        return np.clip(out, -0.99, 0.99).astype(np.float32)
    if condition == "mic_bandlimit":
        sos = butter(4, [250.0, 7500.0], btype="bandpass", fs=sr, output="sos")
        return np.clip(sosfiltfilt(sos, w), -0.99, 0.99).astype(np.float32)
    if condition == "quiet_m12db":
        return (w * float(10.0 ** (-12.0 / 20.0))).astype(np.float32)
    raise ValueError(f"Unknown acoustic condition: {condition}")


def make_silence_stress(duration_sec: float = 2.0, sr: int = BENCH_SR) -> np.ndarray:
    return np.zeros(int(round(duration_sec * sr)), dtype=np.float32)


def make_log_sweep_stress(duration_sec: float = 3.0, f0: float = 80.0, f1: float = 16000.0, sr: int = BENCH_SR) -> np.ndarray:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    k = (f1 / f0) ** (1.0 / duration_sec)
    phase = 2.0 * np.pi * f0 * (k ** t - 1.0) / np.log(k)
    return (0.5 * np.sin(phase)).astype(np.float32)


def make_pauses_stress(cycles: int = 4, voiced_sec: float = 0.4, silence_sec: float = 0.4, sr: int = BENCH_SR) -> np.ndarray:
    """Alternating voiced harmonic bursts and pure digital silence to test inter-phrase leakage/ringing."""
    n_v = int(round(voiced_sec * sr))
    n_s = int(round(silence_sec * sr))
    t = np.arange(n_v, dtype=np.float64) / float(sr)
    fade = min(int(0.015 * sr), n_v // 4)
    env = np.ones(n_v, dtype=np.float64)
    if fade > 0:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade))
        env[:fade] = ramp
        env[-fade:] = ramp[::-1]
    parts = []
    f0s = (165.0, 220.0, 293.66, 196.0)
    for idx in range(cycles):
        f0 = f0s[idx % len(f0s)]
        burst = (
            0.35 * np.sin(2.0 * np.pi * f0 * t)
            + 0.20 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
            + 0.10 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
            + 0.05 * np.sin(2.0 * np.pi * 4.0 * f0 * t)
        ) * env
        parts.append(burst.astype(np.float32))
        parts.append(np.zeros(n_s, dtype=np.float32))
    return np.concatenate(parts, axis=0)


def make_pink_noise_stress(duration_sec: float = 2.0, level_dbfs: float = -20.0, sr: int = BENCH_SR) -> np.ndarray:
    """Deterministic broadband pink noise probe to test spurious voicing / hallucinated formants."""
    n = int(round(duration_sec * sr))
    rng = np.random.default_rng(202612)
    pink = make_pink_noise(n, rng)
    gain = float(10.0 ** (level_dbfs / 20.0))
    return np.clip(pink * gain, -0.99, 0.99).astype(np.float32)


def make_clicks_stress(duration_sec: float = 2.0, n_clicks: int = 4, sr: int = BENCH_SR) -> np.ndarray:
    """Short windowed impulse clicks to measure transient preservation vs temporal ringing."""
    n = int(round(duration_sec * sr))
    wav = np.zeros(n, dtype=np.float32)
    sigma = max(1.0, 0.0005 * sr)
    half = int(4 * sigma)
    k = np.arange(-half, half + 1, dtype=np.float64)
    pulse = (0.8 * np.exp(-0.5 * (k / sigma) ** 2) * np.cos(2.0 * np.pi * 1000.0 * k / sr)).astype(np.float32)
    for i in range(n_clicks):
        center = int(round((i + 0.5) * n / n_clicks))
        lo = max(0, center - half)
        hi = min(n, center + half + 1)
        wav[lo:hi] += pulse[lo - (center - half) : hi - (center - half)]
    return np.clip(wav, -0.99, 0.99).astype(np.float32)


def make_synthetic_benchmark_suite(out_dir: str, clips_per_corpus: int = 3) -> Tuple[List[BenchmarkClip], Dict[str, str]]:
    os.makedirs(out_dir, exist_ok=True)
    clips: List[BenchmarkClip] = []
    targets: Dict[str, str] = {}
    t = np.arange(int(2.0 * BENCH_SR), dtype=np.float32) / float(BENCH_SR)

    for spk_idx, f0_base in enumerate((120.0, 210.0)):
        spk = f"synth_tgt_{spk_idx}"
        sig = (
            0.35 * np.sin(2 * np.pi * f0_base * t)
            + 0.18 * np.sin(2 * np.pi * 2 * f0_base * t)
            + 0.09 * np.sin(2 * np.pi * 3 * f0_base * t)
        ).astype(np.float32)
        p = os.path.join(out_dir, f"{spk}.wav")
        sf.write(p, sig, BENCH_SR)
        targets[spk] = p

    for corpus, f_lo, f_hi in (("synth_speech", 110.0, 175.0), ("synth_singing", 220.0, 440.0)):
        for i in range(clips_per_corpus):
            f_inst = f_lo + (f_hi - f_lo) * (0.5 + 0.5 * np.sin(2 * np.pi * (0.7 + 0.2 * i) * t))
            phase = 2 * np.pi * np.cumsum(f_inst) / float(BENCH_SR)
            env = (0.5 - 0.5 * np.cos(2 * np.pi * t / 2.0)) ** 0.5
            wav = (env * (0.4 * np.sin(phase) + 0.2 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase))).astype(np.float32)
            cid = f"{corpus}_{i:02d}"
            p = os.path.join(out_dir, f"{cid}.wav")
            sf.write(p, wav, BENCH_SR)
            clips.append(BenchmarkClip(clip_id=cid, corpus=corpus, speaker=f"{corpus}_spk{i}", path=p, duration=2.0))
    return clips, targets


def load_corpora_from_folder(root_dir: str, clips_per_corpus: int = 8) -> List[BenchmarkClip]:
    """Load clips organized as `<root_dir>/<corpus_name>/*.{wav,flac,ogg}`."""
    out: List[BenchmarkClip] = []
    for entry in sorted(os.listdir(root_dir)):
        cdir = os.path.join(root_dir, entry)
        if not os.path.isdir(cdir):
            continue
        files = sorted(
            p for ext in ("*.flac", "*.wav", "*.ogg")
            for p in glob.glob(os.path.join(cdir, "**", ext), recursive=True)
        )[:clips_per_corpus]
        for p in files:
            info = sf.info(p)
            cid = os.path.splitext(os.path.basename(p))[0]
            spk = os.path.basename(os.path.dirname(p))
            out.append(BenchmarkClip(clip_id=f"{entry}_{cid}", corpus=entry, speaker=spk, path=p, duration=float(info.duration)))
    return out


def load_unseen_corpora_from_manifest(
    manifest_path: str,
    clips_per_corpus: int = 8,
    min_sec: float = 2.5,
    max_sec: float = 9.5,
    corpora: Optional[List[str]] = None,
) -> List[BenchmarkClip]:
    with open(manifest_path, encoding="utf-8") as f:
        m = json.load(f)

    wanted = set(corpora) if corpora else set(DEFAULT_CORPORA_ORDER)
    out: List[BenchmarkClip] = []

    def _pick(items, corpus_name, pred=None):
        if corpus_name not in wanted:
            return
        valid = [
            it for it in items
            if min_sec <= float(it.get("duration", 0.0)) <= max_sec
            and os.path.exists(it["path"])
            and (pred is None or pred(it))
        ]
        by_spk: Dict[str, List[dict]] = {}
        for it in sorted(valid, key=lambda x: x["id"]):
            by_spk.setdefault(it["speaker"], []).append(it)
        spks = sorted(by_spk.keys())
        picked = []
        idx = 0
        while len(picked) < clips_per_corpus and spks:
            progressed = False
            for s in spks:
                if idx < len(by_spk[s]):
                    picked.append(by_spk[s][idx])
                    progressed = True
                    if len(picked) >= clips_per_corpus:
                        break
            if not progressed:
                break
            idx += 1
        for it in picked:
            out.append(
                BenchmarkClip(
                    clip_id=it["id"],
                    corpus=corpus_name,
                    speaker=it["speaker"],
                    path=it["path"],
                    duration=float(it["duration"]),
                    style=str(it.get("style", "")),
                    lang=str(it.get("lang", "")),
                )
            )

    _pick(m.get("unseen_vctk", []), "unseen_vctk")
    ears = m.get("unseen_ears", [])
    _pick(ears, "unseen_ears_whisper", lambda x: "whisper" in (x.get("style", "") + x["id"]).lower())
    _pick(ears, "unseen_ears_shout", lambda x: any(k in (x.get("style", "") + x["id"]).lower() for k in ("yell", "shout", "loud", "anger", "angry")))
    _pick(ears, "unseen_ears_speech", lambda x: not any(k in (x.get("style", "") + x["id"]).lower() for k in ("whisper", "yell", "shout", "loud")))
    _pick(m.get("unseen_spanish", []), "unseen_spanish")
    _pick(m.get("unseen_uk", []), "unseen_uk")
    _pick(m.get("unseen_gtsinger", []), "unseen_gtsinger")
    _pick(m.get("unseen_m4singer", []), "unseen_m4singer")
    _pick(m.get("unseen_vocalset", []), "unseen_vocalset")
    return out
