"""Objective Voice-to-Voice Conversion evaluation metrics (standalone, zero Applio dependency required)."""

import os
from typing import Dict, Optional

import numpy as np
import soxr
import torch
import torch.nn.functional as F

from vc_benchmark.corpora import BENCH_SR


def compute_log_rms_10ms(wav: np.ndarray, sr: int = BENCH_SR) -> np.ndarray:
    hop = max(1, sr // 100)
    win = hop * 2
    n_frames = len(wav) // hop
    if n_frames <= 0:
        return np.zeros(1, dtype=np.float32)
    pad = hop // 2
    w_pad = np.pad(wav.astype(np.float32), (pad, pad + win), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(w_pad, win)[::hop][:n_frames]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    return (20.0 * np.log10(np.maximum(rms, 1e-6))).astype(np.float32)


def rms_dynamics_corr(src_wav: np.ndarray, out_wav: np.ndarray, sr: int = BENCH_SR) -> float:
    n = min(len(src_wav), len(out_wav))
    if n < sr // 10:
        return float("nan")
    ea = compute_log_rms_10ms(src_wav[:n], sr)
    eb = compute_log_rms_10ms(out_wav[:n], sr)
    m = min(len(ea), len(eb))
    ea, eb = ea[:m], eb[:m]
    if np.std(ea) < 1e-5 or np.std(eb) < 1e-5:
        return 0.0
    return float(np.corrcoef(ea, eb)[0, 1])


def silence_floor_dbfs(wav: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-24))
    return float(20.0 * np.log10(max(rms, 1e-12)))


def comb_200hz_prominence_db(wav: np.ndarray, sr: int = BENCH_SR) -> float:
    n = min(len(wav), sr * 4)
    if n < 4096:
        return 0.0
    w = wav[:n].astype(np.float64) * np.hanning(n)
    mag_db = 20.0 * np.log10(np.abs(np.fft.rfft(w)) + 1e-12)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    df = freqs[1] - freqs[0]
    proms = []
    for k in range(1, 20):
        fc = 200.0 * k
        idx = int(round(fc / df))
        if idx < 10 or idx + 10 >= len(mag_db):
            continue
        peak = float(np.max(mag_db[idx - 1 : idx + 2]))
        nb = float(np.median(np.concatenate([mag_db[idx - 8 : idx - 3], mag_db[idx + 4 : idx + 9]])))
        proms.append(peak - nb)
    return float(np.mean(proms)) if proms else 0.0


def hf_bandwidth_ratio_db(wav: np.ndarray, sr: int = BENCH_SR) -> float:
    if sr < 32000 or len(wav) < 2048:
        return float("nan")
    spec = np.abs(np.fft.rfft(wav.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(wav), d=1.0 / sr)
    low = float(np.mean(spec[(freqs >= 100.0) & (freqs < 8000.0)]) + 1e-20)
    high = float(np.mean(spec[(freqs >= 8000.0) & (freqs <= min(20000.0, sr * 0.48))]) + 1e-20)
    return float(10.0 * np.log10(high / low))


def band_energy_ratio_db(
    wav: np.ndarray,
    sr: int = BENCH_SR,
    band_lo: float = 8000.0,
    band_hi: float = 16000.0,
    ref_lo: float = 100.0,
    ref_hi: float = 4000.0,
) -> float:
    """Matched-band spectral energy ratio (dB) on canonical 48 kHz output without Nyquist clamping bias."""
    if sr < 2 * band_hi or len(wav) < 2048:
        return float("nan")
    spec = np.abs(np.fft.rfft(wav.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(wav), d=1.0 / sr)
    ref = float(np.mean(spec[(freqs >= ref_lo) & (freqs < ref_hi)]) + 1e-24)
    band = float(np.mean(spec[(freqs >= band_lo) & (freqs < band_hi)]) + 1e-24)
    return float(10.0 * np.log10(band / ref))


def integrated_lufs(wav: np.ndarray, sr: int = BENCH_SR) -> float:
    """ITU-R BS.1770-4 integrated loudness (LUFS) with pyloudnorm or lightweight K-weighted fallback."""
    x = np.asarray(wav, dtype=np.float64)
    if len(x) < max(16, int(0.4 * sr)):
        rms = float(np.sqrt(np.mean(x * x) + 1e-24))
        return float(-0.691 + 20.0 * np.log10(max(rms, 1e-12)))
    try:
        import pyloudnorm as pyln

        meter = pyln.Meter(int(sr))
        val = float(meter.integrated_loudness(x))
        if np.isfinite(val):
            return val
    except Exception:
        pass
    # Fallback: approximate RLB high-pass + RMS loudness
    from scipy.signal import butter, sosfilt

    sos = butter(2, 60.0, btype="highpass", fs=float(sr), output="sos")
    y = sosfilt(sos, x)
    rms = float(np.sqrt(np.mean(y * y) + 1e-24))
    return float(-0.691 + 20.0 * np.log10(max(rms, 1e-12)))


def pauses_leak_dbfs(
    out_wav: np.ndarray,
    cycles: int = 4,
    voiced_sec: float = 0.4,
    silence_sec: float = 0.4,
    margin_sec: float = 0.06,
    sr: int = BENCH_SR,
) -> float:
    """Measure inter-phrase silence leakage (dBFS) inside interior quiet gaps of make_pauses_stress."""
    segs = []
    stride = voiced_sec + silence_sec
    for idx in range(cycles):
        s0 = int(round((idx * stride + voiced_sec + margin_sec) * sr))
        s1 = int(round(((idx + 1) * stride - margin_sec) * sr))
        if s1 > s0 and s0 < len(out_wav):
            segs.append(out_wav[s0 : min(s1, len(out_wav))].astype(np.float64))
    if not segs:
        return float("nan")
    cat = np.concatenate(segs, axis=0)
    rms = float(np.sqrt(np.mean(cat * cat) + 1e-24))
    return float(20.0 * np.log10(max(rms, 1e-12)))


def click_crest_delta_db(src_wav: np.ndarray, out_wav: np.ndarray) -> float:
    """Change in peak-to-RMS crest factor (dB) on impulse clicks; negative = transient smearing/ringing."""
    def _crest_db(x: np.ndarray) -> float:
        a = np.asarray(x, dtype=np.float64)
        rms = float(np.sqrt(np.mean(a * a) + 1e-24))
        pk = float(np.max(np.abs(a)) + 1e-24)
        return float(20.0 * np.log10(pk / rms))

    if len(src_wav) == 0 or len(out_wav) == 0:
        return float("nan")
    return float(_crest_db(out_wav) - _crest_db(src_wav))


def pitch_f1_and_cents(
    f0_ref: np.ndarray,
    f0_est: np.ndarray,
    pitch_shift_semitones: float = 0.0,
    threshold_cents: float = 50.0,
) -> Dict[str, float]:
    m = min(len(f0_ref), len(f0_est))
    if m == 0:
        return {
            "pitch_f1_50c": float("nan"),
            "f0_cents_med": float("nan"),
            "f0_cents_mean_shifted": float("nan"),
            "f0_corr_znorm": float("nan"),
            "octave_err_pct": float("nan"),
            "vuv_miss_pct": float("nan"),
        }
    ref = f0_ref[:m].astype(np.float64)
    est = f0_est[:m].astype(np.float64)
    if pitch_shift_semitones != 0.0:
        ref = np.where(ref > 1.0, ref * (2.0 ** (pitch_shift_semitones / 12.0)), 0.0)

    v_ref = ref > 40.0
    v_est = est > 40.0
    both = v_ref & v_est
    if v_ref.sum() == 0 and v_est.sum() == 0:
        return {
            "pitch_f1_50c": 1.0,
            "f0_cents_med": 0.0,
            "f0_cents_mean_shifted": 0.0,
            "f0_corr_znorm": float("nan"),
            "octave_err_pct": 0.0,
            "vuv_miss_pct": 0.0,
        }
    vuv_miss_pct = 100.0 * float((v_ref & (~v_est)).sum()) / max(float(v_ref.sum()), 1.0) if v_ref.sum() > 0 else 0.0
    if both.sum() == 0:
        return {
            "pitch_f1_50c": 0.0,
            "f0_cents_med": float("nan"),
            "f0_cents_mean_shifted": float("nan"),
            "f0_corr_znorm": float("nan"),
            "octave_err_pct": float("nan"),
            "vuv_miss_pct": float(vuv_miss_pct),
        }

    signed_cents = 1200.0 * np.log2(est[both] / ref[both])
    cents = np.abs(signed_cents)
    hits = float((cents <= threshold_cents).sum())
    prec = hits / max(float(v_est.sum()), 1.0)
    rec = hits / max(float(v_ref.sum()), 1.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    oct_err = 100.0 * float(((cents >= 1100.0) & (cents <= 1300.0)).sum()) / float(both.sum())

    # Register-invariant intonation contour metrics (fair for speech-only VC that shifts mean register)
    shifted_cents = np.abs(signed_cents - float(np.median(signed_cents)))
    f0_cents_mean_shifted = float(np.median(shifted_cents))
    log_ref = np.log2(ref[both])
    log_est = np.log2(est[both])
    if len(log_ref) >= 5 and np.std(log_ref) > 1e-6 and np.std(log_est) > 1e-6:
        f0_corr_znorm = float(np.corrcoef(log_ref, log_est)[0, 1])
    else:
        f0_corr_znorm = float("nan")

    return {
        "pitch_f1_50c": float(f1),
        "f0_cents_med": float(np.median(cents)),
        "f0_cents_mean_shifted": f0_cents_mean_shifted,
        "f0_corr_znorm": f0_corr_znorm,
        "octave_err_pct": float(oct_err),
        "vuv_miss_pct": float(vuv_miss_pct),
    }


def composite_vc_score(row: Dict[str, float]) -> float:
    cv = row.get("contentvec_sim", float("nan"))
    pf1 = row.get("pitch_f1_50c", float("nan"))
    rc = row.get("rms_corr", float("nan"))
    sv_t = row.get("sv_target", float("nan"))

    parts, weights = [], []
    if not np.isnan(cv):
        parts.append(float(np.clip((cv - 0.65) / 0.35, 0.0, 1.0)))
        weights.append(0.35)
    if not np.isnan(pf1):
        parts.append(float(np.clip(pf1, 0.0, 1.0)))
        weights.append(0.25)
    if not np.isnan(rc):
        parts.append(float(np.clip((rc - 0.50) / 0.50, 0.0, 1.0)))
        weights.append(0.15)
    if not np.isnan(sv_t):
        parts.append(float(np.clip((sv_t - 0.55) / 0.40, 0.0, 1.0)))
        weights.append(0.25)
    if not weights:
        return float("nan")
    return 100.0 * float(sum(p * w for p, w in zip(parts, weights)) / sum(weights))


def composite_vc_score_nof0(row: Dict[str, float]) -> float:
    """Pitch-agnostic speech-VC composite re-normalizing ContentVec (35), RMS (15), and WavLM-SV (25)."""
    cv = row.get("contentvec_sim", float("nan"))
    rc = row.get("rms_corr", float("nan"))
    sv_t = row.get("sv_target", float("nan"))

    parts, weights = [], []
    if cv is not None and not np.isnan(cv):
        parts.append(float(np.clip((cv - 0.65) / 0.35, 0.0, 1.0)))
        weights.append(0.35)
    if rc is not None and not np.isnan(rc):
        parts.append(float(np.clip((rc - 0.50) / 0.50, 0.0, 1.0)))
        weights.append(0.15)
    if sv_t is not None and not np.isnan(sv_t):
        parts.append(float(np.clip((sv_t - 0.55) / 0.40, 0.0, 1.0)))
        weights.append(0.25)
    if not weights:
        return float("nan")
    return 100.0 * float(sum(p * w for p, w in zip(parts, weights)) / sum(weights))


class MetricEvaluator:
    """Lazy-loading evaluator for ContentVec (local or HF), RMVPE/FCPE F0, and pretrained WavLM-SV."""

    def __init__(
        self,
        device: str = "cpu",
        enable_contentvec: bool = True,
        enable_rmvpe: bool = True,
        enable_wavlm_sv: bool = True,
        enable_wespeaker: bool = False,
        contentvec_repo: str = "lengyue233/content-vec-best",
        rmvpe_path: str = "models/predictors/rmvpe.pt",
        wavlm_revision: Optional[str] = None,
        wespeaker_onnx_path: Optional[str] = None,
    ):
        self.device = device
        self.enable_contentvec = enable_contentvec
        self.enable_rmvpe = enable_rmvpe
        self.enable_wavlm_sv = enable_wavlm_sv
        self.enable_wespeaker = enable_wespeaker
        self.contentvec_repo = contentvec_repo
        self.rmvpe_path = rmvpe_path
        self.wavlm_revision = wavlm_revision
        self.wespeaker_onnx_path = wespeaker_onnx_path
        self._cv = None
        self._f0_backend = None
        self._sv = None
        self._sv_cache: Dict[str, np.ndarray] = {}
        self._ws = None
        self._ws_cache: Dict[str, np.ndarray] = {}

    def _get_cv(self):
        if self._cv is None and self.enable_contentvec:
            from transformers import HubertModel
            if os.path.isdir(self.contentvec_repo):
                self._cv = HubertModel.from_pretrained(self.contentvec_repo).to(self.device).eval()
            else:
                try:
                    self._cv = HubertModel.from_pretrained(self.contentvec_repo).to(self.device).eval()
                except Exception:
                    from backend.lib.utils import load_embedding
                    self._cv = load_embedding("contentvec").to(self.device).eval()
        return self._cv

    def _get_f0(self):
        if self._f0_backend is None and self.enable_rmvpe:
            if os.path.exists(self.rmvpe_path):
                try:
                    from backend.lib.predictors.RMVPE import RMVPE0Predictor
                    self._f0_backend = ("rmvpe", RMVPE0Predictor(self.rmvpe_path, device=self.device))
                    return self._f0_backend
                except Exception:
                    pass
            try:
                import torchfcpe
                model = torchfcpe.spawn_bundled_infer_model(device=self.device)
                self._f0_backend = ("fcpe", model)
                return self._f0_backend
            except Exception:
                self._f0_backend = ("none", None)
        return self._f0_backend

    def _get_sv(self):
        if self._sv is None and self.enable_wavlm_sv:
            from transformers import WavLMForXVector
            self._sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv", revision=self.wavlm_revision).to(self.device).eval()
        return self._sv

    def _get_ws(self):
        if self._ws is None and self.enable_wespeaker:
            if self.wespeaker_onnx_path and os.path.isfile(self.wespeaker_onnx_path):
                try:
                    import onnxruntime as ort
                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 2
                    opts.inter_op_num_threads = 1
                    sess = ort.InferenceSession(
                        self.wespeaker_onnx_path,
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                    self._ws = ("onnx", sess)
                    return self._ws
                except Exception:
                    pass
            try:
                import wespeaker
                model = wespeaker.load_model("english")
                if self.device.startswith("cuda"):
                    model.set_device(self.device)
                self._ws = ("pkg", model)
            except Exception:
                self._ws = False
        return self._ws if self._ws is not False else None

    @torch.inference_mode()
    def wespeaker_embedding(self, wav: np.ndarray, sr: int = BENCH_SR, cache_key: Optional[str] = None) -> Optional[np.ndarray]:
        if cache_key and cache_key in self._ws_cache:
            return self._ws_cache[cache_key]
        ws = self._get_ws()
        if ws is None:
            return None
        w16 = self._to_16k(wav, sr)
        if len(w16) < 4000:
            return None
        kind, model = ws
        if kind == "onnx":
            from torchaudio.compliance import kaldi
            audio = torch.from_numpy(np.ascontiguousarray(w16, dtype=np.float32))
            fbank = kaldi.fbank(
                audio[None, :] * 32768.0,
                num_mel_bins=80,
                frame_length=25,
                frame_shift=10,
                sample_frequency=16000,
                window_type="hamming",
                dither=0.0,
            )
            feat = (fbank - fbank.mean(dim=0)).numpy()[None, :]
            emb = model.run(None, {"feats": feat})[0][0]
        else:
            t = torch.from_numpy(w16).unsqueeze(0)
            emb = model.extract_embedding_from_pcm(t, 16000)
            if isinstance(emb, torch.Tensor):
                emb = emb.detach().cpu().float().numpy()
        emb = np.asarray(emb, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(emb)) + 1e-12
        emb = emb / norm
        if cache_key:
            self._ws_cache[cache_key] = emb
        return emb

    def _to_16k(self, wav: np.ndarray, sr: int) -> np.ndarray:
        if sr == 16000:
            return wav.astype(np.float32)
        return soxr.resample(wav.astype(np.float32), sr, 16000, quality="HQ").astype(np.float32)

    @torch.inference_mode()
    def extract_f0(self, wav: np.ndarray, sr: int = BENCH_SR) -> np.ndarray:
        fb = self._get_f0()
        if not fb or fb[1] is None:
            return np.empty(0, dtype=np.float32)
        kind, model = fb
        w16 = self._to_16k(wav, sr)
        if kind == "rmvpe":
            return model.infer_from_audio(w16, thred=0.03).astype(np.float32)
        t = torch.from_numpy(w16).to(self.device).unsqueeze(0).unsqueeze(-1)
        f0 = model.infer(t, sr=16000, decoder_mode="local_argmax", threshold=0.006)
        return f0.squeeze().cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def contentvec_similarity(self, clean_src: np.ndarray, out_wav: np.ndarray, sr: int = BENCH_SR) -> float:
        cv = self._get_cv()
        if cv is None:
            return float("nan")
        n = min(len(clean_src), len(out_wav))
        if n < sr // 10:
            return float("nan")
        a16, b16 = self._to_16k(clean_src[:n], sr), self._to_16k(out_wav[:n], sr)
        ca = cv(torch.from_numpy(a16).to(self.device).unsqueeze(0))["last_hidden_state"][0].float()
        cb = cv(torch.from_numpy(b16).to(self.device).unsqueeze(0))["last_hidden_state"][0].float()
        m = min(ca.shape[0], cb.shape[0])
        e_db = compute_log_rms_10ms(clean_src[:n], sr)
        e_50 = np.interp(np.linspace(0, len(e_db) - 1, m), np.arange(len(e_db)), e_db)
        active = e_50 > -50.0
        cos = F.cosine_similarity(ca[:m], cb[:m], dim=-1).cpu().numpy()
        return float(np.mean(cos[active])) if active.sum() >= 3 else float(np.mean(cos))

    @torch.inference_mode()
    def wavlm_sv_embedding(self, wav: np.ndarray, sr: int = BENCH_SR, cache_key: Optional[str] = None) -> Optional[np.ndarray]:
        if cache_key and cache_key in self._sv_cache:
            return self._sv_cache[cache_key]
        sv = self._get_sv()
        if sv is None:
            return None
        w16 = self._to_16k(wav, sr)
        if len(w16) < 4000:
            return None
        emb = sv(torch.from_numpy(w16).to(self.device).unsqueeze(0)).embeddings[0].float()
        emb = F.normalize(emb, dim=-1).cpu().numpy()
        if cache_key:
            self._sv_cache[cache_key] = emb
        return emb

    def evaluate_pair(
        self,
        clean_src_wav: np.ndarray,
        out_wav: np.ndarray,
        target_ref_wav: Optional[np.ndarray] = None,
        target_cache_key: Optional[str] = None,
        pitch_shift_semitones: float = 0.0,
        sr: int = BENCH_SR,
    ) -> Dict[str, float]:
        out: Dict[str, float] = {
            "rms_corr": rms_dynamics_corr(clean_src_wav, out_wav, sr=sr),
            "comb_200hz_db": comb_200hz_prominence_db(out_wav, sr=sr),
            "hf_ratio_db": hf_bandwidth_ratio_db(out_wav, sr=sr),
            "hf_4_8_db": band_energy_ratio_db(out_wav, sr=sr, band_lo=4000.0, band_hi=8000.0),
            "hf_8_16_db": band_energy_ratio_db(out_wav, sr=sr, band_lo=8000.0, band_hi=16000.0),
            "lufs_db": integrated_lufs(out_wav, sr=sr),
            "dur_err_ms": round(abs(len(out_wav) - len(clean_src_wav)) * 1000.0 / float(sr), 2),
            "contentvec_sim": self.contentvec_similarity(clean_src_wav, out_wav, sr=sr),
        }
        if self.enable_rmvpe:
            out.update(pitch_f1_and_cents(self.extract_f0(clean_src_wav, sr), self.extract_f0(out_wav, sr), pitch_shift_semitones))
        else:
            out["pitch_f1_50c"] = out["f0_cents_med"] = out["f0_cents_mean_shifted"] = out["f0_corr_znorm"] = out["octave_err_pct"] = out["vuv_miss_pct"] = float("nan")

        if self.enable_wavlm_sv and target_ref_wav is not None:
            e_out = self.wavlm_sv_embedding(out_wav, sr=sr)
            e_src = self.wavlm_sv_embedding(clean_src_wav, sr=sr)
            e_tgt = self.wavlm_sv_embedding(target_ref_wav, sr=sr, cache_key=target_cache_key)
            if e_out is not None and e_src is not None and e_tgt is not None:
                out["sv_target"] = float(np.dot(e_out, e_tgt))
                out["sv_source"] = float(np.dot(e_out, e_src))
                out["sv_shift"] = out["sv_target"] - out["sv_source"]
            else:
                out["sv_target"] = out["sv_source"] = out["sv_shift"] = float("nan")
        else:
            out["sv_target"] = out["sv_source"] = out["sv_shift"] = float("nan")

        if self.enable_wespeaker and target_ref_wav is not None:
            w_out = self.wespeaker_embedding(out_wav, sr=sr)
            w_src = self.wespeaker_embedding(clean_src_wav, sr=sr)
            w_tgt = self.wespeaker_embedding(target_ref_wav, sr=sr, cache_key=target_cache_key)
            if w_out is not None and w_src is not None and w_tgt is not None:
                out["wespeaker_target"] = float(np.dot(w_out, w_tgt))
                out["wespeaker_source"] = float(np.dot(w_out, w_src))
                out["wespeaker_shift"] = out["wespeaker_target"] - out["wespeaker_source"]
            else:
                out["wespeaker_target"] = out["wespeaker_source"] = out["wespeaker_shift"] = float("nan")

        out["vc_score"] = composite_vc_score(out)
        out["vc_score_nof0"] = composite_vc_score_nof0(out)
        return out
