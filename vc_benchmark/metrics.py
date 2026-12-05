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


def pitch_f1_and_cents(
    f0_ref: np.ndarray,
    f0_est: np.ndarray,
    pitch_shift_semitones: float = 0.0,
    threshold_cents: float = 50.0,
) -> Dict[str, float]:
    m = min(len(f0_ref), len(f0_est))
    if m == 0:
        return {"pitch_f1_50c": float("nan"), "f0_cents_med": float("nan")}
    ref = f0_ref[:m].astype(np.float64)
    est = f0_est[:m].astype(np.float64)
    if pitch_shift_semitones != 0.0:
        ref = np.where(ref > 1.0, ref * (2.0 ** (pitch_shift_semitones / 12.0)), 0.0)

    v_ref = ref > 40.0
    v_est = est > 40.0
    both = v_ref & v_est
    if v_ref.sum() == 0 and v_est.sum() == 0:
        return {"pitch_f1_50c": 1.0, "f0_cents_med": 0.0}
    if both.sum() == 0:
        return {"pitch_f1_50c": 0.0, "f0_cents_med": float("nan")}

    cents = np.abs(1200.0 * np.log2(est[both] / ref[both]))
    hits = float((cents <= threshold_cents).sum())
    prec = hits / max(float(v_est.sum()), 1.0)
    rec = hits / max(float(v_ref.sum()), 1.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    return {"pitch_f1_50c": float(f1), "f0_cents_med": float(np.median(cents))}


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


class MetricEvaluator:
    """Lazy-loading evaluator for ContentVec (local or HF), RMVPE/FCPE F0, and pretrained WavLM-SV."""

    def __init__(
        self,
        device: str = "cpu",
        enable_contentvec: bool = True,
        enable_rmvpe: bool = True,
        enable_wavlm_sv: bool = True,
        contentvec_repo: str = "lengyue233/content-vec-best",
        rmvpe_path: str = "models/predictors/rmvpe.pt",
        wavlm_revision: Optional[str] = None,
    ):
        self.device = device
        self.enable_contentvec = enable_contentvec
        self.enable_rmvpe = enable_rmvpe
        self.enable_wavlm_sv = enable_wavlm_sv
        self.contentvec_repo = contentvec_repo
        self.rmvpe_path = rmvpe_path
        self.wavlm_revision = wavlm_revision
        self._cv = None
        self._f0_backend = None
        self._sv = None
        self._sv_cache: Dict[str, np.ndarray] = {}

    def _get_cv(self):
        if self._cv is None and self.enable_contentvec:
            try:
                from backend.lib.utils import load_embedding
                self._cv = load_embedding("contentvec").to(self.device).eval()
            except Exception:
                from transformers import HubertModel
                self._cv = HubertModel.from_pretrained(self.contentvec_repo).to(self.device).eval()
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
            "contentvec_sim": self.contentvec_similarity(clean_src_wav, out_wav, sr=sr),
        }
        if self.enable_rmvpe:
            out.update(pitch_f1_and_cents(self.extract_f0(clean_src_wav, sr), self.extract_f0(out_wav, sr), pitch_shift_semitones))
        else:
            out["pitch_f1_50c"] = out["f0_cents_med"] = float("nan")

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

        out["vc_score"] = composite_vc_score(out)
        return out
