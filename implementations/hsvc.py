"""HSVC V5 (Fine-Tuned, One-Shot, and Native 80 ms Causal Streaming) implementations."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from implementations.base import BaseVCImplementation, ImplementationSpec
from vc_benchmark.corpora import BENCH_SR
from vc_benchmark.runners import HSVCRunner


class HSVCImplementation(BaseVCImplementation):
    """HSVC V5: Native SpIn-v2 Causal Harmonic-Source Spectral-iSTFT (48 kHz)."""

    SPEC = ImplementationSpec(
        key="hsvc_v5",
        display_name="HSVC V5 (48 kHz)",
        paradigm="Causal Harmonic-Source Spectral-iSTFT + SpIn-v2 (FT / Multi-Spk)",
        native_sr=48000,
        streaming="Native causal 80 ms block (50 ms horizon)",
        repo_url="https://github.com/IAHispano/HSVC.git",
        commit="v5.0.0",
        weights_hint="IAHispano/HSVC-Base-48k_v5_21M (auto-downloaded via variant='v5')",
        default_params_m=21.8,
        paper="HSVC: Harmonic-Spectral Voice Conversion (AI Hispano, 2026)",
    )

    def __init__(self, name: Optional[str] = None, cfg: Optional[Dict[str, Any]] = None, device: str = "cuda"):
        cfg = dict(cfg or {})
        cfg.setdefault("model_path", "v5")
        cfg.setdefault("embedder", "auto")
        super().__init__(name=name, cfg=cfg, device=device)
        self._runner = HSVCRunner(self.name, self.cfg, device=device)

    def setup(self) -> None:
        self._runner.setup()
        if self._runner.pipe is not None:
            g_m = round(sum(p.numel() for p in self._runner.pipe.model.parameters()) / 1e6, 2)
            self.params_breakdown = {"generator_m": g_m, "total_m": g_m}

    def teardown(self) -> None:
        self._runner.teardown()
        super().teardown()

    def convert(
        self,
        wav_48k: np.ndarray,
        sr: int = BENCH_SR,
        target_speaker: Optional[str] = None,
        target_ref_wav: Optional[np.ndarray] = None,
        pitch_shift: float = 0.0,
    ) -> np.ndarray:
        return self._runner.convert(
            wav_48k, sr=sr, target_speaker=target_speaker, target_ref_wav=target_ref_wav, pitch_shift=pitch_shift
        )

    def convert_streaming(
        self,
        wav_48k: np.ndarray,
        sr: int = BENCH_SR,
        target_speaker: Optional[str] = None,
        target_ref_wav: Optional[np.ndarray] = None,
        pitch_shift: float = 0.0,
        chunk_ms: int = 80,
    ) -> Optional[Dict[str, Any]]:
        return self._runner.convert_streaming(
            wav_48k,
            sr=sr,
            target_speaker=target_speaker,
            target_ref_wav=target_ref_wav,
            pitch_shift=pitch_shift,
            chunk_ms=chunk_ms,
        )


class HSVCOneShotImplementation(HSVCImplementation):
    """HSVC V5 One-Shot: Frozen 21.8M V5 + 2.6M HSVCReferenceEncoder (Zero-Shot / Vocal Color)."""

    SPEC = ImplementationSpec(
        key="hsvc_v5_oneshot",
        display_name="HSVC V5 One-Shot (48 kHz)",
        paradigm="Causal Harmonic-Source Spectral-iSTFT + RefEncoder (Zero-Shot)",
        native_sr=48000,
        streaming="Native causal 80 ms block (50 ms horizon)",
        repo_url="https://github.com/IAHispano/HSVC.git",
        commit="v5.0.0",
        weights_hint="IAHispano/HSVC-Base-48k_v5_21M + HSVC-Base-48k_v5_21M_ref_encoder.pth (auto-downloaded via variant='v5-ref-encoder')",
        default_params_m=24.44,
        paper="HSVC: Harmonic-Spectral Voice Conversion (AI Hispano, 2026)",
    )

    def __init__(self, name: Optional[str] = None, cfg: Optional[Dict[str, Any]] = None, device: str = "cuda"):
        cfg = dict(cfg or {})
        cfg.setdefault("use_ref_audio", True)
        cfg.setdefault("ref_encoder_path", "v5-ref-encoder")
        super().__init__(name=name, cfg=cfg, device=device)
