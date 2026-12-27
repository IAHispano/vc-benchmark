"""ShiroRVC (Rectified Flow v1/v2/v3 + Nagi-STFT 48 kHz / Nagi2 / ChouwaGAN) implementation."""

from __future__ import annotations

import os
import sys
import tempfile
from typing import Any, Dict, Optional

import numpy as np
import soundfile as sf

from implementations.base import BaseVCImplementation, ImplementationSpec, resample_mono
from vc_benchmark.corpora import BENCH_SR


class ShiroRVCImplementation(BaseVCImplementation):
    """ShiroRVC: Rectified Flow (v1 65M / v2 97M / v3 120M) + Nagi-STFT 48k / Nagi2 vocoder."""

    SPEC = ImplementationSpec(
        key="shiro_rvc",
        display_name="ShiroRVC (Flow v3 + Nagi-STFT 48k)",
        paradigm="Rectified Flow / MeanFlow Mel Generator + STFT/Time-Domain Vocoder (FT)",
        native_sr=48000,
        streaming="Offline (non-causal Rectified Flow + RoPE attention)",
        repo_url="https://github.com/ShiromiyaG/ShiroRVC.git",
        commit="d6c91fa",
        weights_hint=(
            "ShiroRVC flow checkpoint + Nagi-STFT 48k / Nagi2 vocoder "
            "(cfg['model_path'], cfg['vocoder_path']; optional cfg['steps'], "
            "cfg['midpoint'], cfg['index_path'], cfg['index_rate'], "
            "cfg['phonation_style'], cfg['f0_style'], cfg['normalize_loudness'])"
        ),
        default_params_m=123.1,
        paper="ShiroRVC (ShiromiyaG, 2025-2026)",
    )

    def __init__(self, device: str = "cuda", **cfg: Any):
        super().__init__(device=device, **cfg)
        self._converter = None
        self._repo = None

    def load(self) -> None:
        if self._converter is not None:
            return
        repo = self.resolve_repo("ShiroRVC")
        self._repo = repo
        repo_s = str(repo)
        if repo_s not in sys.path:
            sys.path.insert(0, repo_s)
        old_cwd = os.getcwd()
        try:
            os.chdir(repo_s)
            from rvc.rectified.infer import RectifiedConverter

            self._converter = RectifiedConverter()
        finally:
            os.chdir(old_cwd)

    def convert(
        self,
        wav_48k: np.ndarray,
        sr: int = BENCH_SR,
        target_speaker: Optional[str] = None,
        target_ref_wav: Optional[np.ndarray] = None,
        pitch_shift: float = 0.0,
    ) -> np.ndarray:
        self.load()
        assert self._converter is not None and self._repo is not None
        from rvc.rectified.infer import IndexOptions, PitchOptions, SamplingOptions

        old_cwd = os.getcwd()
        try:
            os.chdir(str(self._repo))
            with tempfile.TemporaryDirectory() as td:
                in_p = os.path.join(td, "in.wav")
                out_p = os.path.join(td, "out.wav")
                ref_p = ""
                sf.write(in_p, resample_mono(wav_48k, sr, self.native_sr), self.native_sr)
                if target_ref_wav is not None and bool(self.cfg.get("use_ref_audio", False)):
                    ref_p = os.path.join(td, "ref.wav")
                    sf.write(ref_p, resample_mono(target_ref_wav, BENCH_SR, self.native_sr), self.native_sr)
                elif self.cfg.get("ref_audio_path"):
                    ref_p = str(self.cfg["ref_audio_path"])

                written = self._converter.convert(
                    audio_input_path=in_p,
                    audio_output_path=out_p,
                    flow_path=str(self.cfg["model_path"]),
                    vocoder_path=str(self.cfg["vocoder_path"]),
                    sid=int(self.cfg.get("sid", 0)),
                    pitch=PitchOptions(
                        method=str(self.cfg.get("f0_method", "rmvpe")),
                        transpose=int(round(pitch_shift)),
                    ),
                    sampling=SamplingOptions(
                        steps=int(self.cfg.get("steps", 8)),
                        cfg_scale=float(self.cfg.get("cfg_scale", 1.0)),
                        midpoint=bool(self.cfg.get("midpoint", False)),
                    ),
                    index=IndexOptions(
                        rate=float(self.cfg.get("index_rate", 0.0)),
                        protect=float(self.cfg.get("protect", 0.5)),
                    ),
                    index_path=str(self.cfg.get("index_path", "")),
                    seed=int(self.cfg.get("seed", 42)),
                    normalize_loudness=bool(self.cfg.get("normalize_loudness", False)),
                    min_loudness=float(self.cfg.get("min_loudness", -18.0)),
                    ref_audio_path=ref_p,
                    phonation_style=float(self.cfg.get("phonation_style", 0.0)),
                    f0_style=float(self.cfg.get("f0_style", 0.0)),
                    duration_style=float(self.cfg.get("duration_style", 0.0)),
                )
                if not written or not os.path.isfile(written):
                    raise RuntimeError("ShiroRVC RectifiedConverter failed to write converted audio.")
                out, out_sr = sf.read(written, dtype="float32")
                return np.clip(resample_mono(out, out_sr, BENCH_SR), -1.0, 1.0)
        finally:
            os.chdir(old_cwd)
