"""ShiroRVC (Rectified Flow + Nagi2 / ChouwaGAN) implementation."""

from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

import numpy as np
import soundfile as sf

from implementations.base import BaseVCImplementation, ImplementationSpec, resample_mono
from vc_benchmark.corpora import BENCH_SR


class ShiroRVCImplementation(BaseVCImplementation):
    """ShiroRVC: 65M Rectified-Flow Mel Generator + Time-Domain Vocoder (Nagi2 / ChouwaGAN)."""

    SPEC = ImplementationSpec(
        key="shiro_rvc",
        display_name="ShiroRVC (Rectified Flow + Nagi2)",
        paradigm="Rectified Flow Mel Generator + Time-Domain Vocoder (FT)",
        native_sr=48000,
        streaming="Offline (non-causal Rectified Flow)",
        repo_url="https://github.com/ShiromiyaG/ShiroRVC.git",
        commit="main",
        weights_hint="Fine-tuned ShiroRVC flow checkpoint + Nagi2/ChouwaGAN vocoder (cfg['model_path'], cfg['vocoder_path'])",
        default_params_m=86.9,
        paper="ShiroRVC (ShiromiyaG, 2025)",
    )

    def convert(
        self,
        wav_48k: np.ndarray,
        sr: int = BENCH_SR,
        target_speaker: Optional[str] = None,
        target_ref_wav: Optional[np.ndarray] = None,
        pitch_shift: float = 0.0,
    ) -> np.ndarray:
        repo = self.resolve_repo("ShiroRVC")
        python_bin = self.cfg.get("python_bin", "python")
        infer_script = self.cfg.get("infer_script", str(repo / "infer.py"))
        with tempfile.TemporaryDirectory() as td:
            in_p = os.path.join(td, "in.wav")
            out_p = os.path.join(td, "out.wav")
            sf.write(in_p, resample_mono(wav_48k, sr, self.native_sr), self.native_sr)
            cmd = [
                python_bin,
                infer_script,
                "--input", in_p,
                "--output", out_p,
                "--model", str(self.cfg["model_path"]),
                "--pitch", str(int(round(pitch_shift))),
                "--index-rate", str(float(self.cfg.get("index_rate", 0.75))),
            ]
            if self.cfg.get("index_path"):
                cmd += ["--index", str(self.cfg["index_path"])]
            if self.cfg.get("vocoder_path"):
                cmd += ["--vocoder", str(self.cfg["vocoder_path"])]
            subprocess.run(cmd, cwd=str(repo), check=True)
            out, out_sr = sf.read(out_p, dtype="float32")
            return np.clip(resample_mono(out, out_sr, BENCH_SR), -1.0, 1.0)
