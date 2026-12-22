"""RVC v2 (Applio HiFi-GAN NSF) implementation."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from implementations.base import BaseVCImplementation, ImplementationSpec
from vc_benchmark.corpora import BENCH_SR
from vc_benchmark.runners import RVCRunner


class RVCv2Implementation(BaseVCImplementation):
    """RVC v2 (ContentVec + RMVPE + HiFi-GAN NSF, 48 kHz)."""

    SPEC = ImplementationSpec(
        key="rvc_v2",
        display_name="RVC v2 (Applio)",
        paradigm="VITS + NSF-HiFi-GAN + FAISS Retrieval (Fine-Tuned)",
        native_sr=48000,
        streaming="Chunked SOLA (non-causal HiFi-GAN)",
        repo_url="https://github.com/IAHispano/Applio.git",
        commit="main",
        weights_hint="Fine-tuned RVC v2 .pth + optional .index (cfg['model_path'], cfg['index_path'])",
        default_params_m=55.2,
        paper="Retrieval-based Voice Conversion (RVC / Applio)",
    )

    def __init__(self, name: Optional[str] = None, cfg: Optional[Dict[str, Any]] = None, device: str = "cuda"):
        super().__init__(name=name, cfg=cfg, device=device)
        self._runner = RVCRunner(self.name, self.cfg, device=device)

    def setup(self) -> None:
        self._runner.setup()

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
