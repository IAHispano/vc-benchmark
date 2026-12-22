"""Chatterbox S3Gen (CosyVoice2 S3 Tokens + Causal CFM + HiFT) implementation."""

from __future__ import annotations

import sys
import types
from typing import Optional

import numpy as np
import torch

from implementations.base import BaseVCImplementation, ImplementationSpec, nparams_m, resample_mono


class ChatterboxS3GenImplementation(BaseVCImplementation):
    SPEC = ImplementationSpec(
        key="chatterbox_s3gen",
        display_name="Chatterbox S3Gen",
        paradigm="Discrete S3Tokens + Causal CFM + HiFT",
        native_sr=24000,
        streaming="Chunked causal CFM (25 Hz tokens, ~300-500 ms)",
        repo_url="https://github.com/resemble-ai/chatterbox.git",
        commit="ab55923c27757c90cfcc407baa57dc25a7d25217",
        weights_hint="chatterbox/s3gen.safetensors from ResembleAI/chatterbox",
        default_params_m=156.9,
        paper="Resemble AI, Chatterbox S3Gen (2025)",
    )

    def setup(self) -> None:
        repo = self.resolve_repo("chatterbox")
        pkg = types.ModuleType("chatterbox")
        pkg.__path__ = [str(repo / "src/chatterbox")]
        sys.modules["chatterbox"] = pkg
        from chatterbox.models.s3gen import S3GEN_SR, S3Gen
        from chatterbox.models.s3tokenizer import S3_SR
        from safetensors.torch import load_file

        self.native_sr = int(S3GEN_SR)
        self.s3_sr = int(S3_SR)
        self.s3gen = S3Gen()
        self.s3gen.load_state_dict(
            load_file(str(self.resolve_weight("chatterbox/s3gen.safetensors", "checkpoint_path"))),
            strict=False,
        )
        self.s3gen = self.s3gen.to(self.torch_device).eval()
        self.params_breakdown = {
            "generator_m": round(nparams_m(self.s3gen.flow) + nparams_m(self.s3gen.mel2wav), 2),
            "flow_m": round(nparams_m(self.s3gen.flow), 2),
            "hift_m": round(nparams_m(self.s3gen.mel2wav), 2),
            "tokenizer_m": round(nparams_m(self.s3gen.tokenizer), 2),
            "spk_m": round(nparams_m(self.s3gen.speaker_encoder), 2),
            "total_m": round(nparams_m(self.s3gen), 2),
        }
        self._ref_cache = {}

    @torch.inference_mode()
    def convert_at_native_sr(
        self,
        wav_native: np.ndarray,
        target_ref_native: Optional[np.ndarray] = None,
        target_speaker: Optional[str] = None,
        pitch_shift: float = 0.0,
    ) -> np.ndarray:
        if target_ref_native is None:
            raise ValueError("[chatterbox_s3gen] Zero-shot conversion requires target_ref_wav.")
        cache_key = (target_speaker, len(target_ref_native), float(target_ref_native[:16].sum()))
        ref_dict = self._ref_cache.get(cache_key)
        if ref_dict is None:
            ref_dict = self.s3gen.embed_ref(target_ref_native[: 10 * self.native_sr], self.native_sr, device=str(self.torch_device))
            self._ref_cache[cache_key] = ref_dict

        w16 = resample_mono(wav_native, self.native_sr, self.s3_sr)
        audio_16 = torch.from_numpy(w16).float().to(self.torch_device)[None, :]
        s3_tokens, _ = self.s3gen.tokenizer(audio_16)
        wav, _ = self.s3gen.inference(speech_tokens=s3_tokens, ref_dict=ref_dict)
        return wav.squeeze(0).float().cpu().numpy()
