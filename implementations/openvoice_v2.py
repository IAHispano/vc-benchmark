"""OpenVoice v2 (Normalizing Flow + HiFi-GAN Tone Color Converter) implementation."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from implementations.base import BaseVCImplementation, ImplementationSpec, ensure_sys_path, nparams_m


class OpenVoiceV2Implementation(BaseVCImplementation):
    SPEC = ImplementationSpec(
        key="openvoice_v2",
        display_name="OpenVoice v2",
        paradigm="Normalizing Flow + HiFi-GAN (Tone Color)",
        native_sr=22050,
        streaming="Offline (non-causal flow + HiFi-GAN)",
        repo_url="https://github.com/myshell-ai/OpenVoice.git",
        commit="74a1d147b17a8c3092dd5430504bd83ef6c7eb23",
        weights_hint="openvoice_v2/converter/{config.json,checkpoint.pth} from myshell-ai/OpenVoice",
        default_params_m=32.79,
        paper="Qin et al., OpenVoice: Versatile Instant Voice Cloning (2024)",
    )

    def setup(self) -> None:
        repo = self.resolve_repo("OpenVoice")
        ensure_sys_path(repo)
        from openvoice import utils as ov_utils
        from openvoice.mel_processing import spectrogram_torch
        from openvoice.models import SynthesizerTrn

        self._spectrogram_torch = spectrogram_torch
        cfg_path = self.resolve_weight("openvoice_v2/converter/config.json", "config_path")
        ckpt_path = self.resolve_weight("openvoice_v2/converter/checkpoint.pth", "checkpoint_path")
        self.hps = ov_utils.get_hparams_from_file(str(cfg_path))
        self.native_sr = int(self.hps.data.sampling_rate)
        self.model = SynthesizerTrn(
            0,
            self.hps.data.filter_length // 2 + 1,
            n_speakers=self.hps.data.n_speakers,
            **self.hps.model,
        ).to(self.torch_device).eval()
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model"], strict=False)
        m = round(nparams_m(self.model), 2)
        self.params_breakdown = {"generator_m": m, "total_m": m}
        self._ref_cache = {}

    def _extract_se(self, wav: np.ndarray) -> torch.Tensor:
        y = torch.from_numpy(wav).float().unsqueeze(0).to(self.torch_device)
        if y.shape[-1] < self.hps.data.filter_length:
            y = torch.nn.functional.pad(y, (0, self.hps.data.filter_length - y.shape[-1]))
        spec = self._spectrogram_torch(
            y,
            self.hps.data.filter_length,
            self.hps.data.sampling_rate,
            self.hps.data.hop_length,
            self.hps.data.win_length,
            center=False,
        )
        return self.model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1).detach()

    @torch.inference_mode()
    def convert_at_native_sr(
        self,
        wav_native: np.ndarray,
        target_ref_native: Optional[np.ndarray] = None,
        target_speaker: Optional[str] = None,
        pitch_shift: float = 0.0,
    ) -> np.ndarray:
        if target_ref_native is None:
            raise ValueError("[openvoice_v2] Zero-shot conversion requires target_ref_wav.")
        cache_key = (target_speaker, len(target_ref_native), float(target_ref_native[:16].sum()))
        tgt_se = self._ref_cache.get(cache_key)
        if tgt_se is None:
            tgt_se = self._extract_se(target_ref_native)
            self._ref_cache[cache_key] = tgt_se

        y = torch.from_numpy(wav_native).float().unsqueeze(0).to(self.torch_device)
        if y.shape[-1] < self.hps.data.filter_length:
            y = torch.nn.functional.pad(y, (0, self.hps.data.filter_length - y.shape[-1]))
        spec = self._spectrogram_torch(
            y,
            self.hps.data.filter_length,
            self.hps.data.sampling_rate,
            self.hps.data.hop_length,
            self.hps.data.win_length,
            center=False,
        )
        src_se = self.model.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)
        spec_len = torch.LongTensor([spec.size(-1)]).to(self.torch_device)
        tau = float(self.cfg.get("tau", 0.3))
        audio = self.model.voice_conversion(spec, spec_len, sid_src=src_se, sid_tgt=tgt_se, tau=tau)[0][0, 0]
        return audio.float().cpu().numpy()
