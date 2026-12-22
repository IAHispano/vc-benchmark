"""HierSpeech++ 48 kHz (Hierarchical VAE 16 kHz + SpeechSR-48k) implementation."""

from __future__ import annotations

import importlib.machinery
import sys
import types
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from implementations.base import (
    BaseVCImplementation,
    ImplementationSpec,
    ensure_sys_path,
    nparams_m,
    resample_mono,
)


class HierSpeechPP48kImplementation(BaseVCImplementation):
    SPEC = ImplementationSpec(
        key="hierspeechpp_48k",
        display_name="HierSpeech++ (48 kHz)",
        paradigm="Hierarchical VAE (16 kHz) + SpeechSR-48k",
        native_sr=48000,
        streaming="Offline (1-pass VAE + 0.13M 16->48k SR)",
        repo_url="https://github.com/sh-lee-prml/HierSpeechpp.git",
        commit="318c633cdc24cf3239d62c95ea8afae200ed2d13",
        weights_hint="hierspeechpp/logs/hierspeechpp_eng_kor/{config.json,hierspeechpp_v1.1_ckpt.pth} + speechsr48k/{config.json,G_100000.pth}",
        default_params_m=383.7,
        paper="Lee et al., HierSpeech++: Bridging the Gap between Semantic and Acoustic Representation of Speech by Hierarchical Variational Inference (2023)",
    )

    def setup(self) -> None:
        if self.torch_device.type == "cpu":
            torch.Tensor.cuda = lambda s, *a, **kw: s
            nn.Module.cuda = lambda s, *a, **kw: s

        class _TimmAttention(nn.Module):
            def __init__(self, dim, num_heads=8, qkv_bias=False, qk_norm=False, attn_drop=0.0, proj_drop=0.0, norm_layer=nn.LayerNorm):
                super().__init__()
                self.num_heads = num_heads
                self.head_dim = dim // num_heads
                self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
                self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
                self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
                self.attn_drop = nn.Dropout(attn_drop)
                self.proj = nn.Linear(dim, dim)
                self.proj_drop = nn.Dropout(proj_drop)

            def forward(self, x):
                B, N, C = x.shape
                qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
                q, k, v = self.q_norm(qkv[0]), self.k_norm(qkv[1]), qkv[2]
                x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)
                return self.proj_drop(self.proj(x.transpose(1, 2).reshape(B, N, C)))

        if "timm" not in sys.modules:
            tm = types.ModuleType("timm")
            tm.__spec__ = importlib.machinery.ModuleSpec("timm", None)
            tm_m = types.ModuleType("timm.models")
            tm_v = types.ModuleType("timm.models.vision_transformer")
            tm_v.Attention = _TimmAttention
            tm_m.vision_transformer = tm_v
            tm.models = tm_m
            sys.modules["timm"] = tm
            sys.modules["timm.models"] = tm_m
            sys.modules["timm.models.vision_transformer"] = tm_v

        repo = self.resolve_repo("HierSpeechpp")
        ensure_sys_path(repo)
        import amfm_decompy.basic_tools as basic
        import amfm_decompy.pYAAPT as pYAAPT
        import utils as hs_utils
        from hierspeechpp_speechsynthesizer import SynthesizerTrn as HS_Synth, Wav2vec2 as HS_W2V
        from Mels_preprocess import MelSpectrogramFixed
        from speechsr48k.speechsr import SynthesizerTrn as SpeechSR48

        self._basic = basic
        self._pYAAPT = pYAAPT
        hps = hs_utils.get_hparams_from_file(str(self.resolve_weight("hierspeechpp/logs/hierspeechpp_eng_kor/config.json")))
        h_sr = hs_utils.get_hparams_from_file(str(self.resolve_weight("hierspeechpp/speechsr48k/config.json")))

        self.mel_fn = MelSpectrogramFixed(
            sample_rate=hps.data.sampling_rate,
            n_fft=hps.data.filter_length,
            win_length=hps.data.win_length,
            hop_length=hps.data.hop_length,
            f_min=hps.data.mel_fmin,
            f_max=hps.data.mel_fmax,
            n_mels=hps.data.n_mel_channels,
            window_fn=torch.hann_window,
        ).to(self.torch_device)
        self.w2v = HS_W2V().to(self.torch_device).eval()
        self.net_g = HS_Synth(
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            **hps.model,
        ).to(self.torch_device).eval()
        self.net_g.load_state_dict(
            torch.load(self.resolve_weight("hierspeechpp/logs/hierspeechpp_eng_kor/hierspeechpp_v1.1_ckpt.pth"), map_location="cpu", weights_only=False)
        )
        self.sr48 = SpeechSR48(
            h_sr.data.n_mel_channels,
            h_sr.train.segment_size // h_sr.data.hop_length,
            **h_sr.model,
        ).to(self.torch_device).eval()
        hs_utils.load_checkpoint(str(self.resolve_weight("hierspeechpp/speechsr48k/G_100000.pth")), self.sr48, None)

        self.params_breakdown = {
            "generator_m": round(nparams_m(self.net_g) + nparams_m(self.sr48), 2),
            "vae_16k_m": round(nparams_m(self.net_g), 2),
            "sr48k_m": round(nparams_m(self.sr48), 2),
            "mms_m": round(nparams_m(self.w2v), 2),
            "total_m": round(nparams_m(self.net_g) + nparams_m(self.sr48) + nparams_m(self.w2v), 2),
        }
        self._ref_cache = {}

    def _yaapt_f0(self, audio_1d: np.ndarray) -> np.ndarray:
        frame_length = 20.0
        to_pad = int(frame_length / 1000 * 16000) // 2
        y_pad = np.pad(audio_1d.astype(np.float64), (to_pad, to_pad), "constant", constant_values=0)
        try:
            sig = self._basic.SignalObj(y_pad, 16000)
            pitch = self._pYAAPT.yaapt(
                sig,
                **{"frame_length": frame_length, "frame_space": 5.0, "nccf_thresh1": 0.25, "tda_frame_length": 25.0, "f0_max": 1100},
            )
            return pitch.samp_values[None, None, :].astype(np.float32)
        except Exception:
            return np.zeros((1, 1, max(1, len(audio_1d) // 80)), dtype=np.float32)

    @torch.inference_mode()
    def convert_at_native_sr(
        self,
        wav_native: np.ndarray,
        target_ref_native: Optional[np.ndarray] = None,
        target_speaker: Optional[str] = None,
        pitch_shift: float = 0.0,
    ) -> np.ndarray:
        if target_ref_native is None:
            raise ValueError("[hierspeechpp_48k] Zero-shot conversion requires target_ref_wav.")
        cache_key = (target_speaker, len(target_ref_native), float(target_ref_native[:16].sum()))
        cached = self._ref_cache.get(cache_key)
        if cached is None:
            ref16 = resample_mono(target_ref_native, self.native_sr, 16000)
            ref_t = torch.from_numpy(ref16).unsqueeze(0).float().to(self.torch_device)
            ref_2 = torch.cat([ref_t, ref_t], dim=0)
            trg_mel = self.mel_fn(ref_2)
            trg_len2 = torch.LongTensor([trg_mel.size(2), trg_mel.size(2)]).to(self.torch_device)
            cached = (trg_mel, trg_len2)
            self._ref_cache[cache_key] = cached
        trg_mel, trg_len2 = cached

        wav16 = resample_mono(wav_native, self.native_sr, 16000)
        orig_len = len(wav16)
        src = torch.from_numpy(wav16).unsqueeze(0).float()
        pad = (src.shape[-1] // 1280 + 1) * 1280 - src.shape[-1]
        src = F.pad(src, (0, pad), mode="constant")
        f0 = self._yaapt_f0(src[0].numpy())
        if pitch_shift != 0.0:
            f0 = np.where(f0 > 1.0, f0 * (2.0 ** (pitch_shift / 12.0)), 0.0)
        denorm_f0 = torch.log(torch.from_numpy(np.clip(f0, 0.0, None) + 1.0).float().to(self.torch_device))
        y_pad = F.pad(src, (40, 40), "reflect").to(self.torch_device)
        x_w2v = self.w2v(y_pad)
        x_len = torch.LongTensor([x_w2v.size(2)]).to(self.torch_device)
        wav16_out = self.net_g.voice_conversion_noise_control(
            x_w2v, x_len, trg_mel, trg_len2, denorm_f0, noise_scale=0.333, denoise_ratio=0.0
        )
        wav48 = self.sr48(wav16_out).squeeze().float().cpu().numpy()
        return wav48[: orig_len * 3]
