"""FreeVC-24 (VITS + WavLM-Large Bottleneck + GE2E) implementation."""

from __future__ import annotations

import json
from typing import Optional

import numpy as np
import torch

from implementations.base import (
    BaseVCImplementation,
    ImplementationSpec,
    ensure_sys_path,
    nparams_m,
    resample_mono,
)


class FreeVC24Implementation(BaseVCImplementation):
    SPEC = ImplementationSpec(
        key="freevc24",
        display_name="FreeVC-24",
        paradigm="VITS + WavLM-Large Bottleneck",
        native_sr=24000,
        streaming="Offline (non-causal WavLM + VITS flow)",
        repo_url="https://github.com/OlaWod/FreeVC.git",
        commit="60032a7b1b030831ae17a4b6959656d88df6cc9c",
        weights_hint="freevc24/{config.json,model.pth} + wavlm_large/WavLM-Large.pt",
        default_params_m=364.8,
        paper="Li et al., FreeVC: Towards High-Quality Text-Free One-Shot Voice Conversion (ICASSP 2023)",
    )

    def setup(self) -> None:
        repo = self.resolve_repo("FreeVC")
        ensure_sys_path(repo)
        from models import SynthesizerTrn
        from speaker_encoder.voice_encoder import SpeakerEncoder
        from wavlm import WavLM, WavLMConfig

        cfg = json.loads(self.resolve_weight("freevc24/config.json", "config_path").read_text())
        ma = cfg["model_args"]
        self.native_sr = int(cfg["audio"]["output_sample_rate"])
        self.net_g = SynthesizerTrn(
            ma["spec_channels"],
            ma["segment_size"] // cfg["audio"]["hop_length"],
            inter_channels=ma["inter_channels"],
            hidden_channels=ma["hidden_channels"],
            filter_channels=ma["filter_channels"],
            n_heads=ma["n_heads"],
            n_layers=ma["n_layers"],
            kernel_size=ma["kernel_size"],
            p_dropout=ma["p_dropout"],
            resblock=ma["resblock"],
            resblock_kernel_sizes=ma["resblock_kernel_sizes"],
            resblock_dilation_sizes=ma["resblock_dilation_sizes"],
            upsample_rates=ma["upsample_rates"],
            upsample_initial_channel=ma["upsample_initial_channel"],
            upsample_kernel_sizes=ma["upsample_kernel_sizes"],
            gin_channels=ma["gin_channels"],
            ssl_dim=ma["ssl_dim"],
            use_spk=ma["use_spk"],
        ).to(self.torch_device).eval()
        ckpt = torch.load(self.resolve_weight("freevc24/model.pth", "checkpoint_path"), map_location="cpu", weights_only=False)
        self.net_g.load_state_dict(ckpt["model"], strict=False)

        wl_ckpt = torch.load(self.resolve_weight("wavlm_large/WavLM-Large.pt", "wavlm_path"), map_location="cpu", weights_only=False)
        self.wavlm = WavLM(WavLMConfig(wl_ckpt["cfg"]))
        self.wavlm.load_state_dict(wl_ckpt["model"])
        self.wavlm = self.wavlm.to(self.torch_device).eval()

        self.spk_enc = SpeakerEncoder(
            str(repo / "speaker_encoder/ckpt/pretrained_bak_5805000.pt"),
            device=self.torch_device,
        )
        ex_sd = {k[len("enc_spk_ex."):]: v for k, v in ckpt["model"].items() if k.startswith("enc_spk_ex.")}
        if ex_sd:
            try:
                self.spk_enc.load_state_dict(ex_sd, strict=True)
            except Exception:
                pass

        self.params_breakdown = {
            "generator_m": round(nparams_m(self.net_g), 2),
            "wavlm_m": round(nparams_m(self.wavlm), 2),
            "spk_m": round(nparams_m(self.spk_enc), 2),
            "total_m": round(nparams_m(self.net_g) + nparams_m(self.wavlm) + nparams_m(self.spk_enc), 2),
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
            raise ValueError("[freevc24] Zero-shot conversion requires target_ref_wav.")
        cache_key = (target_speaker, len(target_ref_native), float(target_ref_native[:16].sum()))
        g_tgt = self._ref_cache.get(cache_key)
        if g_tgt is None:
            ref16 = resample_mono(target_ref_native, self.native_sr, 16000)
            emb = self.spk_enc.embed_utterance(ref16)
            emb = emb / (np.linalg.norm(emb) + 1e-8)
            g_tgt = torch.from_numpy(emb.astype(np.float32)).unsqueeze(0).to(self.torch_device)
            self._ref_cache[cache_key] = g_tgt

        wav16 = resample_mono(wav_native, self.native_sr, 16000)
        x = torch.from_numpy(wav16).float().unsqueeze(0).to(self.torch_device)
        c = self.wavlm.extract_features(x)[0].transpose(1, 2)
        out = self.net_g.infer(c, g=g_tgt)[0, 0]
        return out.float().cpu().numpy()
