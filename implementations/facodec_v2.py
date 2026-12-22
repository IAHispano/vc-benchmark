"""FACodec v2 (NaturalSpeech 3 Factorized Neural Speech Codec) implementation."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from implementations.base import BaseVCImplementation, ImplementationSpec, ensure_sys_path, nparams_m


class FACodecV2Implementation(BaseVCImplementation):
    SPEC = ImplementationSpec(
        key="facodec_v2",
        display_name="FACodec v2",
        paradigm="Factorized Neural Speech Codec (6 VQ)",
        native_sr=16000,
        streaming="Offline (1-pass 80 Hz codec)",
        repo_url="https://github.com/lifeiteng/naturalspeech3_facodec.git",
        commit="aac16b7268b1b96e70b9e3526b13e216984e80d0",
        weights_hint="facodec/{ns3_facodec_encoder_v2.bin,ns3_facodec_decoder_v2.bin}",
        default_params_m=64.6,
        paper="Ju et al., NaturalSpeech 3: Zero-Shot Speech Synthesis with Factorized Codec and Diffusion Models (ICML 2024)",
    )

    def setup(self) -> None:
        repo = self.resolve_repo("naturalspeech3_facodec")
        ensure_sys_path(repo)
        from ns3_codec import FACodecDecoderV2, FACodecEncoderV2

        self.enc = FACodecEncoderV2(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
        self.dec = FACodecDecoderV2(
            in_channels=256,
            upsample_initial_channel=1024,
            ngf=32,
            up_ratios=[5, 5, 4, 2],
            vq_num_q_c=2,
            vq_num_q_p=1,
            vq_num_q_r=3,
            vq_dim=256,
            codebook_dim=8,
            codebook_size_prosody=10,
            codebook_size_content=10,
            codebook_size_residual=10,
            use_gr_x_timbre=True,
            use_gr_residual_f0=True,
            use_gr_residual_phone=True,
        )
        self.enc.load_state_dict(torch.load(self.resolve_weight("facodec/ns3_facodec_encoder_v2.bin", "encoder_path"), map_location="cpu", weights_only=False))
        self.dec.load_state_dict(torch.load(self.resolve_weight("facodec/ns3_facodec_decoder_v2.bin", "decoder_path"), map_location="cpu", weights_only=False))
        self.enc = self.enc.to(self.torch_device).eval()
        self.dec = self.dec.to(self.torch_device).eval()
        self.params_breakdown = {
            "generator_m": round(nparams_m(self.dec), 2),
            "encoder_m": round(nparams_m(self.enc), 2),
            "total_m": round(nparams_m(self.enc) + nparams_m(self.dec), 2),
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
            raise ValueError("[facodec_v2] Zero-shot conversion requires target_ref_wav.")
        cache_key = (target_speaker, len(target_ref_native), float(target_ref_native[:16].sum()))
        tgt_spk = self._ref_cache.get(cache_key)
        if tgt_spk is None:
            r_np = target_ref_native
            rem = len(r_np) % 200
            if rem:
                r_np = np.pad(r_np, (0, 200 - rem))
            w = torch.from_numpy(r_np).float().unsqueeze(0).unsqueeze(0).to(self.torch_device)
            e = self.enc(w)
            pr = self.enc.get_prosody_feature(w)[..., : e.shape[-1]]
            _, _, _, _, tgt_spk = self.dec(e, pr, eval_vq=False, vq=True)
            self._ref_cache[cache_key] = tgt_spk.detach()

        orig_len = len(wav_native)
        w_np = wav_native
        rem = orig_len % 200
        if rem:
            w_np = np.pad(w_np, (0, 200 - rem))
        w = torch.from_numpy(w_np).float().unsqueeze(0).unsqueeze(0).to(self.torch_device)
        e = self.enc(w)
        pr = self.enc.get_prosody_feature(w)[..., : e.shape[-1]]
        _, vq_id, _, _, _ = self.dec(e, pr, eval_vq=False, vq=True)
        vq_emb = self.dec.vq2emb(vq_id, use_residual=False)
        out = self.dec.inference(vq_emb, tgt_spk)[0, 0]
        return out.float().cpu().numpy()[:orig_len]
