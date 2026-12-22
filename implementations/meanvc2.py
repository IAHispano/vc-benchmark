"""MeanVC 2 (1-NFE & 3-NFE Causal Streaming MeanFlow DiT + Vocos) implementations."""

from __future__ import annotations

import json
import os
import sys
import types
from typing import Any, Dict, Optional

import numpy as np
import torch

from implementations.base import BaseVCImplementation, ImplementationSpec, ensure_sys_path, nparams_m


class MeanVC2Implementation(BaseVCImplementation):
    SPEC = ImplementationSpec(
        key="meanvc2_1nfe",
        display_name="MeanVC 2 (1-NFE)",
        paradigm="1-NFE Causal MeanFlow DiT + Vocos (40+40 ms)",
        native_sr=16000,
        streaming="Causal 40 ms chunk + 40 ms lookahead",
        repo_url="https://github.com/ASLP-lab/MeanVC2.git",
        commit="13acf84c1bf135ea5edad9c245b345289b06b33e",
        weights_hint="meanvc2/{fastu2pp_80ms.pt,vocos.pt,meanvc2_40ms_40ms.safetensors,wavlm_large_finetune.pth}",
        default_params_m=15.3,
        paper="ASLP-Lab, MeanVC 2: Real-Time Streaming Voice Conversion via MeanFlow (2025)",
    )

    def __init__(self, name: Optional[str] = None, cfg: Optional[Dict[str, Any]] = None, device: str = "cuda"):
        super().__init__(name=name, cfg=cfg, device=device)
        self.steps = int(self.cfg.get("steps", 1))

    def setup(self) -> None:
        m2_repo = self.resolve_repo("MeanVC2")
        p_src = types.ModuleType("src")
        p_src.__path__ = [str(m2_repo / "src")]
        p_mod = types.ModuleType("src.model")
        p_mod.__path__ = [str(m2_repo / "src/model")]
        sys.modules["src"] = p_src
        sys.modules["src.model"] = p_mod
        ensure_sys_path(m2_repo)
        ensure_sys_path(m2_repo / "src/infer")

        old_cwd = os.getcwd()
        os.chdir(str(m2_repo))
        try:
            from dit_kvcache import DiT
            from preprocess.models.ecapa_tdnn import ECAPA_TDNN_SMALL
            from src.model.utils import load_checkpoint as m2_load

            self.asr = torch.jit.load(str(self.resolve_weight("meanvc2/fastu2pp_80ms.pt")), map_location="cpu").eval()
            self.vocos = torch.jit.load(str(self.resolve_weight("meanvc2/vocos.pt")), map_location=self.torch_device).eval()
            cfg = json.loads((m2_repo / "src/config/config_40ms_40ms.json").read_text())
            self.vc = DiT(**cfg["model"]).to(self.torch_device)
            self.vc = m2_load(
                self.vc, str(self.resolve_weight("meanvc2/meanvc2_40ms_40ms.safetensors")),
                device=str(self.torch_device), use_ema=True,
            ).float().eval()

            self.spk_model = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large")
            sd = torch.load(str(self.resolve_weight("meanvc2/wavlm_large_finetune.pth")), map_location="cpu", weights_only=False)
            self.spk_model.load_state_dict(sd["model"], strict=False)
            self.spk_model = self.spk_model.to(self.torch_device).eval()

            self.params_breakdown = {
                "generator_m": round(nparams_m(self.vc) + nparams_m(self.vocos), 2),
                "vc_dit_m": round(nparams_m(self.vc), 2),
                "vocos_m": round(nparams_m(self.vocos), 2),
                "asr_m": round(nparams_m(self.asr), 2),
                "spk_m": round(nparams_m(self.spk_model), 2),
                "total_m": round(nparams_m(self.vc) + nparams_m(self.vocos) + nparams_m(self.asr), 2),
            }
            self._ref_cache = {}
        finally:
            os.chdir(old_cwd)

    @torch.inference_mode()
    def convert_at_native_sr(
        self,
        wav_native: np.ndarray,
        target_ref_native: Optional[np.ndarray] = None,
        target_speaker: Optional[str] = None,
        pitch_shift: float = 0.0,
    ) -> np.ndarray:
        import torchaudio.compliance.kaldi as kaldi

        if target_ref_native is None:
            raise ValueError(f"[{self.SPEC.key}] Zero-shot conversion requires target_ref_wav.")
        cache_key = (target_speaker, len(target_ref_native), float(target_ref_native[:16].sum()))
        spk_emb = self._ref_cache.get(cache_key)
        if spk_emb is None:
            w = torch.from_numpy(target_ref_native).unsqueeze(0).float().to(self.torch_device)
            spk_emb = self.spk_model(w).squeeze().unsqueeze(0).detach()
            self._ref_cache[cache_key] = spk_emb

        wav_t = torch.from_numpy(wav_native * 32768.0).unsqueeze(0)
        fbanks = kaldi.fbank(
            wav_t, frame_length=25, frame_shift=10, snip_edges=True,
            num_mel_bins=80, energy_floor=0.0, dither=0.0, sample_frequency=16000,
        ).squeeze(0)

        window, stride, offset, offset_step, req_cache = 11, 8, 4, 2, 4
        att_cache = torch.zeros(6, 4, req_cache, 128)
        cnn_cache = torch.zeros(6, 1, 256, 8)
        bns, i, T = [], 0, fbanks.shape[0]
        while i + window <= T:
            fb = fbanks[i : i + window].unsqueeze(0)
            out, att_cache, cnn_cache = self.asr(
                fb, torch.tensor(offset, dtype=torch.int64),
                torch.tensor(req_cache, dtype=torch.int64), att_cache, cnn_cache,
            )
            bns.append(out.squeeze(0).detach())
            offset += offset_step
            i += stride
        if not bns:
            return np.zeros(len(wav_native), dtype=np.float32)

        bn = torch.cat(bns, dim=0).to(self.torch_device).unsqueeze(0).transpose(1, 2)
        bn_t = torch.nn.functional.interpolate(bn, size=int(bn.shape[2] * 4), mode="linear", align_corners=True).transpose(1, 2)

        chunk_size, block_size = 4, 4
        timesteps = torch.linspace(1.0, 0.0, self.steps + 1, device=self.torch_device)
        seq_len = bn_t.shape[1]
        num_chunks = (seq_len + chunk_size - 1) // chunk_size
        x_pred_collect, off, kv_cache = [], 0, None
        noise = torch.randn(1, seq_len, 80, device=self.torch_device, dtype=bn_t.dtype)

        for cid in range(num_chunks):
            st = cid * chunk_size
            mid = min(st + chunk_size, seq_len)
            en = min(mid + block_size, seq_len)
            curr_len = mid - st
            cond_in = torch.cat([bn_t[:, st:mid], bn_t[:, mid:en]], dim=1)
            x = noise[:, st:en]
            for s_i in range(self.steps):
                t_v, r_v = timesteps[s_i], timesteps[s_i + 1]
                t_t = torch.full((1,), t_v, device=self.torch_device)
                r_t = torch.full((1,), r_v, device=self.torch_device)
                u, tmp_kv = self.vc(
                    x, t_t, r_t, cache=None, cond=cond_in, spks=spk_emb,
                    offset=off, is_inference=True, kv_cache=kv_cache,
                )
                x = x - (t_v - r_v) * u
            kv_cache = tmp_kv
            x_pred_collect.append(x[:, :curr_len])
            off += curr_len

        mel = (torch.cat(x_pred_collect, dim=1).transpose(1, 2) + 1.0) / 2.0
        return self.vocos.decode(mel).squeeze().float().cpu().numpy()


class MeanVC2ThreeNFEImplementation(MeanVC2Implementation):
    SPEC = ImplementationSpec(
        key="meanvc2_3nfe",
        display_name="MeanVC 2 (3-NFE)",
        paradigm="3-NFE Causal MeanFlow DiT + Vocos (40+40 ms)",
        native_sr=16000,
        streaming="Causal 40 ms chunk + 40 ms lookahead",
        repo_url="https://github.com/ASLP-lab/MeanVC2.git",
        commit="13acf84c1bf135ea5edad9c245b345289b06b33e",
        weights_hint="meanvc2/{fastu2pp_80ms.pt,vocos.pt,meanvc2_40ms_40ms.safetensors,wavlm_large_finetune.pth}",
        default_params_m=15.3,
        paper="ASLP-Lab, MeanVC 2: Real-Time Streaming Voice Conversion via MeanFlow (2025)",
    )

    def __init__(self, name: Optional[str] = None, cfg: Optional[Dict[str, Any]] = None, device: str = "cuda"):
        cfg = dict(cfg or {})
        cfg.setdefault("steps", 3)
        super().__init__(name=name, cfg=cfg, device=device)
