"""kNN-VC (Non-Parametric WavLM-L6 k-NN + Prematched HiFi-GAN) implementation."""

from __future__ import annotations

import json
from typing import Optional

import numpy as np
import torch

from implementations.base import BaseVCImplementation, ImplementationSpec, ensure_sys_path, nparams_m


class KNNVCImplementation(BaseVCImplementation):
    SPEC = ImplementationSpec(
        key="knn_vc",
        display_name="kNN-VC",
        paradigm="Non-Parametric k-NN (WavLM-L6 + HiFi-GAN)",
        native_sr=16000,
        streaming="Offline (non-causal WavLM + full-pool k-NN)",
        repo_url="https://github.com/bshall/knn-vc.git",
        commit="c616845c4e309e24d5927f15adbdf277a3d65358",
        weights_hint="knn_vc/prematch_g_02500000.pt + wavlm_large/WavLM-Large.pt",
        default_params_m=330.6,
        paper="Baas et al., Voice Conversion With Just Nearest Neighbors (Interspeech 2023)",
    )

    def setup(self) -> None:
        repo = self.resolve_repo("knn-vc")
        ensure_sys_path(repo)
        from hifigan.models import Generator as HiFiGAN
        from hifigan.utils import AttrDict
        from matcher import KNeighborsVC
        from wavlm.WavLM import WavLM, WavLMConfig

        wl_ckpt = torch.load(self.resolve_weight("wavlm_large/WavLM-Large.pt", "wavlm_path"), map_location="cpu", weights_only=False)
        wavlm = WavLM(WavLMConfig(wl_ckpt["cfg"]))
        wavlm.load_state_dict(wl_ckpt["model"])
        wavlm = wavlm.to(self.torch_device).eval()

        hfg_cfg = AttrDict(json.loads((repo / "hifigan/config_v1_wavlm.json").read_text()))
        hfg = HiFiGAN(hfg_cfg)
        hfg_sd = torch.load(self.resolve_weight("knn_vc/prematch_g_02500000.pt", "checkpoint_path"), map_location="cpu", weights_only=False)
        hfg.load_state_dict(hfg_sd["generator"])
        hfg.remove_weight_norm()
        hfg = hfg.to(self.torch_device).eval()

        self.native_sr = int(hfg_cfg.sampling_rate)
        self.matcher = KNeighborsVC(wavlm, hfg, hfg_cfg, device=str(self.torch_device))
        self.topk = int(self.cfg.get("topk", 4))
        self.params_breakdown = {
            "generator_m": round(nparams_m(hfg), 2),
            "wavlm_m": round(nparams_m(wavlm), 2),
            "total_m": round(nparams_m(hfg) + nparams_m(wavlm), 2),
        }
        self._pool_cache = {}

    @torch.inference_mode()
    def convert_at_native_sr(
        self,
        wav_native: np.ndarray,
        target_ref_native: Optional[np.ndarray] = None,
        target_speaker: Optional[str] = None,
        pitch_shift: float = 0.0,
    ) -> np.ndarray:
        if target_ref_native is None:
            raise ValueError("[knn_vc] Zero-shot conversion requires target_ref_wav.")
        cache_key = (target_speaker, len(target_ref_native), float(target_ref_native[:16].sum()))
        matching_set = self._pool_cache.get(cache_key)
        if matching_set is None:
            ref_t = torch.from_numpy(target_ref_native).unsqueeze(0)
            matching_set = self.matcher.get_features(ref_t, vad_trigger_level=0).to(self.torch_device)
            self._pool_cache[cache_key] = matching_set

        q = self.matcher.get_features(torch.from_numpy(wav_native).unsqueeze(0), vad_trigger_level=0)
        out = self.matcher.match(q, matching_set, topk=self.topk, tgt_loudness_db=None)
        return out.float().cpu().numpy()
