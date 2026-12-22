"""LinearVC (Training-Free Closed-Form Ridge SSL Projection + HiFi-GAN) implementation."""

from __future__ import annotations

import json
from typing import Optional

import numpy as np
import torch

from implementations.base import BaseVCImplementation, ImplementationSpec, ensure_sys_path, nparams_m


class LinearVCImplementation(BaseVCImplementation):
    SPEC = ImplementationSpec(
        key="linearvc",
        display_name="LinearVC",
        paradigm="Training-Free Linear SSL Projection + HiFi-GAN",
        native_sr=16000,
        streaming="Offline (WavLM-L6 + closed-form W)",
        repo_url="https://github.com/kamperh/linearvc.git",
        commit="d681fae1e59ab8f87aac9b9aca7f41697212051e",
        weights_hint="knn_vc/prematch_g_02500000.pt + wavlm_large/WavLM-Large.pt (uses knn-vc backbone)",
        default_params_m=330.6,
        paper="Kamper et al., LinearVC: Linear Regression for Voice Conversion (2025)",
    )

    def setup(self) -> None:
        repo = self.resolve_repo("knn-vc")
        ensure_sys_path(repo)
        from hifigan.models import Generator as HiFiGAN
        from hifigan.utils import AttrDict
        from matcher import KNeighborsVC, fast_cosine_dist
        from wavlm.WavLM import WavLM, WavLMConfig

        self._fast_cosine_dist = fast_cosine_dist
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
        self.ridge_lambda = float(self.cfg.get("ridge_lambda", 1e-2))
        self.params_breakdown = {
            "generator_m": round(nparams_m(hfg), 2),
            "wavlm_m": round(nparams_m(wavlm), 2),
            "total_m": round(nparams_m(hfg) + nparams_m(wavlm), 2),
        }
        self._pool_cache = {}

    def _fit_W(self, src_feats: torch.Tensor, target_pool: torch.Tensor) -> torch.Tensor:
        s = src_feats[:8192].to(self.torch_device)
        dists = self._fast_cosine_dist(s, target_pool, device=str(self.torch_device))
        best = dists.topk(k=1, largest=False, dim=-1)
        lin_tgt = target_pool[best.indices].mean(dim=1)
        X, Y = s.float(), lin_tgt.float()
        reg = self.ridge_lambda * torch.eye(X.shape[1], device=self.torch_device, dtype=torch.float32)
        return torch.linalg.solve(X.T @ X + reg, X.T @ Y)

    @torch.inference_mode()
    def convert_at_native_sr(
        self,
        wav_native: np.ndarray,
        target_ref_native: Optional[np.ndarray] = None,
        target_speaker: Optional[str] = None,
        pitch_shift: float = 0.0,
    ) -> np.ndarray:
        if target_ref_native is None:
            raise ValueError("[linearvc] Zero-shot conversion requires target_ref_wav.")
        cache_key = (target_speaker, len(target_ref_native), float(target_ref_native[:16].sum()))
        target_pool = self._pool_cache.get(cache_key)
        if target_pool is None:
            ref_t = torch.from_numpy(target_ref_native).unsqueeze(0)
            target_pool = self.matcher.get_features(ref_t, vad_trigger_level=0)[:8192].to(self.torch_device)
            self._pool_cache[cache_key] = target_pool

        q = self.matcher.get_features(torch.from_numpy(wav_native).unsqueeze(0), vad_trigger_level=0).to(self.torch_device)
        W = self._fit_W(q, target_pool)
        out = self.matcher.vocode((q @ W)[None]).cpu().squeeze()
        return out.float().numpy()
