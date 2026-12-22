"""vec2wav 2.0 (Single-Pass Prompted Discrete-Token Vocoder) implementation."""

from __future__ import annotations

import pickle
import sys
import types
from pathlib import Path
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


class _PurePyTorchVQWav2Vec(torch.nn.Module):
    """Exact fairseq vq-wav2vec_kmeans feature_extractor + KmeansVectorQuantizer without fairseq."""

    def __init__(self, ckpt_path: Path):
        super().__init__()

        class _StubNS(types.SimpleNamespace):
            def __setstate__(self, s):
                if isinstance(s, dict):
                    self.__dict__.update(s)

        class _Unp(pickle.Unpickler):
            def find_class(self, mod, name):
                return _StubNS if mod.startswith("fairseq") else super().find_class(mod, name)

        stub_mod = types.SimpleNamespace(
            __name__="pickle_stub",
            Unpickler=_Unp,
            load=lambda f, **kw: _Unp(f).load(),
            UnpicklingError=pickle.UnpicklingError,
        )
        d = torch.load(ckpt_path, map_location="cpu", weights_only=False, pickle_module=stub_mod)
        sd = d["model"]
        layers_spec = [(512, 10, 5), (512, 8, 4), (512, 4, 2), (512, 4, 2), (512, 4, 2), (512, 1, 1), (512, 1, 1), (512, 1, 1)]
        self.conv_layers = torch.nn.ModuleList()
        in_d = 1
        for dim, k, s in layers_spec:
            self.conv_layers.append(
                torch.nn.Sequential(
                    torch.nn.Conv1d(in_d, dim, kernel_size=k, stride=s, bias=False),
                    torch.nn.Dropout(0.0),
                    torch.nn.GroupNorm(1, dim, affine=True),
                    torch.nn.ReLU(),
                )
            )
            in_d = dim
        self.projection = torch.nn.Sequential(
            torch.nn.Conv1d(512, 512, kernel_size=1, groups=2, bias=False),
            torch.nn.GroupNorm(2, 512, affine=True),
        )
        self.register_buffer("embedding", sd["vector_quantizer.embedding"].float())
        self.conv_layers.load_state_dict(
            {k[len("feature_extractor.conv_layers."):]: v for k, v in sd.items() if k.startswith("feature_extractor.conv_layers.")}
        )
        self.projection.load_state_dict(
            {k[len("vector_quantizer.projection."):]: v for k, v in sd.items() if k.startswith("vector_quantizer.projection.")}
        )

    def get_codebook(self) -> np.ndarray:
        cb = self.embedding.squeeze(1).cpu().numpy()
        return np.stack([cb, cb], axis=0)

    @torch.inference_mode()
    def extract(self, wav16: np.ndarray, device: torch.device) -> torch.Tensor:
        x = torch.from_numpy(wav16).float().unsqueeze(0).unsqueeze(0).to(device)
        for blk in self.conv_layers:
            x = blk(x)
        ze = self.projection(x)
        T = ze.shape[2]
        ze_ = ze.view(1, 2, 256, T).permute(0, 3, 1, 2).reshape(T * 2, 256)
        cb = self.embedding.squeeze(1)
        dists = ze_.pow(2).sum(dim=-1, keepdim=True) + cb.pow(2).sum(dim=-1).unsqueeze(0) - 2.0 * (ze_ @ cb.T)
        return dists.argmin(dim=-1).reshape(T, 2)


class Vec2Wav2Implementation(BaseVCImplementation):
    SPEC = ImplementationSpec(
        key="vec2wav2",
        display_name="vec2wav 2.0",
        paradigm="Single-Pass Prompted Discrete-Token Vocoder",
        native_sr=24000,
        streaming="Offline (1-pass Conformer + BigVGAN)",
        repo_url="https://github.com/cantabile-kwok/vec2wav2.0.git",
        commit="60ce3de1c9a153c2f5cd6cafc35a1f72883ae5be",
        weights_hint="vec2wav2/{vq-wav2vec_kmeans.pt,config.yml,generator.ckpt} + wavlm_large/WavLM-Large.pt",
        default_params_m=63.2,
        paper="Guo et al., vec2wav 2.0: Advancing Voice Conversion via Discrete Token Vocoders (2024)",
    )

    def setup(self) -> None:
        import scipy.signal
        import scipy.signal.windows
        import yaml

        scipy.signal.kaiser = scipy.signal.windows.kaiser
        if "distutils" not in sys.modules:
            from packaging.version import Version as LooseVersion

            dm = types.ModuleType("distutils")
            dv = types.ModuleType("distutils.version")
            dv.LooseVersion = LooseVersion
            dm.version = dv
            sys.modules["distutils"] = dm
            sys.modules["distutils.version"] = dv

        repo = self.resolve_repo("vec2wav2.0")
        ensure_sys_path(repo)
        if "kaldiio" not in sys.modules:
            km = types.ModuleType("kaldiio")
            km.WriteHelper = None
            sys.modules["kaldiio"] = km

        from vec2wav2.ssl_models.wavlm_extractor import Extractor as WavLMExtractor
        from vec2wav2.utils.utils import idx2vec, load_feat_codebook, load_model

        self._idx2vec = idx2vec
        self.tok = _PurePyTorchVQWav2Vec(self.resolve_weight("vec2wav2/vq-wav2vec_kmeans.pt")).to(self.torch_device).eval()
        self.feat_codebook, self.feat_codebook_numgroups = load_feat_codebook(self.tok.get_codebook(), str(self.torch_device))
        self.prompt_ext = WavLMExtractor(str(self.resolve_weight("wavlm_large/WavLM-Large.pt")), device=str(self.torch_device), output_layer=6)

        cfg = yaml.load(open(self.resolve_weight("vec2wav2/config.yml")), Loader=yaml.Loader)
        self.native_sr = int(cfg["sampling_rate"])
        self.model = load_model(str(self.resolve_weight("vec2wav2/generator.ckpt")), cfg)
        self.model.backend.remove_weight_norm()
        self.model = self.model.to(self.torch_device).eval()

        self.params_breakdown = {
            "generator_m": round(nparams_m(self.model), 2),
            "vqw2v_m": round(nparams_m(self.tok), 2),
            "wavlm_m": round(nparams_m(self.prompt_ext.model), 2),
            "total_m": round(nparams_m(self.model) + nparams_m(self.tok), 2),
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
            raise ValueError("[vec2wav2] Zero-shot conversion requires target_ref_wav.")
        cache_key = (target_speaker, len(target_ref_native), float(target_ref_native[:16].sum()))
        prompt = self._ref_cache.get(cache_key)
        if prompt is None:
            ref16 = resample_mono(target_ref_native, self.native_sr, 16000)
            prompt = self.prompt_ext.extract(ref16).unsqueeze(0).to(self.torch_device)
            self._ref_cache[cache_key] = prompt

        w16 = resample_mono(wav_native, self.native_sr, 16000)
        vq_idx = self.tok.extract(w16, self.torch_device).long()
        vqvec = self._idx2vec(self.feat_codebook, vq_idx, self.feat_codebook_numgroups).unsqueeze(0)
        out = self.model.inference(vqvec, prompt)[-1].view(-1)
        return out.float().cpu().numpy()
