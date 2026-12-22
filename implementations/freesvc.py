"""FreeSVC (SPIN + RMVPE + VITS + HiFi-GAN Multilingual Zero-Shot SVC) implementation."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys
import tempfile
import types
from typing import Optional

import numpy as np
import soundfile as sf
import torch

from implementations.base import (
    BaseVCImplementation,
    ImplementationSpec,
    ensure_sys_path,
    nparams_m,
    resample_mono,
)


class FreeSVCImplementation(BaseVCImplementation):
    SPEC = ImplementationSpec(
        key="freesvc",
        display_name="FreeSVC",
        paradigm="SPIN + RMVPE + VITS + HiFi-GAN (Multilingual SVC)",
        native_sr=24000,
        streaming="Offline (1-pass SPIN + VITS)",
        repo_url="https://github.com/freds0/free-svc.git",
        commit="79fb57361287c52fa1b7900517a98e40a241d3d3",
        weights_hint="free_svc/G_00014_0225000.pth + rmvpe.pt (cfg['rmvpe_path'])",
        default_params_m=168.4,
        paper="Ferreira et al., FreeSVC: Towards Zero-Shot Multilingual Singing Voice Conversion (2025)",
    )

    def setup(self) -> None:
        import yaml
        from transformers import HubertModel  # noqa: F401 - initialize transformers before any torchvision stub

        if self.torch_device.type == "cpu":
            torch.Tensor.cuda = lambda s, *a, **kw: s
            torch.nn.Module.cuda = lambda s, *a, **kw: s

        class _PLMod(torch.nn.Module):
            def save_hyperparameters(self, *a, **kw):
                pass

        class _DummyObj:
            def __init__(self, *a, **kw):
                pass

        pl = types.ModuleType("pytorch_lightning")
        pl.LightningModule = _PLMod
        pl_log = types.ModuleType("pytorch_lightning.loggers")
        pl_log.WandbLogger = _DummyObj
        pl_w = types.ModuleType("pytorch_lightning.loggers.wandb")
        pl_w.WandbLogger = _DummyObj
        sys.modules["pytorch_lightning"] = pl
        sys.modules["pytorch_lightning.loggers"] = pl_log
        sys.modules["pytorch_lightning.loggers.wandb"] = pl_w
        _stubbed_tv = False
        if "torchvision" not in sys.modules and importlib.util.find_spec("torchvision") is None:
            tv = types.ModuleType("torchvision")
            tv.__path__ = []
            tv.__spec__ = importlib.machinery.ModuleSpec("torchvision", None, is_package=True)
            sys.modules["torchvision"] = tv
            _stubbed_tv = True
        for mod, attrs in [
            ("models.ssl_singer_identity", {"__path__": []}),
            ("models.ssl_singer_identity.singer_identity", {"load_model": None}),
            ("models.clova", {"__path__": []}),
            ("models.clova.models", {"__path__": []}),
            ("models.clova.models.RawNet3", {"MainModel": None}),
            ("models.clova.SpeakerNet", {"SpeakerNet": None}),
        ]:
            m = types.ModuleType(mod)
            for k, v in attrs.items():
                setattr(m, k, v)
            sys.modules[mod] = m

        fs_repo = self.resolve_repo("free-svc")
        ensure_sys_path(fs_repo)
        old_cwd = os.getcwd()
        orig_torch_load = torch.load
        torch.load = lambda *a, **kw: orig_torch_load(*a, **{**kw, "weights_only": False})
        os.chdir(str(fs_repo))
        try:
            import utils as fs_utils
            from models import SynthesizerTrn as FS_Synth

            c_base = yaml.safe_load(open("configs/config.yaml"))
            c_over = yaml.safe_load(open("configs/config-online-spin-language-emb.yaml"))
            for sect in ("data", "model"):
                c_base[sect].update(c_over.get(sect, {}))
            c_base["model"]["device"] = str(self.torch_device)
            self.hps = fs_utils.HParams(**c_base)
            self.native_sr = int(self.hps.data.sampling_rate)
            self.lang2id = dict(self.hps.data.lang2id)

            self.net_g = FS_Synth(
                self.hps.data.filter_length // 2 + 1,
                self.hps.train.segment_size // self.hps.data.hop_length,
                **self.hps.model,
                config=self.hps,
            ).to(self.torch_device).eval()
            fs_utils.load_checkpoint(str(self.resolve_weight("free_svc/G_00014_0225000.pth", "checkpoint_path")), self.net_g, None, True)

            seed_repo = self.resolve_repo("seed-vc")
            spec_r = importlib.util.spec_from_file_location("_seed_rmvpe", str(seed_repo / "modules/rmvpe.py"))
            mod_r = importlib.util.module_from_spec(spec_r)
            spec_r.loader.exec_module(mod_r)
            rmvpe_path = self.resolve_weight("predictors/rmvpe.pt", "rmvpe_path")
            self._rmvpe = mod_r.RMVPE(str(rmvpe_path), is_half=False, device=str(self.torch_device))

            tot_m = nparams_m(self.net_g)
            c_m = nparams_m(self.net_g.c_model)
            s_m = nparams_m(self.net_g.speaker_encoder)
            self.params_breakdown = {
                "generator_m": round(tot_m - c_m - s_m, 2),
                "spin_m": round(c_m, 2),
                "spk_m": round(s_m, 2),
                "total_m": round(tot_m, 2),
            }
            self._ref_cache = {}
        finally:
            torch.load = orig_torch_load
            if _stubbed_tv:
                sys.modules.pop("torchvision", None)
            os.chdir(old_cwd)

    @torch.inference_mode()
    def convert_at_native_sr(
        self,
        wav_native: np.ndarray,
        target_ref_native: Optional[np.ndarray] = None,
        target_speaker: Optional[str] = None,
        pitch_shift: float = 0.0,
    ) -> np.ndarray:
        if target_ref_native is None:
            raise ValueError("[freesvc] Zero-shot conversion requires target_ref_wav.")
        cache_key = (target_speaker, len(target_ref_native), float(target_ref_native[:16].sum()))
        g_tgt = self._ref_cache.get(cache_key)
        if g_tgt is None:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tf:
                sf.write(tf.name, target_ref_native, self.native_sr)
                g_tgt = self.net_g.speaker_encoder.get_speaker_embedding(tf.name).to(self.torch_device).unsqueeze(-1)
            self._ref_cache[cache_key] = g_tgt

        wav16 = resample_mono(wav_native, self.native_sr, 16000)
        pitch = self._rmvpe.infer_from_audio(wav16, thred=0.03)
        if pitch_shift != 0.0:
            pitch = np.where(pitch > 1.0, pitch * (2.0 ** (pitch_shift / 12.0)), 0.0)
        pitch = np.clip(pitch, 0.0, 1100.0)
        z_len = max(1, round(len(wav_native) / self.hps.data.hop_length))
        pitch_t = torch.nn.functional.interpolate(
            torch.from_numpy(pitch.astype(np.float32)).unsqueeze(0).unsqueeze(0),
            size=z_len,
            mode="nearest",
        ).to(self.torch_device)
        wav_t = torch.from_numpy(wav_native).float().unsqueeze(0).unsqueeze(0).to(self.torch_device)
        lang_key = str(self.cfg.get("language", "english")).lower()
        lang_id = torch.tensor([self.lang2id.get(lang_key, self.lang2id["english"])], device=self.torch_device)
        out = self.net_g.voice_conversion(
            c_src=None, y_src=wav_t, y_tgt=None, g_tgt=g_tgt,
            mel_tgt=None, c_lengths=None, pitch_tgt=pitch_t, lang_id_src=lang_id,
        )[0, 0]
        return out.float().cpu().numpy()
