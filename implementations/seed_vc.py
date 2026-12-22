"""Seed-VC (Speech 22.05 kHz & Singing F0 44.1 kHz, 25-step Flow-Matching DiT + BigVGAN v2)."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from implementations.base import BaseVCImplementation, ImplementationSpec, ensure_sys_path, nparams_m


class SeedVCSpeechImplementation(BaseVCImplementation):
    SPEC = ImplementationSpec(
        key="seed_vc_speech",
        display_name="Seed-VC Speech (22k, 25 ODE)",
        paradigm="Flow-Matching U-ViT DiT + BigVGAN v2",
        native_sr=22050,
        streaming="Offline / long-window chunked (25 ODE steps)",
        repo_url="https://github.com/Plachtaa/seed-vc.git",
        commit="51383efd921027683c89e5348211d3ff12ac2a8",
        weights_hint="seed_vc/DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth + config YAML + BigVGAN v2",
        default_params_m=285.0,
        paper="Liu, Zero-Shot Voice Conversion with Diffusion Transformers (Seed-VC, 2024)",
    )

    f0_condition: bool = False

    def __init__(self, name: Optional[str] = None, cfg: Optional[Dict[str, Any]] = None, device: str = "cuda"):
        super().__init__(name=name, cfg=cfg, device=device)
        self.fp16 = self.torch_device.type == "cuda"
        self.diffusion_steps = int(self.cfg.get("diffusion_steps", os.environ.get("SEED_VC_STEPS", "25")))
        self.cfg_rate = float(self.cfg.get("cfg_rate", 0.7))

    def setup(self) -> None:
        if (self.deps_dir / "dac").is_dir() and "dac" not in sys.modules:
            p_dac = types.ModuleType("dac")
            p_dac.__path__ = [str(self.deps_dir / "dac")]
            p_nn = types.ModuleType("dac.nn")
            p_nn.__path__ = [str(self.deps_dir / "dac/nn")]
            sys.modules["dac"] = p_dac
            sys.modules["dac.nn"] = p_nn

        seed_repo = self.resolve_repo("seed-vc")
        ensure_sys_path(seed_repo)
        old_cwd = os.getcwd()
        os.chdir(str(seed_repo))
        try:
            import yaml
            from huggingface_hub import snapshot_download
            from modules.audio import mel_spectrogram
            from modules.bigvgan import bigvgan
            from modules.bigvgan.env import AttrDict
            from modules.campplus.DTDNN import CAMPPlus
            from modules.commons import build_model, load_checkpoint, recursive_munch
            from transformers import AutoFeatureExtractor, WhisperModel

            if not self.f0_condition:
                ckpt_path = self.resolve_weight("seed_vc/DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth", "checkpoint_path")
                cfg_path = self.resolve_weight("seed_vc/config_dit_mel_seed_uvit_whisper_small_wavenet.yml", "config_path")
            else:
                ckpt_path = self.resolve_weight("seed_vc/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth", "checkpoint_path")
                cfg_path = self.resolve_weight("seed_vc/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml", "config_path")

            cfg = yaml.safe_load(open(cfg_path, "r"))
            mp = recursive_munch(cfg["model_params"])
            mp.dit_type = "DiT"
            self.native_sr = int(cfg["preprocess_params"]["sr"])
            self.hop_length = int(cfg["preprocess_params"]["spect_params"]["hop_length"])

            model = build_model(mp, stage="DiT")
            model, _, _, _ = load_checkpoint(model, None, str(ckpt_path), load_only_params=True, ignore_modules=[], is_distributed=False)
            for k in model:
                model[k].eval().to(self.torch_device)
            model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
            self.model = model

            self.campplus = CAMPPlus(feat_dim=80, embedding_size=192)
            self.campplus.load_state_dict(torch.load(str(seed_repo / "campplus_cn_common.bin"), map_location="cpu", weights_only=False))
            self.campplus = self.campplus.eval().to(self.torch_device)

            bvg_dir = Path(snapshot_download(mp.vocoder.name, local_files_only=bool(os.environ.get("HF_HUB_OFFLINE"))))
            h = AttrDict(json.loads((bvg_dir / "config.json").read_text()))
            self.vocoder = bigvgan.BigVGAN(h, use_cuda_kernel=False)
            sd = torch.load(bvg_dir / "bigvgan_generator.pt", map_location="cpu", weights_only=False)
            self.vocoder.load_state_dict(sd["generator"])
            self.vocoder.remove_weight_norm()
            self.vocoder = self.vocoder.eval().to(self.torch_device)

            wh_dtype = torch.float16 if self.fp16 else torch.float32
            local_only = bool(os.environ.get("HF_HUB_OFFLINE"))
            self.whisper = WhisperModel.from_pretrained(mp.speech_tokenizer.name, torch_dtype=wh_dtype, local_files_only=local_only).to(self.torch_device).eval()
            del self.whisper.decoder
            self.whisper_fe = AutoFeatureExtractor.from_pretrained(mp.speech_tokenizer.name, local_files_only=local_only)

            self.f0_fn = None
            if self.f0_condition:
                from modules.rmvpe import RMVPE

                rmvpe_path = self.resolve_weight("predictors/rmvpe.pt", "rmvpe_path")
                rmvpe = RMVPE(str(rmvpe_path), is_half=False, device=str(self.torch_device))
                self.f0_fn = rmvpe.infer_from_audio

            mel_args = {
                "n_fft": cfg["preprocess_params"]["spect_params"]["n_fft"],
                "win_size": cfg["preprocess_params"]["spect_params"]["win_length"],
                "hop_size": self.hop_length,
                "num_mels": cfg["preprocess_params"]["spect_params"]["n_mels"],
                "sampling_rate": self.native_sr,
                "fmin": cfg["preprocess_params"]["spect_params"].get("fmin", 0),
                "fmax": None if cfg["preprocess_params"]["spect_params"].get("fmax", "None") == "None" else 8000,
                "center": False,
            }
            self.to_mel = lambda x: mel_spectrogram(x, **mel_args)

            dit_m = sum(nparams_m(self.model[k]) for k in self.model)
            bvg_m = nparams_m(self.vocoder)
            wh_m = nparams_m(self.whisper.encoder)
            cp_m = nparams_m(self.campplus)
            self.params_breakdown = {
                "generator_m": round(dit_m + bvg_m, 2),
                "dit_m": round(dit_m, 2),
                "vocoder_m": round(bvg_m, 2),
                "encoder_m": round(wh_m, 2),
                "spk_m": round(cp_m, 2),
                "total_m": round(dit_m + bvg_m + wh_m + cp_m, 2),
            }
            self._ref_cache = {}
        finally:
            os.chdir(old_cwd)

    @torch.inference_mode()
    def _semantic_fn(self, waves_16k: torch.Tensor) -> torch.Tensor:
        ori_inputs = self.whisper_fe([waves_16k.squeeze(0).cpu().numpy()], sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        ori_in = self.whisper._mask_input_features(ori_inputs.input_features, attention_mask=ori_inputs.attention_mask).to(self.torch_device)
        out = self.whisper.encoder(ori_in.to(self.whisper.encoder.dtype), return_dict=True)
        return out.last_hidden_state.to(torch.float32)[:, : waves_16k.size(-1) // 320 + 1]

    @staticmethod
    def _crossfade(c1: np.ndarray, c2: np.ndarray, overlap: int) -> np.ndarray:
        fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
        fade_in = np.cos(np.linspace(0, np.pi / 2, overlap))[::-1] ** 2
        out = c2.copy()
        n = min(len(out), overlap)
        out[:n] = out[:n] * fade_in[:n] + c1[-overlap:][:n] * fade_out[:n]
        return out

    @torch.inference_mode()
    def _get_prompt(self, ref_wav: np.ndarray, target_speaker: Optional[str]):
        import torchaudio

        cache_key = (target_speaker, len(ref_wav), float(ref_wav[:16].sum()))
        if cache_key in self._ref_cache:
            return self._ref_cache[cache_key]

        ref_t = torch.from_numpy(ref_wav[: self.native_sr * 10]).unsqueeze(0).float().to(self.torch_device)
        ref_16k = torchaudio.functional.resample(ref_t, self.native_sr, 16000)
        s_ori = self._semantic_fn(ref_16k)
        mel2 = self.to_mel(ref_t)
        target2_len = torch.LongTensor([mel2.size(2)]).to(self.torch_device)
        feat2 = torchaudio.compliance.kaldi.fbank(ref_16k, num_mel_bins=80, dither=0, sample_frequency=16000)
        style2 = self.campplus((feat2 - feat2.mean(dim=0, keepdim=True)).unsqueeze(0))
        f0_ori = torch.from_numpy(self.f0_fn(ref_16k[0], thred=0.03)).to(self.torch_device)[None] if self.f0_condition else None
        prompt_cond, *_ = self.model.length_regulator(s_ori, ylens=target2_len, n_quantizers=3, f0=f0_ori)
        val = (mel2, style2, prompt_cond)
        self._ref_cache[cache_key] = val
        return val

    @torch.inference_mode()
    def convert_at_native_sr(
        self,
        wav_native: np.ndarray,
        target_ref_native: Optional[np.ndarray] = None,
        target_speaker: Optional[str] = None,
        pitch_shift: float = 0.0,
    ) -> np.ndarray:
        import torchaudio

        if target_ref_native is None:
            raise ValueError(f"[{self.SPEC.key}] Zero-shot conversion requires target_ref_wav.")
        mel2, style2, prompt_condition = self._get_prompt(target_ref_native, target_speaker)

        src_t = torch.from_numpy(wav_native).unsqueeze(0).float().to(self.torch_device)
        src_16k = torchaudio.functional.resample(src_t, self.native_sr, 16000)
        if src_16k.size(-1) <= 16000 * 30:
            s_alt = self._semantic_fn(src_16k)
        else:
            s_list, buf, pos = [], None, 0
            while pos < src_16k.size(-1):
                chunk = src_16k[:, pos : pos + 16000 * 30] if buf is None else torch.cat([buf, src_16k[:, pos : pos + 16000 * 25]], dim=-1)
                sc = self._semantic_fn(chunk)
                s_list.append(sc if pos == 0 else sc[:, 250:])
                buf = chunk[:, -16000 * 5 :]
                pos += 30 * 16000 if pos == 0 else chunk.size(-1) - 16000 * 5
            s_alt = torch.cat(s_list, dim=1)

        mel = self.to_mel(src_t)
        target_len = torch.LongTensor([mel.size(2)]).to(self.torch_device)
        f0_alt = None
        if self.f0_condition:
            f0_np = self.f0_fn(src_16k[0], thred=0.03)
            if pitch_shift != 0.0:
                f0_np = np.where(f0_np > 1.0, f0_np * (2.0 ** (pitch_shift / 12.0)), 0.0)
            f0_alt = torch.from_numpy(f0_np).to(self.torch_device)[None]

        cond, *_ = self.model.length_regulator(s_alt, ylens=target_len, n_quantizers=3, f0=f0_alt)
        max_src_win = (self.native_sr // self.hop_length) * 30 - mel2.size(2)
        overlap_frames, overlap_wav = 16, 16 * self.hop_length
        processed, chunks, prev_chunk = 0, [], None
        while processed < cond.size(1):
            c_chunk = cond[:, processed : processed + max_src_win]
            is_last = processed + max_src_win >= cond.size(1)
            cat_cond = torch.cat([prompt_condition, c_chunk], dim=1)
            with torch.autocast(device_type=self.torch_device.type, dtype=torch.float16 if self.fp16 else torch.float32, enabled=self.fp16):
                vc_mel = self.model.cfm.inference(
                    cat_cond, torch.LongTensor([cat_cond.size(1)]).to(self.torch_device),
                    mel2, style2, None, self.diffusion_steps, inference_cfg_rate=self.cfg_rate,
                )
                vc_mel = vc_mel[:, :, mel2.size(-1) :]
            w_np = self.vocoder(vc_mel.float()).squeeze().cpu().numpy()
            if w_np.ndim == 0:
                w_np = w_np[None]
            if processed == 0:
                if is_last:
                    chunks.append(w_np)
                    break
                chunks.append(w_np[:-overlap_wav])
                prev_chunk = w_np[-overlap_wav:]
            elif is_last:
                chunks.append(self._crossfade(prev_chunk, w_np, overlap_wav))
                break
            else:
                chunks.append(self._crossfade(prev_chunk, w_np[:-overlap_wav], overlap_wav))
                prev_chunk = w_np[-overlap_wav:]
            processed += vc_mel.size(2) - overlap_frames
        return np.concatenate(chunks).astype(np.float32)


class SeedVCSingingImplementation(SeedVCSpeechImplementation):
    SPEC = ImplementationSpec(
        key="seed_vc_singing",
        display_name="Seed-VC Singing (44.1k, 25 ODE)",
        paradigm="F0-Cond. Flow-Matching DiT + BigVGAN v2",
        native_sr=44100,
        streaming="Offline / long-window chunked (25 ODE steps)",
        repo_url="https://github.com/Plachtaa/seed-vc.git",
        commit="51383efd921027683c89e5348211d3ff12ac2a8",
        weights_hint="seed_vc/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth + config YAML + RMVPE + BigVGAN v2 44k",
        default_params_m=315.0,
        paper="Liu, Zero-Shot Voice Conversion with Diffusion Transformers (Seed-VC, 2024)",
    )

    f0_condition: bool = True
