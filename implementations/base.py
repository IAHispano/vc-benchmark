"""Shared base interface and provenance metadata for reproducible VC implementations."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import soundfile as sf
import soxr
import torch

from vc_benchmark.corpora import BENCH_SR
from vc_benchmark.runners import VCRunner


@dataclass(frozen=True)
class ImplementationSpec:
    """Reproducible specification & upstream provenance for a benchmarked VC algorithm."""

    key: str
    display_name: str
    paradigm: str
    native_sr: int
    streaming: str
    repo_url: str
    commit: str
    weights_hint: str
    default_params_m: float = float("nan")
    paper: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


def resample_mono(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Convert waveform to contiguous float32 mono at ``dst_sr`` using VHQ resampling."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=-1)
    if int(src_sr) != int(dst_sr):
        x = soxr.resample(x, int(src_sr), int(dst_sr), quality="VHQ")
    return np.ascontiguousarray(x, dtype=np.float32)


def load_mono(path: Path | str, sr: int) -> np.ndarray:
    """Read an audio file from disk as float32 mono resampled to ``sr``."""
    x, r = sf.read(str(path), dtype="float32", always_2d=True)
    return resample_mono(x.mean(axis=1), r, sr)


def nparams_m(module: torch.nn.Module) -> float:
    """Count parameters in millions."""
    return sum(p.numel() for p in module.parameters()) / 1e6


def ensure_sys_path(path: Path | str) -> None:
    """Prepend ``path`` to ``sys.path`` if not already present."""
    s = str(Path(path).expanduser().resolve())
    if s not in sys.path:
        sys.path.insert(0, s)


class BaseVCImplementation(VCRunner):
    """Base ``VCRunner`` for all pluggable algorithms in ``implementations/``.

    Subclasses define ``SPEC: ImplementationSpec`` and implement ``setup()`` and
    ``convert_at_native_sr(wav_native, target_ref_native, target_speaker, pitch_shift)``.
    All resampling to/from ``BENCH_SR`` (48 kHz) and clipping are handled uniformly here.
    """

    SPEC: ImplementationSpec

    def __init__(self, name: Optional[str] = None, cfg: Optional[Dict[str, Any]] = None, device: str = "cuda"):
        cfg = dict(cfg or {})
        super().__init__(name or self.SPEC.display_name, cfg, device=device)
        self.torch_device = torch.device(device)
        self.repos_dir = Path(
            cfg.get("repos_dir") or os.environ.get("VC_BENCH_REPOS_DIR", "repos")
        ).expanduser()
        self.weights_dir = Path(
            cfg.get("weights_dir") or os.environ.get("VC_BENCH_WEIGHTS_DIR", "weights")
        ).expanduser()
        self.deps_dir = Path(
            cfg.get("deps_dir") or os.environ.get("VC_BENCH_DEPS_DIR", "deps")
        ).expanduser()
        self.native_sr: int = int(cfg.get("native_sr", self.SPEC.native_sr))
        self.params_breakdown: Dict[str, float] = {}

    def resolve_repo(self, subdir: str) -> Path:
        p = Path(self.cfg.get("repo_path") or (self.repos_dir / subdir)).expanduser()
        if not p.exists():
            raise FileNotFoundError(
                f"[{self.SPEC.key}] Missing upstream repository at {p}. "
                f"Clone {self.SPEC.repo_url} @ {self.SPEC.commit} into {p} "
                f"(or pass cfg['repo_path'] / $VC_BENCH_REPOS_DIR)."
            )
        return p

    def resolve_weight(self, relpath: str, cfg_key: Optional[str] = None) -> Path:
        p = Path(self.cfg[cfg_key]).expanduser() if (cfg_key and self.cfg.get(cfg_key)) else (self.weights_dir / relpath)
        if not p.exists():
            raise FileNotFoundError(
                f"[{self.SPEC.key}] Missing weights at {p}. "
                f"Expected: {self.SPEC.weights_hint} (set cfg['weights_dir'] or $VC_BENCH_WEIGHTS_DIR)."
            )
        return p

    def convert_at_native_sr(
        self,
        wav_native: np.ndarray,
        target_ref_native: Optional[np.ndarray] = None,
        target_speaker: Optional[str] = None,
        pitch_shift: float = 0.0,
    ) -> np.ndarray:
        raise NotImplementedError

    def convert(
        self,
        wav_48k: np.ndarray,
        sr: int = BENCH_SR,
        target_speaker: Optional[str] = None,
        target_ref_wav: Optional[np.ndarray] = None,
        pitch_shift: float = 0.0,
    ) -> np.ndarray:
        src_native = resample_mono(wav_48k, sr, self.native_sr)
        ref_native = resample_mono(target_ref_wav, sr, self.native_sr) if target_ref_wav is not None else None
        out = self.convert_at_native_sr(
            src_native,
            target_ref_native=ref_native,
            target_speaker=target_speaker,
            pitch_shift=pitch_shift,
        )
        out_48k = resample_mono(out, self.native_sr, BENCH_SR)
        return np.clip(out_48k, -1.0, 1.0).astype(np.float32)

    def metadata(self) -> Dict[str, Any]:
        params_m = float(
            self.params_breakdown.get("total_m", self.cfg.get("params_m", self.SPEC.default_params_m))
        )
        fp16_mb = round(params_m * 2.0, 1) if np.isfinite(params_m) else float("nan")
        return {
            "name": self.name,
            "impl": self.SPEC.key,
            "kind": f"impl:{self.SPEC.key}",
            "paradigm": self.SPEC.paradigm,
            "native_sr": self.native_sr,
            "streaming": self.SPEC.streaming,
            "repo_url": self.SPEC.repo_url,
            "commit": self.SPEC.commit,
            "params_m": round(params_m, 2) if np.isfinite(params_m) else float("nan"),
            "fp16_mb": fp16_mb,
            "params_breakdown": self.params_breakdown,
        }
