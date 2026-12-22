"""Registry of reproducible Voice Conversion algorithm implementations for vc-benchmark."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Type

from implementations.base import BaseVCImplementation, ImplementationSpec
from implementations.chatterbox_s3gen import ChatterboxS3GenImplementation
from implementations.facodec_v2 import FACodecV2Implementation
from implementations.freesvc import FreeSVCImplementation
from implementations.freevc24 import FreeVC24Implementation
from implementations.hierspeechpp import HierSpeechPP48kImplementation
from implementations.hsvc import HSVCImplementation, HSVCOneShotImplementation
from implementations.knn_vc import KNNVCImplementation
from implementations.linearvc import LinearVCImplementation
from implementations.meanvc2 import MeanVC2Implementation, MeanVC2ThreeNFEImplementation
from implementations.openvoice_v2 import OpenVoiceV2Implementation
from implementations.rvc import RVCv2Implementation
from implementations.seed_vc import SeedVCSingingImplementation, SeedVCSpeechImplementation
from implementations.shiro_rvc import ShiroRVCImplementation
from implementations.vec2wav2 import Vec2Wav2Implementation
from implementations.yingmusic_svc import YingMusicSVCImplementation

IMPLEMENTATIONS: Dict[str, Type[BaseVCImplementation]] = {
    cls.SPEC.key: cls
    for cls in [
        HSVCImplementation,
        HSVCOneShotImplementation,
        RVCv2Implementation,
        ShiroRVCImplementation,
        OpenVoiceV2Implementation,
        FreeVC24Implementation,
        KNNVCImplementation,
        LinearVCImplementation,
        FACodecV2Implementation,
        Vec2Wav2Implementation,
        MeanVC2Implementation,
        MeanVC2ThreeNFEImplementation,
        FreeSVCImplementation,
        HierSpeechPP48kImplementation,
        ChatterboxS3GenImplementation,
        SeedVCSpeechImplementation,
        SeedVCSingingImplementation,
        YingMusicSVCImplementation,
    ]
}


def list_implementations() -> List[ImplementationSpec]:
    """Return specifications for all registered VC implementations."""
    return [cls.SPEC for cls in IMPLEMENTATIONS.values()]


def get_implementation_class(key: str) -> Type[BaseVCImplementation]:
    norm = key.strip().lower()
    if norm not in IMPLEMENTATIONS:
        raise ValueError(
            f"Unknown VC implementation '{key}'. Available implementations: {sorted(IMPLEMENTATIONS)}"
        )
    return IMPLEMENTATIONS[norm]


def get_implementation_spec(key: str) -> ImplementationSpec:
    return get_implementation_class(key).SPEC


def create_implementation(
    key: str,
    name: Optional[str] = None,
    cfg: Optional[Dict[str, Any]] = None,
    device: str = "cuda",
) -> BaseVCImplementation:
    """Instantiate a registered VC implementation as a ``VCRunner``."""
    cls = get_implementation_class(key)
    return cls(name=name, cfg=cfg, device=device)


__all__ = [
    "BaseVCImplementation",
    "ImplementationSpec",
    "IMPLEMENTATIONS",
    "list_implementations",
    "get_implementation_class",
    "get_implementation_spec",
    "create_implementation",
]
