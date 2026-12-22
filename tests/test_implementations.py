"""CPU-only unit tests for vc-benchmark/implementations registry and runner integration."""

import numpy as np
import pytest

from implementations import (
    IMPLEMENTATIONS,
    BaseVCImplementation,
    ImplementationSpec,
    create_implementation,
    get_implementation_spec,
    list_implementations,
)
from vc_benchmark.runners import build_runner


def test_registry_has_all_18_implementations():
    specs = list_implementations()
    keys = {s.key for s in specs}
    expected = {
        "hsvc_v5",
        "hsvc_v5_oneshot",
        "rvc_v2",
        "shiro_rvc",
        "openvoice_v2",
        "freevc24",
        "knn_vc",
        "linearvc",
        "facodec_v2",
        "vec2wav2",
        "meanvc2_1nfe",
        "meanvc2_3nfe",
        "freesvc",
        "hierspeechpp_48k",
        "chatterbox_s3gen",
        "seed_vc_speech",
        "seed_vc_singing",
        "yingmusic_svc",
    }
    assert expected.issubset(keys)
    assert len(IMPLEMENTATIONS) >= 18
    for spec in specs:
        assert spec.display_name
        assert spec.paradigm
        assert spec.native_sr in (16000, 22050, 24000, 44100, 48000)
        assert spec.repo_url.startswith("https://")
        assert spec.commit


def test_build_runner_dispatches_implementations():
    r1 = build_runner({"name": "Seed-VC Singing", "kind": "impl", "impl": "seed_vc_singing"}, device="cpu")
    assert r1.SPEC.key == "seed_vc_singing"
    assert r1.native_sr == 44100
    assert r1.diffusion_steps == 25
    meta = r1.metadata()
    assert meta["impl"] == "seed_vc_singing"
    assert meta["native_sr"] == 44100

    r2 = build_runner({"name": "MeanVC2 3-NFE", "kind": "meanvc2_3nfe"}, device="cpu")
    assert r2.SPEC.key == "meanvc2_3nfe"
    assert r2.steps == 3


def test_unknown_implementation_raises():
    with pytest.raises(ValueError, match="Unknown VC implementation"):
        create_implementation("does_not_exist", device="cpu")


def test_base_implementation_resampling_and_clipping():
    class _DummyImpl(BaseVCImplementation):
        SPEC = ImplementationSpec(
            key="dummy",
            display_name="Dummy",
            paradigm="Test",
            native_sr=24000,
            streaming="Offline",
            repo_url="https://example.com/dummy.git",
            commit="0000000",
            weights_hint="none",
            default_params_m=1.0,
        )

        def convert_at_native_sr(self, wav_native, target_ref_native=None, target_speaker=None, pitch_shift=0.0):
            assert len(wav_native) == 24000
            return np.clip(wav_native * 2.0, -2.0, 2.0)

    impl = _DummyImpl(device="cpu")
    x = np.sin(np.linspace(0, 2 * np.pi * 440, 48000, dtype=np.float32)) * 0.8
    y = impl.convert(x, sr=48000)
    assert y.shape == (48000,)
    assert y.dtype == np.float32
    assert float(np.max(np.abs(y))) <= 1.0
    assert get_implementation_spec("hsvc_v5").native_sr == 48000
