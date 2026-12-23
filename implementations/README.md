# Voice Conversion Implementations

Self-contained, reproducible algorithm adapters for `vc-benchmark` (inspired by [`lars76/pitch-benchmark/implementations`](https://github.com/lars76/pitch-benchmark)). Every implementation inherits from [`BaseVCImplementation`](base.py) (`VCRunner`), pins its exact upstream repository and commit SHA, and resamples uniformly to/from `48 kHz` (`BENCH_SR`) under identical evaluation splits and evaluators.

## Registered Implementations (18 Systems · 10 Paradigms)

| Key | Display Name | Paradigm | Native SR | Streaming | Pinned Upstream Repository & Commit |
|---|---|---|---:|---|---|
| `hsvc_v5` | HSVC V5 (48 kHz) | Causal Harmonic-Source Spectral-iSTFT + SpIn-v2 (FT / Multi-Spk) | 48,000 | Native causal 80 ms block (50 ms horizon) | `IAHispano/HSVC` (`v5.0.0`) |
| `hsvc_v5_oneshot` | HSVC V5 One-Shot (48 kHz) | Causal Harmonic-Source Spectral-iSTFT + RefEncoder (Zero-Shot) | 48,000 | Native causal 80 ms block (50 ms horizon) | `IAHispano/HSVC` (`v5.0.0`) |
| `rvc_v2` | RVC v2 (Applio) | VITS + NSF-HiFi-GAN + FAISS Retrieval (Fine-Tuned) | 48,000 | Chunked SOLA (non-causal HiFi-GAN) | `IAHispano/Applio` (`main`) |
| `shiro_rvc` | ShiroRVC (Rectified Flow + Nagi2) | Rectified Flow Mel Generator + Time-Domain Vocoder (FT) | 48,000 | Offline (non-causal Rectified Flow) | `ShiromiyaG/ShiroRVC` (`main`) |
| `openvoice_v2` | OpenVoice v2 | Normalizing Flow + HiFi-GAN (Tone Color) | 22,050 | Offline (non-causal flow + HiFi-GAN) | `myshell-ai/OpenVoice` (`74a1d14`) |
| `freevc24` | FreeVC-24 | VITS + WavLM-Large Bottleneck | 24,000 | Offline (non-causal WavLM + VITS flow) | `OlaWod/FreeVC` (`60032a7`) |
| `knn_vc` | kNN-VC | Non-Parametric k-NN (WavLM-L6 + HiFi-GAN) | 16,000 | Offline (non-causal WavLM + full-pool k-NN) | `bshall/knn-vc` (`c616845`) |
| `linearvc` | LinearVC | Training-Free Linear SSL Projection + HiFi-GAN | 16,000 | Offline (WavLM-L6 + closed-form W) | `kamperh/linearvc` (`d681fae`) |
| `facodec_v2` | FACodec v2 | Factorized Neural Speech Codec (6 VQ) | 16,000 | Offline (1-pass 80 Hz codec) | `lifeiteng/naturalspeech3_facodec` (`aac16b7`) |
| `vec2wav2` | vec2wav 2.0 | Single-Pass Prompted Discrete-Token Vocoder | 24,000 | Offline (1-pass Conformer + BigVGAN) | `cantabile-kwok/vec2wav2.0` (`60ce3de`) |
| `meanvc2_1nfe` | MeanVC 2 (1-NFE) | 1-NFE Causal MeanFlow DiT + Vocos (40+40 ms) | 16,000 | Causal 40 ms chunk + 40 ms lookahead | `ASLP-lab/MeanVC2` (`13acf84`) |
| `meanvc2_3nfe` | MeanVC 2 (3-NFE) | 3-NFE Causal MeanFlow DiT + Vocos (40+40 ms) | 16,000 | Causal 40 ms chunk + 40 ms lookahead | `ASLP-lab/MeanVC2` (`13acf84`) |
| `freesvc` | FreeSVC | SPIN + RMVPE + VITS + HiFi-GAN (Multilingual SVC) | 24,000 | Offline (1-pass SPIN + VITS) | `freds0/free-svc` (`79fb573`) |
| `hierspeechpp_48k` | HierSpeech++ (48 kHz) | Hierarchical VAE (16 kHz) + SpeechSR-48k | 48,000 | Offline (1-pass VAE + 0.13M 16->48k SR) | `sh-lee-prml/HierSpeechpp` (`318c633`) |
| `chatterbox_s3gen` | Chatterbox S3Gen | Discrete S3Tokens + Causal CFM + HiFT | 24,000 | Chunked causal CFM (25 Hz tokens, ~300-500 ms) | `resemble-ai/chatterbox` (`ab55923`) |
| `seed_vc_speech` | Seed-VC Speech (22k, 25 ODE) | Flow-Matching U-ViT DiT + BigVGAN v2 | 22,050 | Offline / long-window chunked (25 ODE steps) | `Plachtaa/seed-vc` (`51383ef`) |
| `seed_vc_singing` | Seed-VC Singing (44.1k, 25 ODE) | F0-Cond. Flow-Matching DiT + BigVGAN v2 | 44,100 | Offline / long-window chunked (25 ODE steps) | `Plachtaa/seed-vc` (`51383ef`) |
| `yingmusic_svc` | YingMusic-SVC (44.1k, 25 ODE) | Flow-GRPO RL DiT + Style-Residual + BigVGAN v2 | 44,100 | Offline / long-window chunked (25 ODE steps) | `GiantAILab/YingMusic-SVC` (`4974a80`) |

## Usage in a `vc-benchmark` Config

Reference any implementation via `"kind": "impl"` (or directly by its key, e.g. `"kind": "seed_vc_singing"`):

```json
{
  "name": "Seed-VC Singing (44.1k, 25 ODE)",
  "kind": "impl",
  "impl": "seed_vc_singing",
  "repos_dir": "/path/to/ext_baselines/repos",
  "weights_dir": "/path/to/ext_baselines/weights",
  "diffusion_steps": 25,
  "targets": ["target_female_a"]
}
```

Or run via Python:

```python
from implementations import create_implementation, list_implementations

for spec in list_implementations():
    print(f"{spec.key:18s} {spec.native_sr:5d} Hz  {spec.paradigm}")

runner = create_implementation("hsvc_v5", cfg={"model_path": "v5"}, device="cuda")
runner.setup()
out_48k = runner.convert(wav_48k, sr=48000, target_speaker=0)
```

See [`configs/sota_multi_paradigm.json`](../configs/sota_multi_paradigm.json) for a full 18-system benchmark manifest.
