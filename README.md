# vc-benchmark

A reproducible, model-agnostic, statistically rigorous benchmark suite for **Voice-to-Voice Conversion (VC)** and **Singing Voice Conversion (SVC)** — inspired by [`lars76/pitch-benchmark`](https://github.com/lars76/pitch-benchmark).

Compare any voice conversion architecture (**HSVC**, **RVC v2**, **Seed-VC**, **FreeVC**, **So-VITS-SVC**, **OpenVoice**, **KNN-VC**, or custom CLI/Python models) under identical unseen corpora, acoustic degradations, objective metrics, speed/latency tests, and statistical significance bounds.

---

## Evaluation Design

### 1. Multi-Corpus Unseen Coverage
Evaluates strictly disjoint unseen speakers across **9 vocal domains** + **2 synthetic acoustic stress probes**:
- **Speech & Accents**: `unseen_vctk` (multi-accent EN), `unseen_uk` (UK/IE dialects), `unseen_spanish` (LatAm ES)
- **Expressive & Extreme Dynamics**: `unseen_ears_speech` (anechoic neutral/emotional), `unseen_ears_whisper` (pure whispering), `unseen_ears_shout` (yelling/shouting)
- **Singing & Vocal Techniques**: `unseen_gtsinger` (EN/ES/JA singing), `unseen_m4singer` (Mandarin singing), `unseen_vocalset` (vibrato, falsetto, belt, trill, breathy)
- **Acoustic Stress Probes**: Pure digital silence (`Silence Floor dBFS`) & logarithmic frequency sweep (`200 Hz STFT Comb Prominence dB` + `8–20 kHz HF Retention`).

*(Also works with any custom folder layout or JSON manifest!)*

### 2. Clean + Degraded Recording Matrix
Every source clip is evaluated deterministically across **5 recording conditions**:
1. `clean` — original 48 kHz studio audio
2. `noisy_snr15` — additive 1/f pink noise at `+15 dB` SNR
3. `reverb_room` — synthetic room impulse response (`RT60 ≈ 0.35s`)
4. `mic_bandlimit` — consumer headset/microphone bandpass (`250 Hz – 7.5 kHz`)
5. `quiet_m12db` — `-12 dB` attenuation (tests whisper & silence-gate stability)

### 3. Metrics & Statistical Rigor
- **Phonetic Preservation (`CV Phonetic ↑`)**: Active-frame masked ContentVec cosine similarity against the clean source.
- **Pitch Accuracy (`Pitch F1@50c ↑`, `F0 Cents ↓`)**: Frame-level F1 within a 50-cent threshold + median absolute cents error on mutually voiced 10 ms frames.
- **Dynamics Preservation (`RMS Corr ↑`)**: 10 ms Log-RMS Pearson correlation.
- **Speaker Conversion (`SV Target ↑`, `SV Shift ↑`)**: Independent pretrained 7,000-speaker `microsoft/wavlm-base-plus-sv` cosine similarity to real target speaker reference audio vs source audio (`SV Shift = SV_target − SV_source`).
- **Composite VC Score (`0–100 ↑`)**: Weighted summary (`35%` Phonetics, `25%` Pitch F1@50c, `15%` Dynamics, `25%` Speaker Conversion).
- **Confidence Intervals & Significance**: Seeded non-parametric **bootstrap 95% CIs** (`1,000` resamples) and pairwise two-sided **Wilcoxon signed-rank tests with Holm-Bonferroni correction** (`α = 0.05`), reporting **`Beats ↑ / Loses ↓ / Undet.`**.
- **Speed & Latency (`speed.py`)**: 5-round median ± MAD offline `×RT`, live `80 ms` streaming chunk latency (`p50 / p95 / max ms`), peak GPU VRAM, and model footprint (`Params` / `FP16 MB`).

---

## Installation

```bash
git clone https://github.com/IAHispano/vc-benchmark.git
cd vc-benchmark
uv sync --extra all
```

---

## Running the Benchmark

### 1. Fast Self-Test (CPU, No Checkpoints Required)
```bash
uv run vc-bench-run --synthetic --device cpu --no-contentvec --no-rmvpe --no-wavlm-sv --results-dir results_smoke
uv run vc-bench-speed --synthetic --device cpu --threads 1 --results-dir results_smoke
uv run vc-bench-report --results-dir results_smoke --output BENCHMARK.md
```

### 2. Full Model Showdown
```bash
uv run vc-bench-run --config configs/example_showdown.json
uv run vc-bench-speed --config configs/example_showdown.json
uv run vc-bench-report --results-dir results --output BENCHMARK.md
```

### 3. Benchmarking Any External VC System (Zero Dependency Conflicts!)
Use the built-in `"kind": "cli"` runner to benchmark **any** external VC model in its own conda/uv/docker environment:

```json
{
  "name": "Seed-VC (Zero-Shot)",
  "kind": "cli",
  "cmd": "/path/to/seedvc/.venv/bin/python /path/to/seedvc/inference.py --source {input} --target {ref} --output {output} --semi-tone-shift {pitch}",
  "targets": ["speaker_a", "speaker_b"]
}
```

Or subclass `VCRunner` in `vc_benchmark/runners.py` for direct in-process GPU inference + 80 ms streaming latency benchmarking.

---

## Leaderboard

See [`BENCHMARK.md`](./BENCHMARK.md) for the full auto-generated leaderboard, clean-vs-degraded robustness matrix, per-corpus breakdown, and acoustic stress / latency tables.
