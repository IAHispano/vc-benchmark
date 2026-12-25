# vc-benchmark

A reproducible, model-agnostic, statistically rigorous benchmark suite for **Voice-to-Voice Conversion (VC)** and **Singing Voice Conversion (SVC)** — inspired by [`lars76/pitch-benchmark`](https://github.com/lars76/pitch-benchmark).

Compare any voice conversion architecture (**HSVC**, **RVC v2**, **Seed-VC**, **FreeVC**, **So-VITS-SVC**, **OpenVoice**, **KNN-VC**, or custom CLI/Python models) under identical unseen corpora, acoustic degradations, objective metrics, speed/latency tests, and statistical significance bounds.

---

## Evaluation Design

### 1. Multi-Corpus Unseen Coverage & Multi-Target Disjoint Protocol
Evaluates strictly disjoint unseen source speakers across **9 vocal domains**, **3+ diverse target voices** (female speech, male speech, and singing — with strictly disjoint `conditioning_refs` vs. `enrollment_refs` to eliminate zero-shot reference-memorization bias), optional **pitch transposition sweeps** (`-6, 0, +6, +12` semitones), and **5 deterministic acoustic forensic probes**:
- **Speech & Accents**: `unseen_vctk` (multi-accent EN), `unseen_uk` (UK/IE dialects), `unseen_spanish` (LatAm ES)
- **Expressive & Extreme Dynamics**: `unseen_ears_speech` (anechoic neutral/emotional), `unseen_ears_whisper` (pure whispering), `unseen_ears_shout` (yelling/shouting)
- **Singing & Vocal Techniques**: `unseen_gtsinger` (EN/ES/JA singing), `unseen_m4singer` (Mandarin singing), `unseen_vocalset` (vibrato, falsetto, belt, trill, breathy)
- **5 Acoustic Forensic Probes**: (1) Pure digital silence (`Silence Floor dBFS`), (2) Logarithmic sweep 80–16,000 Hz (`200 Hz STFT Comb Prominence dB` + matched-band `4–8 kHz` & `8–16 kHz` retention), (3) Alternating speech/silence bursts (`Inter-Phrase Pauses Leakage dBFS`), (4) Broadband pink noise (`Spurious Voicing %`), and (5) Impulse clicks (`Transient Crest Δ dB`).

*(Also works with any custom folder layout or JSON manifest!)*

### 2. Clean + Degraded Recording Matrix
Every source clip is evaluated deterministically across **5 recording conditions**:
1. `clean` — original 48 kHz studio audio
2. `noisy_snr15` — additive 1/f pink noise at `+15 dB` SNR
3. `reverb_room` — synthetic room impulse response (`RT60 ≈ 0.35s`)
4. `mic_bandlimit` — consumer headset/microphone bandpass (`250 Hz – 7.5 kHz`)
5. `quiet_m12db` — `-12 dB` attenuation (tests whisper & silence-gate stability)

### 3. Metrics & Statistical Rigor
- **Phonetic Preservation (`CV Phonetic ↑`)**: Active-frame masked ContentVec cosine similarity against the clean source (plus optional greedy wav2vec 2.0 / Whisper ASR WER/CER).
- **Pitch Accuracy (`Pitch F1@50c ↑`, `F0 Cents ↓`, `Mean-Shifted Cents ↓`, `Z-Norm F0 r ↑`, `Octave Err% ↓`, `V/UV Miss% ↓`)**: Frame-level F1 within 50 cents, raw and register-invariant mean-shifted median cents error, z-normalized log-F0 intonation contour Pearson correlation (`f0_corr_znorm`), octave-jump error rate, and voiced dropout rate on mutually voiced 10 ms frames.
- **Dynamics & Loudness Stability (`RMS Corr ↑`, `LUFS SD ↓`)**: 10 ms Log-RMS Pearson correlation and ITU-R BS.1770-4 integrated loudness spread across utterances.
- **Dual Independent Speaker Verification (`WavLM-SV ↑`, `WeSpeaker ↑`, `SV Shift ↑`)**: Pretrained 7,000-speaker `microsoft/wavlm-base-plus-sv` and `WeSpeaker ResNet34-LM` cosine similarity to strictly disjoint target enrollment audio vs. source audio (`SV Shift = SV_target − SV_source`).
- **Composite VC Score (`0–100 ↑`) & Pitch-Agnostic `VC-NoF0` (`0–100 ↑`)**: Weighted summary (`35%` Phonetics, `25%` Pitch F1@50c, `15%` Dynamics, `25%` Speaker Conversion), paired with `VC-NoF0` (re-normalizing `35/15/25` ContentVec/RMS/WavLM-SV without raw source-F0 penalties) so speech-only and singing-capable paradigms are evaluated fairly side-by-side.
- **Confidence Intervals, Effect Sizes, Significance & Rank Stability**: Seeded non-parametric **bootstrap 95% CIs** (`1,000` resamples) alongside **source-clip clustered bootstrap CIs** (`clustered_bootstrap_ci`), pairwise two-sided **Wilcoxon signed-rank tests with Holm-Bonferroni correction** (`α = 0.05`) and **rank-biserial effect sizes ($r_{\mathrm{rb}}$)** reporting **`Beats ↑ / Loses ↓ / Undet.`** (for both `VC Score` and `VC-NoF0`), and **Kendall's τ / Spearman's ρ** cross-domain rank-stability diagnostics.
- **Double-Blind HTML5 MUSHRA / MOS & SMOS Listening Suite (`vc-bench-listen`, `vc-bench-listen-analyze`)**: Generates zero-server, double-blind listening study packages with opaque randomized candidate codes (`A..H`), separate private `blinding_key.json`, ITU-R BS.1534 hidden reference + zero-phase 3.5 kHz low-pass anchor, LUFS loudness equalization, and mandatory full-playback gating, paired with a statistical analyzer computing hidden-reference rater screening, **Krippendorff's α** inter-rater reliability, 95% bootstrap & trial-clustered CIs, rank-biserial effect sizes, and Holm–Bonferroni Wilcoxon significance.
- **Process-Isolated Speed & Latency (`speed.py`, `scripts/run_isolated_suite.py`)**: Per-model isolated subprocess execution, 5-round median ± MAD offline `×RT`, live `80 ms` streaming chunk latency (`p50 / p95 / max ms`), peak GPU VRAM, and model footprint (`Params` / `FP16 MB`).

---

## Installation

```bash
git clone https://github.com/IAHispano/vc-benchmark.git
cd vc-benchmark
uv sync --extra all
```

---

## Running the Benchmark

### 1. One-Command Reproducible Pipeline (`vc-bench-eval`)
`vc-bench-eval` runs the full resumable workflow — accuracy + acoustic stress probes → offline & 80 ms streaming speed/VRAM profiling → `BENCHMARK.md` (or diagnostic `index.html`) + `run_metadata.json` provenance — in a single command:

```bash
# Fast CPU self-test (no checkpoints required)
uv run vc-bench-eval --synthetic --device cpu --no-contentvec --no-rmvpe --no-wavlm-sv --results-dir results_smoke

# Full multi-corpus showdown (resumable by default)
uv run vc-bench-eval --config configs/example_showdown.json --results-dir results/showdown

# Checkpoint / milestone progression against fixed baselines (e.g. every 10k training steps)
uv run vc-bench-eval \
  --config configs/hsvc_v4_progression.json \
  --checkpoint-dir path/to/checkpoints \
  --checkpoint-glob "hsvc_base_48k_v4_rc1_*k.pth" \
  --name-template "HSVC-Base-48k v4 RC.1 ({tag})" \
  --targets exp_ex01,gt_EN-Alto-1,gt_ES-Bass-1 \
  --include-streaming \
  --results-dir results/v4_progression

# Diagnostic bank + offline HTML report in one step
uv run vc-bench-eval --config configs/diagnostics_smoke.json --device cpu --no-contentvec --no-wavlm-sv --results-dir results/calibration
```

Re-running `vc-bench-eval` after new training checkpoints arrive automatically skips already-evaluated baseline and milestone models (for accuracy, stress, and speed) and regenerates the leaderboard with updated Holm-Bonferroni significance tests.

### 2. Individual Stage Commands
Each stage can also be invoked independently:

```bash
uv run vc-bench-run --config configs/example_showdown.json --results-dir results
uv run vc-bench-speed --config configs/example_showdown.json --results-dir results
uv run vc-bench-report --results-dir results --output BENCHMARK.md
```

### 3. Reproducible Algorithm Implementations (`implementations/`)
Like `lars76/pitch-benchmark`, `vc-benchmark` ships an [`implementations/`](./implementations/README.md) directory containing **18 self-contained, pinned algorithm adapters across 10 paradigms** (`hsvc_v5`, `hsvc_v5_oneshot`, `rvc_v2`, `shiro_rvc`, `openvoice_v2`, `freevc24`, `knn_vc`, `linearvc`, `facodec_v2`, `vec2wav2`, `meanvc2_1nfe`, `meanvc2_3nfe`, `freesvc`, `hierspeechpp_48k`, `chatterbox_s3gen`, `seed_vc_speech`, `seed_vc_singing`, `yingmusic_svc`). Reference any implementation directly in your benchmark config (see [`configs/sota_multi_paradigm.json`](configs/sota_multi_paradigm.json)):

```json
{
  "name": "Seed-VC Singing (44.1k, 25 ODE)",
  "kind": "impl",
  "impl": "seed_vc_singing",
  "repos_dir": "/path/to/repos",
  "weights_dir": "/path/to/weights",
  "diffusion_steps": 25,
  "targets": ["speaker_a"]
}
```

### 4. Benchmarking Any Custom External VC System (Zero Dependency Conflicts!)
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

## Technical Report, Listening Tests & Reproducibility

- **Benchmark Paper:** [`paper/VC_Benchmark_Report.pdf`](./paper/VC_Benchmark_Report.pdf) (source: [`paper/main.tex`](./paper/main.tex); arXiv bundle: [`paper/arxiv_submission.tar.gz`](./paper/arxiv_submission.tar.gz)) — 4,768 paired evaluations across 16 implementations, 10 paradigms, 9 unseen vocal domains, 5 recording degradations, 3 disjoint targets, 4 pitch-transposition intervals, 5 acoustic forensic probes, and an 18-system cross-lingual ASR evaluation.
- **Full Leaderboard:** [`BENCHMARK.md`](./BENCHMARK.md) — auto-generated from Suite 1 (`4,320` paired evaluations, row & source-clip clustered bootstrap 95% CIs, `VC-NoF0` + Holm–Bonferroni significance, 5-probe forensics, isolated speed/VRAM/streaming, and Kendall's τ / Spearman's ρ rank stability).
- **One-Command Verification:** Run `python paper/reproduce_paper.py --verify-only` (checks `paper/data/SHA256SUMS.txt` and all headline statistics) or `--regenerate` to rebuild `BENCHMARK.md` and all 4 vector paper figures from archived `paper/data/`.
- **Double-Blind Human Listening Study (`vc-bench-listen`):**
  ```bash
  vc-bench-listen --manifest trials.json --out-dir study_mushra --mode mushra --seed 42
  vc-bench-listen-analyze --key study_mushra/blinding_key.json --ratings rater_*.json --out-md listening_results.md
  ```
- **Citation:** Machine-readable metadata is provided in [`CITATION.cff`](./CITATION.cff).
- **Process-Isolated Runner:** [`scripts/run_isolated_suite.py`](./scripts/run_isolated_suite.py) executes every implementation in its own clean subprocess to prevent dependency or VRAM contamination.

## Diagnostic audio bank and HTML reports

Use a case manifest to compare the same clips, target voices and pitch shifts across converters. The report opens locally in a browser and includes paired charts, a domain filter, time-preserving track switching, aligned waveforms and spectrograms, and raw scores. It has no server or CDN dependency.

```bash
uv sync --extra diagnostics
uv run vc-bench-run --config configs/diagnostics_smoke.json --device cpu \
  --no-contentvec --no-wavlm-sv --results-dir results/calibration
uv run vc-bench-report --format html --results-dir results/calibration
```

Open `results/calibration/index.html`. The two included controls use digital silence and tones at 110, 440, 880 and 1,200 Hz. The copy and noise baselines check the measurement pipeline. Share the results directory as a unit so the relative audio and plot links keep working.

For a real bank, copy [the case manifest](configs/diagnostics_smoke.json) and add a fixed set of recorded clips. All audio paths are relative to the manifest unless absolute. The suite reads formats supported by SoundFile. Decode other formats to lossless WAV before adding them.

| Case | What to include | What to check |
| --- | --- | --- |
| High register | Soprano or falsetto with notes above 700 Hz | Pitch within 50 cents, octave errors, subharmonic energy |
| Expressive singing | Sustained vowels, vibrato, fast runs, breath and belt | F0 trace, timing and dropouts, harmonic structure |
| Speech | Low and high voices, several languages and accents, fast consonants | Target similarity, content, dynamics, optional ASR |
| Whisper | Held-out whisper with `"score_pitch": false` | Spurious voicing by ear, dropouts, content and noise |
| Pauses | Clean voice clip with `"construct": "pauses"` | Hiss, buzz, leaks and missing syllables at boundaries |
| Recording conditions | Matched clean and converted variants using `"condition"` | Robustness to noise, room reverb, band-limiting and low gain |
| Long clip | Dry speech or vocals through a full phrase or passage | Interruptions, duration drift and long-context consistency |

Example recorded case:

```json
{
  "id": "soprano-run",
  "label": "Soprano run",
  "source": "audio/soprano.wav",
  "domain": "singing",
  "source_split": "held-out",
  "start_sec": 3.2,
  "end_sec": 15.8,
  "pitch_shift": 0,
  "listen_for": "Compare the three high notes and the release of the final vowel."
}
```

Use `intervals` for known silence ranges as `[[start_seconds, end_seconds], ...]` on the converter input timeline. For an already-prepared degraded input, a `clean_source` WAV of the same duration provides the scoring reference. A case can override `target` and the displayed `primary` metric keys. Supply `target_refs` as a mapping from target name to one or more enrollment recordings. Optionally supply separate `conditioning_refs` by target for reference-based models. Use separate enrollment and conditioning recordings for one-shot evaluations.

Each model needs a stable `id`, a display `name` and a runner `kind`. Set `speaker_map` when models use different internal IDs for the same target voice. An external CLI may use `args` (an argument array with `{input}`, `{output}`, `{ref}`, `{speaker}` and `{pitch}` placeholders), `cwd` and `timeout_sec`. The legacy shell `cmd` remains supported. Run trusted manifests only. To compare existing audio, use `"kind": "rendered"` with an `outputs` mapping from case IDs to converted files. Rendered audio receives quality scores without a runtime measurement.

Install `--extra metrics` to enable ContentVec and WavLM, or use the disable flags above. Supply `wavlm_revision` to pin the speaker evaluator. Install `--extra asr` and add an `asr` object with a faster-whisper `model` and optional `revision` to score speech cases with a `language`. If a case has a human `transcript`, ASR measures its word error rate against that text. Otherwise the source ASR transcript is the proxy. Use word-based scores for languages with suitable word segmentation.

The focused run records file hashes, evaluator settings, per-case errors and completion state in `diagnostics.json`. Use a separate results directory per run. Charts aggregate only cases scored by every compared model and show the paired case count. Missing pitch, silence coverage and conversion failures are visible in the case data. Source split labels come from the manifest, so document and verify that recordings are held out before drawing general conclusions.

The same report command also accepts the existing matrix results directory and charts its paired scores, condition breakdown and speed measurements. The Markdown leaderboard remains available for the full statistical tables.
