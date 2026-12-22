# Voice Conversion Benchmark Report (`vc-benchmark`)

_Generated 2026-12-22 19:03 UTC — 7 models · 4 corpora · 1 acoustic conditions · 448 total evaluations._

## 1. Overall Leaderboard (All Corpora & Conditions)

_Confidence intervals are 95% non-parametric bootstrap (`1,000` resamples). `Beats / Loses / Undet.` are pairwise two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction (`α = 0.05`)._

| Model | VC Score ↑ | Beats ↑ | Loses ↓ | Undet. | CV Phonetic ↑ | Pitch F1@50c ↑ | F0 Cents ↓ | Oct Err% ↓ | RMS Corr ↑ | SV Target ↑ | SV Shift ↑ | WeSpeaker ↑ | LUFS SD ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HSVC V5 (48k, Multi-Spk)** | 72.8 ± 3.6 | 5 | 0 | 1 | 0.855 ± 0.027 | 0.925 ± 0.023 | 5.2 ± 0.8 | 1.04 ± 1.61 | 0.981 ± 0.002 | 0.778 ± 0.025 | +0.034 ± +0.049 | 0.218 ± 0.035 | 0.72 |
| **HSVC V5 One-Shot (48k)** | 72.3 ± 3.5 | 5 | 0 | 1 | 0.854 ± 0.025 | 0.938 ± 0.020 | 4.8 ± 0.6 | 1.02 ± 1.53 | 0.980 ± 0.002 | 0.766 ± 0.026 | +0.024 ± +0.044 | 0.203 ± 0.034 | 3.55 |
| **Seed-VC Singing (44.1k, 25 ODE)** | 64.7 ± 3.5 | 3 | 2 | 1 | 0.815 ± 0.022 | 0.781 ± 0.060 | 93.9 ± 74.9 | 6.42 ± 4.94 | 0.907 ± 0.009 | 0.807 ± 0.027 | +0.104 ± +0.053 | 0.323 ± 0.044 | 7.79 |
| **YingMusic-SVC (44.1k, 25 ODE)** | 64.1 ± 4.1 | 3 | 2 | 1 | 0.826 ± 0.020 | 0.734 ± 0.077 | 186.2 ± 110.5 | 12.36 ± 6.97 | 0.907 ± 0.008 | 0.801 ± 0.030 | +0.094 ± +0.058 | 0.345 ± 0.042 | 7.01 |
| **HierSpeech++ (48k)** | 54.0 ± 4.4 | 1 | 4 | 1 | 0.790 ± 0.033 | 0.390 ± 0.094 | 881.3 ± 236.1 | 27.94 ± 8.51 | 0.940 ± 0.009 | 0.800 ± 0.020 | +0.130 ± +0.052 | 0.347 ± 0.029 | 4.93 |
| **FreeSVC (24k)** | 52.3 ± 3.7 | 1 | 4 | 1 | 0.786 ± 0.031 | 0.603 ± 0.082 | 317.8 ± 152.1 | 15.29 ± 7.59 | 0.935 ± 0.008 | 0.693 ± 0.032 | -0.141 ± +0.037 | 0.066 ± 0.019 | 3.18 |
| **Seed-VC Speech (22k, Non-F0 Control)** | 47.8 ± 2.9 | 0 | 6 | 0 | 0.806 ± 0.019 | 0.028 ± 0.017 | 1164.4 ± 207.7 | 8.16 ± 3.74 | 0.899 ± 0.011 | 0.857 ± 0.027 | +0.203 ± +0.051 | 0.465 ± 0.048 | 3.16 |

## 2. Clean vs. Degraded Robustness (VC Score ↑)

| Model | clean |
|---|---:|
| **HSVC V5 (48k, Multi-Spk)** | 72.8 ± 3.6 |
| **HSVC V5 One-Shot (48k)** | 72.3 ± 3.5 |
| **Seed-VC Singing (44.1k, 25 ODE)** | 64.7 ± 3.5 |
| **YingMusic-SVC (44.1k, 25 ODE)** | 64.1 ± 4.1 |
| **HierSpeech++ (48k)** | 54.0 ± 4.4 |
| **FreeSVC (24k)** | 52.3 ± 3.7 |
| **Seed-VC Speech (22k, Non-F0 Control)** | 47.8 ± 2.9 |

## 3. Per-Corpus Unseen Breakdown (Clean Condition, VC Score ↑)

| Model | unseen_gtsinger | unseen_m4singer | unseen_vctk | unseen_vocalset |
|---|---:|---:|---:|---:|
| **HSVC V5 (48k, Multi-Spk)** | 78.4 ± 2.3 | 72.8 ± 9.7 | 76.0 ± 3.0 | 64.1 ± 6.6 |
| **HSVC V5 One-Shot (48k)** | 77.2 ± 1.9 | 73.1 ± 9.6 | 76.0 ± 2.7 | 62.9 ± 6.6 |
| **Seed-VC Singing (44.1k, 25 ODE)** | 73.9 ± 2.2 | 67.0 ± 9.5 | 61.2 ± 5.4 | 56.8 ± 6.9 |
| **YingMusic-SVC (44.1k, 25 ODE)** | 74.3 ± 3.3 | 64.8 ± 10.9 | 62.6 ± 5.6 | 54.9 ± 8.2 |
| **HierSpeech++ (48k)** | 60.7 ± 5.0 | 52.0 ± 11.9 | 62.1 ± 6.2 | 41.1 ± 7.5 |
| **FreeSVC (24k)** | 59.3 ± 6.5 | 49.7 ± 8.7 | 59.1 ± 4.4 | 41.2 ± 6.0 |
| **Seed-VC Speech (22k, Non-F0 Control)** | 55.9 ± 1.6 | 47.8 ± 6.4 | 49.8 ± 3.8 | 37.6 ± 5.2 |

## 4. Acoustic Stress Probes, Footprint & Realtime Latency

| Model | Params (M) | FP16 (MB) | Silence (dBFS ↓) | Pauses Leak (dBFS ↓) | 200Hz Comb (dB ↓) | HF 8-16k (dB ↑) | Pink Voicing (% ↓) | Click ΔCrest (dB) | Offline Speed (xRT ↑) | 80ms Stream p50 / p95 (ms ↓) | Peak VRAM (MB ↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HSVC V5 (48k, Multi-Spk)** | 21.80 | 43.6 | -240.0 | -240.0 | 0.63 | -19.8 | 11.4 | -6.1 | — | — | — |
| **HSVC V5 One-Shot (48k)** | 21.80 | 43.6 | -240.0 | -240.0 | 0.72 | -28.3 | 2.0 | -0.8 | — | — | — |
| **Seed-VC Singing (44.1k, 25 ODE)** | 413.53 | 827.1 | -63.9 | -67.1 | -0.15 | -50.5 | 3.5 | -0.3 | — | — | — |
| **YingMusic-SVC (44.1k, 25 ODE)** | 400.02 | 800.0 | -60.9 | -59.8 | 1.87 | -41.5 | 2.5 | -2.8 | — | — | — |
| **HierSpeech++ (48k)** | 414.54 | 829.1 | -52.7 | -59.1 | 3.57 | -34.7 | 90.5 | -9.0 | — | — | — |
| **FreeSVC (24k)** | 153.27 | 306.5 | -98.2 | -99.5 | 0.60 | -22.6 | 52.2 | +2.9 | — | — | — |
| **Seed-VC Speech (22k, Non-F0 Control)** | 310.25 | 620.5 | -63.0 | -60.3 | 2.64 | -39.2 | 4.5 | +0.6 | — | — | — |

## 5. Cross-Domain & Metric Rank Stability

| Comparison | Models ($n$) | Kendall's $\tau$ | Spearman's $\rho$ | $p$-value ($\rho$) |
|---|---:|---:|---:|---:|
| Speech vs. Singing (VC Score) | 7 | +0.810 | +0.893 | 0.00681 |
| ContentVec vs. Speaker SV | 7 | -0.048 | +0.000 | 1 |
| Pitch F1 vs. Speaker SV | 7 | -0.333 | -0.429 | 0.337 |
