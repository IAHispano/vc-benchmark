# Voice Conversion Benchmark Leaderboard (`vc-benchmark`)

> **Status**: Initial benchmark harness published. Full GPU showdown results (`HSVC-Base-48k v2 (150k)` vs `HSVC-Base-48k v2 (Stream 80ms)` vs `HSVC-Base-48k v1 (100k)` vs `RVC v2` and external baselines across all **9 strictly disjoint unseen corpora × 5 acoustic conditions**) will populate this leaderboard automatically via `vc-bench-report` once the `HSVC-Base-48k v2` pretraining run completes.

## Reproducing Locally

```bash
# Quick CPU verification (no checkpoints required)
uv run vc-bench-run --synthetic --device cpu --no-contentvec --no-rmvpe --no-wavlm-sv --results-dir results_smoke
uv run vc-bench-speed --synthetic --device cpu --threads 1 --results-dir results_smoke
uv run vc-bench-report --results-dir results_smoke --output BENCHMARK.md

# Full GPU showdown
uv run vc-bench-run --config configs/example_showdown.json
uv run vc-bench-speed --config configs/example_showdown.json
uv run vc-bench-report --results-dir results --output BENCHMARK.md
```
