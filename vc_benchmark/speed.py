"""Isolated offline throughput, 80ms streaming chunk latency, and GPU VRAM profiler.

Modeled after lars76/pitch-benchmark's speed.py:
  - Supports pinned single-core CPU (`--threads 1`) or GPU timing
  - 1 warmup pass + N timed rounds (default 5) reporting median +/- MAD
  - Measures offline E2E xRT, peak VRAM (MB), and live 80ms chunk latency (p50 / p95 / max ms)
"""

import argparse
import json
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from vc_benchmark.corpora import BENCH_SR, make_log_sweep_stress
from vc_benchmark.runners import build_runner


def _median_mad(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return {"median": med, "mad": mad}


def run_speed_benchmark(
    cfg: Dict[str, Any],
    results_dir: str,
    device: str = "cuda",
    rounds: int = 5,
    duration_sec: float = 10.0,
    chunk_ms: int = 80,
    threads: Optional[int] = None,
    model_filter: Optional[List[str]] = None,
    resume: bool = True,
) -> str:
    if threads is not None:
        torch.set_num_threads(threads)

    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "speed_results.json")

    from vc_benchmark.run import _resolve_target_refs

    manifest_path = cfg.get("manifest_path") or cfg.get("manifest")
    cond_refs, _ = _resolve_target_refs(cfg, manifest_path)
    filter_set = set(model_filter) if model_filter else None

    test_wav = make_log_sweep_stress(duration_sec=duration_sec, f0=110.0, f1=880.0, sr=BENCH_SR)
    hardware = {
        "device": device,
        "cpu": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "threads": threads if threads is not None else torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") and torch.cuda.is_available() else "none",
    }

    rows: Dict[str, Any] = {}
    if resume and os.path.exists(out_path):
        try:
            existing = json.load(open(out_path, encoding="utf-8"))
            if isinstance(existing.get("models"), dict):
                rows.update(existing["models"])
        except Exception:
            rows = {}

    for model_cfg in cfg["models"]:
        name = model_cfg["name"]
        if filter_set is not None and name not in filter_set and model_cfg.get("impl") not in filter_set:
            continue
        if resume and name in rows:
            print(f"[speed] Skipping model (already profiled): {name}", flush=True)
            continue
        runner = build_runner(model_cfg, device=device)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        runner.setup()
        meta = runner.metadata()
        tgt = (model_cfg.get("targets") or [model_cfg.get("speaker_id", 0)])[0]
        ref_wav = cond_refs.get(str(tgt))

        try:
            _ = runner.convert(test_wav, sr=BENCH_SR, target_speaker=tgt, target_ref_wav=ref_wav)
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()

            elapsed_list = []
            for _ in range(rounds):
                if device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = runner.convert(test_wav, sr=BENCH_SR, target_speaker=tgt, target_ref_wav=ref_wav)
                if device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed_list.append(time.perf_counter() - t0)

            xrt_list = [duration_sec / max(e, 1e-6) for e in elapsed_list]
            xrt_stats = _median_mad(xrt_list)
            sec_stats = _median_mad(elapsed_list)
            peak_vram_mb = (
                round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
                if device.startswith("cuda") and torch.cuda.is_available()
                else 0.0
            )

            stream_res = runner.convert_streaming(test_wav, sr=BENCH_SR, target_speaker=tgt, target_ref_wav=ref_wav, chunk_ms=chunk_ms)
            stream_stats = None
            if stream_res and stream_res.get("chunk_ms_list"):
                arr = np.asarray(stream_res["chunk_ms_list"], dtype=np.float64)
                stream_stats = {
                    "chunk_ms": chunk_ms,
                    "p50_ms": round(float(np.percentile(arr, 50)), 2),
                    "p95_ms": round(float(np.percentile(arr, 95)), 2),
                    "max_ms": round(float(np.max(arr)), 2),
                    "mean_ms": round(float(np.mean(arr)), 2),
                }

            rows[name] = {
                "meta": meta,
                "duration_sec": duration_sec,
                "rounds": rounds,
                "offline_sec_med": round(sec_stats["median"], 4),
                "offline_sec_mad": round(sec_stats["mad"], 4),
                "offline_xrt_med": round(xrt_stats["median"], 2),
                "offline_xrt_mad": round(xrt_stats["mad"], 2),
                "peak_vram_mb": peak_vram_mb,
                "streaming": stream_stats,
            }
            print(
                f"[speed] {name:30s} | {xrt_stats['median']:6.1f} +/- {xrt_stats['mad']:4.1f} xRT "
                f"| VRAM={peak_vram_mb:6.1f} MB | stream={stream_stats}",
                flush=True,
            )
        finally:
            runner.teardown()

    payload = {"hardware": hardware, "models": rows}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out_path


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Measure VC offline speed, streaming chunk latency, and peak VRAM.")
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--results-dir", type=str, default="results")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--duration-sec", type=float, default=10.0)
    ap.add_argument("--chunk-ms", type=int, default=80)
    ap.add_argument("--threads", type=int, default=None, help="Pin CPU thread count (e.g. 1).")
    ap.add_argument("--model", action="append", default=None, help="Filter to specific model name(s) or impl key(s).")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--no-resume", action="store_true", help="Re-profile models even if already in speed_results.json.")
    args = ap.parse_args(argv)

    if args.synthetic:
        cfg = {
            "models": [
                {"name": "Passthrough (Oracle)", "kind": "passthru"},
                {"name": "Noisy Baseline (-34dB)", "kind": "degraded_baseline", "noise_level": 0.02},
                {"name": "Heavy Noise Baseline (-22dB)", "kind": "degraded_baseline", "noise_level": 0.08},
            ]
        }
    elif args.config:
        with open(args.config, encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        print("Error: pass --config <path.json> or --synthetic", file=sys.stderr)
        sys.exit(2)

    mfilter = [m.strip() for m in args.model if m.strip()] if args.model else None

    run_speed_benchmark(
        cfg=cfg,
        results_dir=args.results_dir,
        device=args.device,
        rounds=args.rounds,
        duration_sec=args.duration_sec,
        chunk_ms=args.chunk_ms,
        threads=args.threads,
        model_filter=mfilter,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
