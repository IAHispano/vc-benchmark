#!/usr/bin/env python3
"""Run a multi-paradigm vc-benchmark config with strict per-model process isolation.

Each model is executed in a clean subprocess (`vc_benchmark.run --model <name>` and
optionally `vc_benchmark.speed --model <name>`) so upstream repositories with conflicting
module names or dependencies never contaminate each other or GPU peak-VRAM measurements.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Process-isolated multi-model vc-benchmark runner.")
    ap.add_argument("--config", required=True, help="Path to benchmark JSON config.")
    ap.add_argument("--results-dir", required=True, help="Output results directory.")
    ap.add_argument("--output-md", default=None, help="Output BENCHMARK.md path (default: <results-dir>/BENCHMARK.md).")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--duration-sec", type=float, default=10.0)
    ap.add_argument("--enable-wespeaker", action="store_true")
    ap.add_argument("--skip-speed", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--only", action="append", default=None, help="Run only specific model names or impl keys.")
    args = ap.parse_args(argv)

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    models = cfg.get("models", [])
    only_set = {m.strip() for m in args.only if m.strip()} if args.only else None
    os.makedirs(args.results_dir, exist_ok=True)
    log_dir = os.path.join(args.results_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    failed = []
    t_all = time.perf_counter()

    for idx, m in enumerate(models, 1):
        name = m["name"]
        impl = m.get("impl", m.get("kind", ""))
        if only_set is not None and name not in only_set and impl not in only_set:
            continue

        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in (impl or name))
        print(f"\n[{idx}/{len(models)}] === {name} ({impl}) ===", flush=True)

        run_cmd = [
            sys.executable,
            "-u",
            "-m",
            "vc_benchmark.run",
            "--config",
            args.config,
            "--results-dir",
            args.results_dir,
            "--device",
            args.device,
            "--model",
            name,
        ]
        if args.enable_wespeaker:
            run_cmd.append("--enable-wespeaker")
        if args.no_resume:
            run_cmd.append("--no-resume")

        t0 = time.perf_counter()
        res = subprocess.run(run_cmd, check=False)
        dt = time.perf_counter() - t0
        if res.returncode != 0:
            print(f"[FAIL] accuracy run failed for {name} (rc={res.returncode}, {dt:.1f}s)", flush=True)
            failed.append((name, "run", res.returncode))
            continue
        print(f"[OK] accuracy+stress complete for {name} ({dt:.1f}s)", flush=True)

        if not args.skip_speed:
            spd_cmd = [
                sys.executable,
                "-u",
                "-m",
                "vc_benchmark.speed",
                "--config",
                args.config,
                "--results-dir",
                args.results_dir,
                "--device",
                args.device,
                "--rounds",
                str(args.rounds),
                "--duration-sec",
                str(args.duration_sec),
                "--model",
                name,
            ]
            if args.no_resume:
                spd_cmd.append("--no-resume")
            t1 = time.perf_counter()
            sres = subprocess.run(spd_cmd, check=False)
            dt1 = time.perf_counter() - t1
            if sres.returncode != 0:
                print(f"[WARN] speed profiling failed for {name} (rc={sres.returncode}, {dt1:.1f}s)", flush=True)
                failed.append((name, "speed", sres.returncode))
            else:
                print(f"[OK] speed profiling complete for {name} ({dt1:.1f}s)", flush=True)

    md_out = args.output_md or os.path.join(args.results_dir, "BENCHMARK.md")
    rep_cmd = [
        sys.executable,
        "-m",
        "vc_benchmark.report",
        "--results-dir",
        args.results_dir,
        "--output",
        md_out,
    ]
    subprocess.run(rep_cmd, check=False)
    print(f"\n[DONE] Isolated suite finished in {(time.perf_counter() - t_all) / 60.0:.1f} min. Failed: {failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
