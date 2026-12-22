"""Unified, reproducible evaluation pipeline (`vc-bench-eval`).

Orchestrates the complete benchmark workflow in one deterministic, resumable command:
  1. Optional legacy baseline import (merges per-model *.jsonl / *.stress.json / speed.json)
  2. Optional checkpoint / milestone directory discovery (natural step ordering)
  3. Accuracy + acoustic stress evaluation (`vc_benchmark.run`)
  4. Offline throughput, 80 ms streaming latency, and peak VRAM profiling (`vc_benchmark.speed`)
  5. Publication-grade Markdown leaderboard (`vc_benchmark.report`) or offline HTML diagnostics
  6. Provenance recording (`run_metadata.json`: timestamp, git SHA, hardware, config SHA-256)
"""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

from vc_benchmark.corpora import BENCH_SR, load_audio_48k, make_synthetic_benchmark_suite
from vc_benchmark.report import generate_report
from vc_benchmark.run import _load_existing_keys, run_benchmark
from vc_benchmark.speed import run_speed_benchmark

_STEP_TAG_RE = re.compile(r"(?:^|[_\-.])(\d+(?:\.\d+)?[kKmM]?|\d+)(?:[_\-.]|$)")


def _extract_step_sort_key(path: Path) -> Tuple[float, str, str]:
    """Extract numeric step count and readable tag from a checkpoint filename."""
    stem = path.stem
    matches = re.findall(r"(\d+)([kKmM]?)", stem)
    if matches:
        num_s, suffix = matches[-1]
        mult = 1_000.0 if suffix.lower() == "k" else (1_000_000.0 if suffix.lower() == "m" else 1.0)
        tag = f"{num_s}{suffix.lower()}" if suffix else num_s
        return (float(num_s) * mult, tag, path.name)
    return (float("inf"), stem, path.name)


def discover_checkpoints(
    checkpoint_dir: str,
    pattern: str = "*.pth",
    kind: str = "hsvc",
    name_template: str = "Model ({tag})",
    targets: Optional[Sequence[str]] = None,
    include_streaming: bool = False,
    chunk_frames: int = 8,
    extra_cfg: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Discover checkpoint files in natural step order and build runner configs."""
    root = Path(checkpoint_dir)
    if not root.is_dir():
        return []

    matched = sorted(
        (p for p in root.glob(pattern) if p.is_file()),
        key=_extract_step_sort_key,
    )
    models: List[Dict[str, Any]] = []
    for ckpt in matched:
        _, tag, _ = _extract_step_sort_key(ckpt)
        base_name = name_template.format(tag=tag, stem=ckpt.stem, name=ckpt.name)
        entry: Dict[str, Any] = {
            **(extra_cfg or {}),
            "name": base_name,
            "kind": kind,
            "model_path": str(ckpt.resolve()),
        }
        if targets:
            entry["targets"] = list(targets)
        models.append(entry)

        if include_streaming:
            stream_entry = dict(entry)
            stream_entry["name"] = f"{base_name} Stream {chunk_frames * 10}ms"
            stream_entry["streaming"] = True
            stream_entry["chunk_frames"] = int(chunk_frames)
            models.append(stream_entry)

    return models


def _expand_config_models(
    cfg: Dict[str, Any],
    config_path: Optional[str] = None,
    cli_discovery: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve `checkpoint_discovery` entries into concrete `models` list (deduplicated)."""
    resolved = copy.deepcopy(cfg)
    models: List[Dict[str, Any]] = list(resolved.get("models", []))
    seen_names: Set[str] = {m["name"] for m in models if "name" in m}

    discoveries: List[Dict[str, Any]] = []
    cfg_disc = resolved.get("checkpoint_discovery")
    if isinstance(cfg_disc, dict):
        discoveries.append(cfg_disc)
    elif isinstance(cfg_disc, list):
        discoveries.extend(d for d in cfg_disc if isinstance(d, dict))
    if cli_discovery:
        discoveries.append(cli_discovery)

    base_dir = Path(config_path).resolve().parent if config_path else Path.cwd()
    for disc in discoveries:
        raw_dir = disc.get("dir")
        if not raw_dir:
            continue
        disc_dir = Path(os.path.expandvars(str(raw_dir))).expanduser()
        if not disc_dir.is_absolute():
            disc_dir = (base_dir / disc_dir).resolve()
        extra = {
            k: v
            for k, v in disc.items()
            if k not in {"dir", "glob", "kind", "name_template", "targets", "include_streaming", "chunk_frames"}
        }
        discovered = discover_checkpoints(
            checkpoint_dir=str(disc_dir),
            pattern=str(disc.get("glob", "*.pth")),
            kind=str(disc.get("kind", "hsvc")),
            name_template=str(disc.get("name_template", "Checkpoint ({tag})")),
            targets=disc.get("targets"),
            include_streaming=bool(disc.get("include_streaming", False)),
            chunk_frames=int(disc.get("chunk_frames", 8)),
            extra_cfg=extra,
        )
        for entry in discovered:
            if entry["name"] not in seen_names:
                models.append(entry)
                seen_names.add(entry["name"])

    resolved["models"] = models
    return resolved


def import_legacy_results(
    legacy_dir: str,
    results_dir: str,
    models_filter: Optional[Sequence[str]] = None,
) -> Dict[str, int]:
    """Import per-model legacy results (*.jsonl, *.stress.json, speed.json) into unified format.

    Idempotent: deduplicates accuracy rows by `(model, clip_id, condition, target_speaker)`
    and preserves existing entries in `stress_results.json` and `speed_results.json`.
    """
    src = Path(legacy_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Legacy results directory not found: {legacy_dir}")

    os.makedirs(results_dir, exist_ok=True)
    jsonl_path = os.path.join(results_dir, "accuracy_results.jsonl")
    stress_path = os.path.join(results_dir, "stress_results.json")
    speed_path = os.path.join(results_dir, "speed_results.json")

    allowed = set(models_filter) if models_filter else None
    done_keys = _load_existing_keys(jsonl_path)

    imported_rows = 0
    with open(jsonl_path, "a", encoding="utf-8") as out_f:
        for jp in sorted(glob.glob(str(src / "*.jsonl"))):
            if os.path.basename(jp) == "accuracy_results.jsonl":
                continue
            with open(jp, encoding="utf-8") as in_f:
                for line in in_f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    model = row.get("model")
                    if allowed is not None and model not in allowed:
                        continue
                    ps = round(float(row.get("pitch_shift", 0.0)), 3)
                    key = (model, row["clip_id"], row["condition"], str(row.get("target_speaker", "")), ps)
                    if key in done_keys:
                        continue
                    # Normalize legacy field names if present
                    if "duration_s" in row and "duration_sec" not in row:
                        row["duration_sec"] = row["duration_s"]
                    if "infer_s" in row and "elapsed_sec" not in row:
                        row["elapsed_sec"] = row["infer_s"]
                    out_f.write(json.dumps(row) + "\n")
                    done_keys.add(key)
                    imported_rows += 1

    stress_data: Dict[str, Any] = {}
    if os.path.exists(stress_path):
        stress_data = json.load(open(stress_path, encoding="utf-8"))
    imported_stress = 0
    for sp in sorted(glob.glob(str(src / "*.stress.json"))):
        entry = json.load(open(sp, encoding="utf-8"))
        model = entry.get("model")
        if not model or (allowed is not None and model not in allowed) or model in stress_data:
            continue
        stress_data[model] = {
            "meta": entry.get("meta", {}),
            "silence_floor_dbfs": entry.get("silence_floor_dbfs"),
            "sweep_comb_200hz_db": entry.get("sweep_comb_200hz_db"),
            "sweep_hf_ratio_db": entry.get("sweep_hf_ratio_db"),
        }
        imported_stress += 1
    if imported_stress:
        with open(stress_path, "w", encoding="utf-8") as sf_out:
            json.dump(stress_data, sf_out, indent=2)

    speed_payload: Dict[str, Any] = {"hardware": {}, "models": {}}
    if os.path.exists(speed_path):
        speed_payload = json.load(open(speed_path, encoding="utf-8"))
        speed_payload.setdefault("models", {})
    imported_speed = 0
    legacy_speed_p = src / "speed.json"
    if legacy_speed_p.is_file():
        legacy_speed = json.load(open(legacy_speed_p, encoding="utf-8"))
        for model, rec in legacy_speed.items():
            if (allowed is not None and model not in allowed) or model in speed_payload["models"]:
                continue
            streaming = None
            if rec.get("stream_p50_ms") is not None:
                streaming = {
                    "chunk_ms": int(rec.get("stream_chunk_ms", 80)),
                    "p50_ms": rec["stream_p50_ms"],
                    "p95_ms": rec.get("stream_p95_ms"),
                    "max_ms": rec.get("stream_max_ms"),
                }
            speed_payload["models"][model] = {
                "meta": {
                    "name": model,
                    "params_m": rec.get("params_m"),
                    "fp16_mb": rec.get("fp16_mb"),
                },
                "offline_xrt_med": rec.get("offline_x_rt_median"),
                "offline_xrt_mad": rec.get("offline_x_rt_mad"),
                "peak_vram_mb": rec.get("peak_vram_mb"),
                "streaming": streaming,
            }
            imported_speed += 1
        if imported_speed:
            with open(speed_path, "w", encoding="utf-8") as sp_out:
                json.dump(speed_payload, sp_out, indent=2)

    return {
        "accuracy_rows": imported_rows,
        "stress_models": imported_stress,
        "speed_models": imported_speed,
    }


def _git_sha(repo_dir: Path) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or None
    except Exception:
        return None


def write_run_metadata(
    results_dir: str,
    cfg: Dict[str, Any],
    device: str,
    report_path: str,
    mode: str,
) -> str:
    """Persist full reproducibility metadata for an evaluation run."""
    os.makedirs(results_dir, exist_ok=True)
    try:
        pkg_version = importlib.metadata.version("vc-benchmark")
    except importlib.metadata.PackageNotFoundError:
        pkg_version = "dev"

    canonical_cfg = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "vc_benchmark_version": pkg_version,
        "vc_benchmark_git_sha": _git_sha(Path(__file__).resolve().parent.parent),
        "config_sha256": hashlib.sha256(canonical_cfg).hexdigest(),
        "models": [m.get("name") for m in cfg.get("models", [])],
        "report_path": os.path.abspath(report_path),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": device,
            "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") and torch.cuda.is_available() else "none",
        },
    }
    out_path = os.path.join(results_dir, "run_metadata.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return out_path


def run_pipeline(
    cfg: Dict[str, Any],
    results_dir: str,
    output_path: Optional[str] = None,
    config_path: Optional[str] = None,
    device: str = "cuda",
    clips=None,
    target_refs=None,
    conditions: Optional[List[str]] = None,
    enable_contentvec: bool = True,
    enable_rmvpe: bool = True,
    enable_wavlm_sv: bool = True,
    skip_speed: bool = False,
    speed_rounds: int = 5,
    speed_duration_sec: float = 10.0,
    chunk_ms: int = 80,
    threads: Optional[int] = None,
    resume: bool = True,
    cli_discovery: Optional[Dict[str, Any]] = None,
    import_legacy_dir: Optional[str] = None,
    import_models: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """Execute the full reproducible evaluation pipeline and return artifact paths."""
    os.makedirs(results_dir, exist_ok=True)

    if "cases" in cfg:
        from vc_benchmark.diagnostics import run_diagnostics
        from vc_benchmark.html_report import generate_html

        failures = run_diagnostics(
            cfg,
            config_path or "",
            results_dir,
            device,
            contentvec=enable_contentvec,
            wavlm=enable_wavlm_sv,
        )
        html_out = output_path or os.path.join(results_dir, "index.html")
        generate_html(results_dir, html_out)
        meta_path = write_run_metadata(results_dir, cfg, device, html_out, mode="diagnostics")
        if failures:
            raise RuntimeError(f"Diagnostic pipeline completed with {failures} converter failure(s).")
        return {"report": html_out, "metadata": meta_path}

    if import_legacy_dir:
        stats = import_legacy_results(import_legacy_dir, results_dir, models_filter=import_models)
        print(
            f"[vc-bench-eval] Imported legacy baselines from {import_legacy_dir}: "
            f"{stats['accuracy_rows']} accuracy rows, {stats['stress_models']} stress entries, "
            f"{stats['speed_models']} speed entries.",
            flush=True,
        )

    resolved_cfg = _expand_config_models(cfg, config_path=config_path, cli_discovery=cli_discovery)
    if resolved_cfg.get("models"):
        run_benchmark(
            cfg=resolved_cfg,
            results_dir=results_dir,
            device=device,
            clips=clips,
            target_refs=target_refs,
            conditions=conditions,
            enable_contentvec=enable_contentvec,
            enable_rmvpe=enable_rmvpe,
            enable_wavlm_sv=enable_wavlm_sv,
            resume=resume,
        )
        if not skip_speed:
            run_speed_benchmark(
                cfg=resolved_cfg,
                results_dir=results_dir,
                device=device,
                rounds=speed_rounds,
                duration_sec=speed_duration_sec,
                chunk_ms=chunk_ms,
                threads=threads,
                resume=resume,
            )

    md_out = output_path or os.path.join(results_dir, "BENCHMARK.md")
    generate_report(results_dir, md_out)
    meta_path = write_run_metadata(results_dir, resolved_cfg, device, md_out, mode="showdown")
    return {"report": md_out, "metadata": meta_path}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Run the unified, reproducible vc-benchmark evaluation pipeline (accuracy, stress, speed, report)."
    )
    ap.add_argument("--config", type=str, default=None, help="Benchmark showdown or diagnostic JSON config.")
    ap.add_argument("--synthetic", action="store_true", help="Run self-contained synthetic smoke pipeline.")
    ap.add_argument("--results-dir", type=str, default="results", help="Directory for cached results and metadata.")
    ap.add_argument("--output", type=str, default=None, help="Output report path (BENCHMARK.md or index.html).")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--folder", type=str, default=None, help="Override folder_path for unseen evaluation clips.")
    ap.add_argument("--manifest", type=str, default=None, help="Override manifest_path from config.")
    ap.add_argument("--clips-per-corpus", type=int, default=None)
    ap.add_argument("--conditions", type=str, default=None, help="Comma-separated acoustic conditions.")
    ap.add_argument("--checkpoint-dir", type=str, default=None, help="Directory of milestone checkpoints to auto-discover.")
    ap.add_argument("--checkpoint-glob", type=str, default="*.pth", help="Glob pattern inside --checkpoint-dir.")
    ap.add_argument("--checkpoint-kind", type=str, default="hsvc", help="Runner kind for discovered checkpoints.")
    ap.add_argument("--name-template", type=str, default="Model ({tag})", help="Name format using {tag}, {stem}, {name}.")
    ap.add_argument("--targets", type=str, default=None, help="Comma-separated target speaker IDs for discovered checkpoints.")
    ap.add_argument("--include-streaming", action="store_true", help="Also evaluate 80 ms streaming variant for discovered checkpoints.")
    ap.add_argument("--import-legacy-dir", type=str, default=None, help="Import cached per-model legacy results into results-dir.")
    ap.add_argument("--import-models", type=str, default=None, help="Optional comma-separated model names to import from legacy dir.")
    ap.add_argument("--skip-speed", action="store_true", help="Skip offline/streaming speed profiling.")
    ap.add_argument("--rounds", type=int, default=5, help="Timed rounds for speed profiling.")
    ap.add_argument("--duration-sec", type=float, default=10.0, help="Probe duration in seconds for speed profiling.")
    ap.add_argument("--chunk-ms", type=int, default=80, help="Streaming chunk size in milliseconds.")
    ap.add_argument("--threads", type=int, default=None, help="Pin CPU thread count for speed profiling.")
    ap.add_argument("--no-contentvec", action="store_true")
    ap.add_argument("--no-rmvpe", action="store_true")
    ap.add_argument("--no-wavlm-sv", action="store_true")
    ap.add_argument("--no-resume", action="store_true", help="Re-evaluate all models from scratch.")
    args = ap.parse_args(argv)

    clips = None
    target_refs = None
    if args.synthetic:
        synth_dir = os.path.join(args.results_dir, "_synthetic_audio")
        clips, ref_paths = make_synthetic_benchmark_suite(synth_dir, clips_per_corpus=args.clips_per_corpus or 3)
        target_refs = {k: load_audio_48k(v, sr_out=BENCH_SR) for k, v in ref_paths.items()}
        cfg: Dict[str, Any] = {
            "conditions": ["clean", "noisy_snr15"],
            "models": [
                {"name": "Passthrough (Oracle)", "kind": "passthru", "targets": ["synth_tgt_0"]},
                {"name": "Mild Noise (-34dB)", "kind": "degraded_baseline", "noise_level": 0.02, "targets": ["synth_tgt_0"]},
            ],
        }
    elif args.config:
        with open(args.config, encoding="utf-8") as f:
            cfg = json.load(f)
        if args.folder:
            cfg["folder_path"] = args.folder
        if args.manifest:
            cfg["manifest_path"] = args.manifest
        if args.clips_per_corpus is not None:
            cfg["clips_per_corpus"] = args.clips_per_corpus
    else:
        ap.error("Pass --config <path.json> or --synthetic.")

    cli_discovery = None
    if args.checkpoint_dir:
        cli_discovery = {
            "dir": args.checkpoint_dir,
            "glob": args.checkpoint_glob,
            "kind": args.checkpoint_kind,
            "name_template": args.name_template,
            "targets": [t.strip() for t in args.targets.split(",") if t.strip()] if args.targets else None,
            "include_streaming": bool(args.include_streaming),
        }

    conds = [c.strip() for c in args.conditions.split(",") if c.strip()] if args.conditions else None
    import_models = [m.strip() for m in args.import_models.split(",") if m.strip()] if args.import_models else None

    try:
        run_pipeline(
            cfg=cfg,
            results_dir=args.results_dir,
            output_path=args.output,
            config_path=args.config,
            device=args.device,
            clips=clips,
            target_refs=target_refs,
            conditions=conds,
            enable_contentvec=not args.no_contentvec,
            enable_rmvpe=not args.no_rmvpe,
            enable_wavlm_sv=not args.no_wavlm_sv,
            skip_speed=bool(args.skip_speed),
            speed_rounds=args.rounds,
            speed_duration_sec=args.duration_sec,
            chunk_ms=args.chunk_ms,
            threads=args.threads,
            resume=not args.no_resume,
            cli_discovery=cli_discovery,
            import_legacy_dir=args.import_legacy_dir,
            import_models=import_models,
        )
    except RuntimeError as exc:
        print(f"[vc-bench-eval] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
