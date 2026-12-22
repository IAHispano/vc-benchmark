"""Main accuracy, speaker conversion, and acoustic stress benchmark runner.

Supports:
  --config <json>     : Model showdown config (supports CLI, HSVC, RVC, passthru, custom)
  --folder <dir>      : Evaluate on any folder layout `<dir>/<corpus>/*.{flac,wav,ogg}`
  --manifest <json>   : Evaluate on a dataset manifest with strictly disjoint unseen holdouts
  --synthetic         : Self-contained synthetic test suite (no external audio required)
  --resume            : Skip already-evaluated (model, clip_id, condition, target_speaker) rows
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from vc_benchmark.corpora import (
    ALL_CONDITIONS,
    BENCH_SR,
    BenchmarkClip,
    apply_condition,
    load_audio_48k,
    load_corpora_from_folder,
    load_unseen_corpora_from_manifest,
    make_clicks_stress,
    make_log_sweep_stress,
    make_pauses_stress,
    make_pink_noise_stress,
    make_silence_stress,
    make_synthetic_benchmark_suite,
)
from vc_benchmark.metrics import (
    MetricEvaluator,
    band_energy_ratio_db,
    click_crest_delta_db,
    comb_200hz_prominence_db,
    hf_bandwidth_ratio_db,
    pauses_leak_dbfs,
    silence_floor_dbfs,
)
from vc_benchmark.runners import build_runner


def _load_concat_ref(paths: List[str], max_sec: float = 15.0) -> Optional[np.ndarray]:
    wavs = []
    total = 0
    cap = int(round(max_sec * BENCH_SR))
    for p in paths:
        if not os.path.exists(p):
            continue
        w = load_audio_48k(p, sr_out=BENCH_SR)
        wavs.append(w)
        total += len(w)
        if total >= cap:
            break
    if not wavs:
        return None
    return np.concatenate(wavs, axis=0)[:cap]


def _resolve_target_refs(
    cfg: Dict[str, Any], manifest_path: Optional[str]
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Load strictly disjoint conditioning_refs (model prompt) and enrollment_refs (SV verification)."""
    cond_refs: Dict[str, np.ndarray] = {}
    enroll_refs: Dict[str, np.ndarray] = {}

    def _load_map(src: Dict[str, Any], dst: Dict[str, np.ndarray]) -> None:
        for spk, val in src.items():
            paths = [val] if isinstance(val, str) else list(val)
            w = _load_concat_ref(paths)
            if w is not None:
                dst[str(spk)] = w

    _load_map(cfg.get("target_refs", {}), cond_refs)
    _load_map(cfg.get("target_refs", {}), enroll_refs)
    _load_map(cfg.get("conditioning_refs", {}), cond_refs)
    _load_map(cfg.get("enrollment_refs", {}), enroll_refs)

    needed = set()
    for m in cfg.get("models", []):
        for t in m.get("targets", []):
            ts = str(t)
            if ts not in cond_refs or ts not in enroll_refs:
                needed.add(ts)

    if needed and manifest_path and os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        by_spk: Dict[str, List[dict]] = {}
        for _, items in manifest.items():
            if not isinstance(items, list):
                continue
            for it in items:
                if isinstance(it, dict) and str(it.get("speaker", "")) in needed and os.path.exists(it.get("path", "")):
                    by_spk.setdefault(str(it["speaker"]), []).append(it)
        for spk, items in by_spk.items():
            items_sorted = sorted(items, key=lambda x: (abs(float(x.get("duration", 0.0)) - 5.0), str(x.get("id", ""))))
            # Disjoint split: even indices -> conditioning prompt, odd indices -> SV enrollment
            cond_paths = [it["path"] for it in items_sorted[0::2][:3]]
            enroll_paths = [it["path"] for it in items_sorted[1::2][:4]] or cond_paths
            if spk not in cond_refs:
                w_c = _load_concat_ref(cond_paths, max_sec=12.0)
                if w_c is not None:
                    cond_refs[spk] = w_c
            if spk not in enroll_refs:
                w_e = _load_concat_ref(enroll_paths, max_sec=15.0)
                if w_e is not None:
                    enroll_refs[spk] = w_e
    return cond_refs, enroll_refs


def _load_existing_keys(jsonl_path: str) -> Set[Tuple[str, str, str, str, float]]:
    done: Set[Tuple[str, str, str, str, float]] = set()
    if not os.path.exists(jsonl_path):
        return done
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                ps = round(float(r.get("pitch_shift", 0.0)), 3)
                done.add((r["model"], r["clip_id"], r["condition"], str(r.get("target_speaker", "")), ps))
            except Exception:
                continue
    return done


def run_benchmark(
    cfg: Dict[str, Any],
    results_dir: str,
    device: str = "cuda",
    clips: Optional[List[BenchmarkClip]] = None,
    target_refs: Optional[Dict[str, np.ndarray]] = None,
    enrollment_refs: Optional[Dict[str, np.ndarray]] = None,
    conditions: Optional[List[str]] = None,
    enable_contentvec: bool = True,
    enable_rmvpe: bool = True,
    enable_wavlm_sv: bool = True,
    enable_wespeaker: bool = False,
    model_filter: Optional[List[str]] = None,
    resume: bool = True,
) -> Tuple[str, str]:
    os.makedirs(results_dir, exist_ok=True)
    jsonl_path = os.path.join(results_dir, "accuracy_results.jsonl")
    stress_path = os.path.join(results_dir, "stress_results.json")

    cond_list = list(conditions or cfg.get("conditions", ALL_CONDITIONS))
    manifest_path = cfg.get("manifest_path") or cfg.get("manifest")
    folder_path = cfg.get("folder_path")

    if clips is None:
        if folder_path and os.path.isdir(folder_path):
            clips = load_corpora_from_folder(
                folder_path,
                clips_per_corpus=int(cfg.get("clips_per_corpus", 8)),
            )
        elif manifest_path and os.path.exists(manifest_path):
            clips = load_unseen_corpora_from_manifest(
                manifest_path,
                clips_per_corpus=int(cfg.get("clips_per_corpus", 6)),
                corpora=cfg.get("corpora"),
            )
        else:
            raise ValueError("Provide --synthetic, --folder, or a valid manifest_path in config.")

    if target_refs is not None:
        cond_refs = target_refs
        enroll_refs = enrollment_refs if enrollment_refs is not None else target_refs
    else:
        cond_refs, enroll_refs = _resolve_target_refs(cfg, manifest_path)
    evaluator = MetricEvaluator(
        device=device,
        enable_contentvec=enable_contentvec,
        enable_rmvpe=enable_rmvpe,
        enable_wavlm_sv=enable_wavlm_sv,
        enable_wespeaker=enable_wespeaker or bool(cfg.get("enable_wespeaker", False)),
        contentvec_repo=cfg.get("contentvec_repo", "lengyue233/content-vec-best"),
        rmvpe_path=cfg.get("rmvpe_path", "models/predictors/rmvpe.pt"),
        wespeaker_onnx_path=cfg.get("wespeaker_onnx_path"),
    )

    done_keys = _load_existing_keys(jsonl_path) if resume else set()
    if not resume and os.path.exists(jsonl_path):
        os.remove(jsonl_path)

    stress_data: Dict[str, Any] = {}
    if resume and os.path.exists(stress_path):
        try:
            with open(stress_path, encoding="utf-8") as f:
                stress_data = json.load(f)
        except Exception:
            stress_data = {}

    silence_wav = make_silence_stress(duration_sec=2.0, sr=BENCH_SR)
    sweep_wav = make_log_sweep_stress(duration_sec=3.0, sr=BENCH_SR)
    pauses_wav = make_pauses_stress(sr=BENCH_SR)
    pink_wav = make_pink_noise_stress(duration_sec=2.0, sr=BENCH_SR)
    clicks_wav = make_clicks_stress(duration_sec=2.0, sr=BENCH_SR)

    clean_cache: Dict[str, np.ndarray] = {c.clip_id: load_audio_48k(c.path, sr_out=BENCH_SR) for c in clips}
    filter_set = set(model_filter) if model_filter else None

    for model_cfg in cfg["models"]:
        name = model_cfg["name"]
        if filter_set is not None and name not in filter_set and model_cfg.get("impl") not in filter_set:
            continue
        targets = model_cfg.get("targets") or [model_cfg.get("speaker_id", "default")]
        pitch_shifts = model_cfg.get("pitch_shifts") or cfg.get("pitch_shifts") or [float(model_cfg.get("pitch_shift", 0.0))]
        pitch_shifts = [round(float(p), 3) for p in pitch_shifts]

        expected_keys = [
            (name, clip.clip_id, cond, str(tgt), ps)
            for clip in clips
            for cond in cond_list
            for tgt in targets
            for ps in pitch_shifts
        ]
        pending_count = sum(1 for k in expected_keys if k not in done_keys)
        if resume and pending_count == 0 and name in stress_data:
            print(f"[vc-benchmark] Skipping model (already complete): {name}", flush=True)
            continue

        runner = build_runner(model_cfg, device=device)
        print(f"[vc-benchmark] Loading model: {name} ({model_cfg['kind']}) on {device}", flush=True)
        runner.setup()
        meta = runner.metadata()

        try:
            if (not resume) or (name not in stress_data):
                t_first = targets[0]
                ref_first = cond_refs.get(str(t_first))
                out_sil = runner.convert(silence_wav, sr=BENCH_SR, target_speaker=t_first, target_ref_wav=ref_first)
                out_swp = runner.convert(sweep_wav, sr=BENCH_SR, target_speaker=t_first, target_ref_wav=ref_first)
                out_pau = runner.convert(pauses_wav, sr=BENCH_SR, target_speaker=t_first, target_ref_wav=ref_first)
                out_pnk = runner.convert(pink_wav, sr=BENCH_SR, target_speaker=t_first, target_ref_wav=ref_first)
                out_clk = runner.convert(clicks_wav, sr=BENCH_SR, target_speaker=t_first, target_ref_wav=ref_first)

                pink_voicing_pct = float("nan")
                if evaluator.enable_rmvpe:
                    f0_pnk = evaluator.extract_f0(out_pnk, BENCH_SR)
                    if len(f0_pnk) > 0:
                        pink_voicing_pct = round(100.0 * float((f0_pnk > 40.0).mean()), 2)

                stress_data[name] = {
                    "meta": meta,
                    "silence_floor_dbfs": silence_floor_dbfs(out_sil),
                    "sweep_comb_200hz_db": comb_200hz_prominence_db(out_swp, sr=BENCH_SR),
                    "sweep_hf_ratio_db": hf_bandwidth_ratio_db(out_swp, sr=BENCH_SR),
                    "sweep_hf_4_8_db": band_energy_ratio_db(out_swp, sr=BENCH_SR, band_lo=4000.0, band_hi=8000.0),
                    "sweep_hf_8_16_db": band_energy_ratio_db(out_swp, sr=BENCH_SR, band_lo=8000.0, band_hi=16000.0),
                    "pauses_leak_dbfs": pauses_leak_dbfs(out_pau, sr=BENCH_SR),
                    "pink_noise_rms_dbfs": silence_floor_dbfs(out_pnk),
                    "pink_noise_voicing_pct": pink_voicing_pct,
                    "click_crest_delta_db": click_crest_delta_db(clicks_wav, out_clk),
                }
                with open(stress_path, "w", encoding="utf-8") as sf_out:
                    json.dump(stress_data, sf_out, indent=2)

            total_evals = len(clips) * len(cond_list) * len(targets) * len(pitch_shifts)
            completed = 0
            t_start = time.perf_counter()

            with open(jsonl_path, "a", encoding="utf-8") as out_f:
                for clip in clips:
                    clean_wav = clean_cache[clip.clip_id]
                    for cond in cond_list:
                        in_wav = apply_condition(clean_wav, cond, clip_id=clip.clip_id, sr=BENCH_SR)
                        for tgt in targets:
                            tgt_str = str(tgt)
                            cond_ref_wav = cond_refs.get(tgt_str)
                            enroll_ref_wav = enroll_refs.get(tgt_str)
                            for ps in pitch_shifts:
                                key = (name, clip.clip_id, cond, tgt_str, ps)
                                if key in done_keys:
                                    completed += 1
                                    continue
                                t0 = time.perf_counter()
                                out_wav = runner.convert(
                                    in_wav,
                                    sr=BENCH_SR,
                                    target_speaker=tgt,
                                    target_ref_wav=cond_ref_wav,
                                    pitch_shift=ps,
                                )
                                elapsed = time.perf_counter() - t0
                                metrics = evaluator.evaluate_pair(
                                    clean_src_wav=clean_wav,
                                    out_wav=out_wav,
                                    target_ref_wav=enroll_ref_wav,
                                    target_cache_key=f"enroll:{tgt_str}" if enroll_ref_wav is not None else None,
                                    pitch_shift_semitones=ps,
                                    sr=BENCH_SR,
                                )
                                row = {
                                    "model": name,
                                    "kind": meta["kind"],
                                    "clip_id": clip.clip_id,
                                    "corpus": clip.corpus,
                                    "source_speaker": clip.speaker,
                                    "target_speaker": tgt_str,
                                    "condition": cond,
                                    "pitch_shift": ps,
                                    "duration_sec": round(len(clean_wav) / float(BENCH_SR), 3),
                                    "elapsed_sec": round(elapsed, 4),
                                    "xrt": round((len(clean_wav) / float(BENCH_SR)) / max(elapsed, 1e-6), 2),
                                    **metrics,
                                }
                                out_f.write(json.dumps(row) + "\n")
                                out_f.flush()
                                done_keys.add(key)
                                completed += 1
                                if completed % 25 == 0 or completed == total_evals:
                                    dt = time.perf_counter() - t_start
                                    print(
                                        f"  [{name}] {completed}/{total_evals} ({dt:.1f}s) "
                                        f"last={clip.corpus}/{cond}/ps={ps:+.0f} vc_score={row['vc_score']:.1f}",
                                        flush=True,
                                    )
        finally:
            runner.teardown()

    return jsonl_path, stress_path


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Run Voice Conversion accuracy & acoustic stress benchmark.")
    ap.add_argument("--config", type=str, default=None, help="Path to benchmark JSON config.")
    ap.add_argument("--folder", type=str, default=None, help="Folder `<dir>/<corpus>/*.{wav,flac,ogg}` to evaluate on.")
    ap.add_argument("--manifest", type=str, default=None, help="Override manifest_path from config.")
    ap.add_argument("--results-dir", type=str, default="results")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--synthetic", action="store_true", help="Run self-contained synthetic benchmark.")
    ap.add_argument("--clips-per-corpus", type=int, default=None)
    ap.add_argument("--conditions", type=str, default=None, help="Comma-separated acoustic conditions.")
    ap.add_argument("--no-contentvec", action="store_true")
    ap.add_argument("--no-rmvpe", action="store_true")
    ap.add_argument("--no-wavlm-sv", action="store_true")
    ap.add_argument("--enable-wespeaker", action="store_true")
    ap.add_argument("--model", action="append", default=None, help="Filter to specific model name(s) or impl key(s) for isolated runs.")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    clips = None
    target_refs = None
    if args.synthetic:
        synth_dir = os.path.join(args.results_dir, "_synthetic_audio")
        clips, ref_paths = make_synthetic_benchmark_suite(synth_dir, clips_per_corpus=args.clips_per_corpus or 4)
        target_refs = {k: load_audio_48k(v, sr_out=BENCH_SR) for k, v in ref_paths.items()}
        cfg: Dict[str, Any] = {
            "conditions": ["clean", "noisy_snr15", "reverb_room"],
            "models": [
                {"name": "Passthrough (Oracle)", "kind": "passthru", "targets": ["synth_tgt_0"]},
                {"name": "Noisy Baseline (-34dB)", "kind": "degraded_baseline", "noise_level": 0.02, "targets": ["synth_tgt_0"]},
                {"name": "Heavy Noise Baseline (-22dB)", "kind": "degraded_baseline", "noise_level": 0.08, "targets": ["synth_tgt_0"]},
            ],
        }
    elif args.config:
        with open(args.config, encoding="utf-8") as f:
            cfg = json.load(f)
        if "cases" in cfg:
            from vc_benchmark.diagnostics import run_diagnostics

            if args.folder or args.manifest or args.conditions or args.clips_per_corpus is not None:
                ap.error("Set cases and conditions in the diagnostic config.")
            failures = run_diagnostics(
                cfg, args.config, args.results_dir, args.device,
                contentvec=not args.no_contentvec, wavlm=not args.no_wavlm_sv,
            )
            if failures:
                sys.exit(1)
            return
        if args.folder:
            cfg["folder_path"] = args.folder
        if args.manifest:
            cfg["manifest_path"] = args.manifest
        if args.clips_per_corpus is not None:
            cfg["clips_per_corpus"] = args.clips_per_corpus
    else:
        print("Error: pass --config <path.json> or --synthetic", file=sys.stderr)
        sys.exit(2)

    conds = [c.strip() for c in args.conditions.split(",") if c.strip()] if args.conditions else None
    mfilter = [m.strip() for m in args.model if m.strip()] if args.model else None
    run_benchmark(
        cfg=cfg,
        results_dir=args.results_dir,
        device=args.device,
        clips=clips,
        target_refs=target_refs,
        conditions=conds,
        enable_contentvec=not args.no_contentvec,
        enable_rmvpe=not args.no_rmvpe,
        enable_wavlm_sv=not args.no_wavlm_sv,
        enable_wespeaker=args.enable_wespeaker,
        model_filter=mfilter,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
