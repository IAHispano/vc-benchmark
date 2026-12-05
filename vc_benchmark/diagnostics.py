"""Run a manifest of targeted, time-aligned voice conversion probes."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from vc_benchmark.corpora import BENCH_SR, apply_condition, load_audio_48k
from vc_benchmark.diagnostic_metrics import (
    HIGH_F0_HZ, HOP, dynamics_metrics, pitch_metrics, pitch_track, silence_metrics, spectral_metrics,
)
from vc_benchmark.metrics import MetricEvaluator
from vc_benchmark.runners import build_runner

PRESETS = {
    "speech": ("pitch_accuracy_50c_pct", "active_dropout_pct", "envelope_lag_ms", "sv_target",
               "contentvec_cos", "asr_word_disagreement_pct"),
    "singing": ("pitch_accuracy_50c_pct", "high_pitch_accuracy_50c_pct", "octave_down_pct",
                "high_pitch_subharmonic_ratio_db", "active_dropout_pct"),
    "control": ("silence_coverage_pct", "silence_rms_dbfs", "high_pitch_accuracy_50c_pct",
                "octave_down_pct", "active_dropout_pct", "duration_delta_ms"),
}


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_audio(path):
    wav = load_audio_48k(str(path))
    if not len(wav) or not np.isfinite(wav).all():
        raise ValueError(f"{path} needs nonempty finite audio")
    return wav


def save_audio(root, name, wav):
    relative = f"audio/{name}.wav"
    sf.write(root / relative, wav, BENCH_SR, subtype="FLOAT")
    return relative


def pause_probe(wav):
    wav = wav.copy()
    fade = np.linspace(0, 1, min(BENCH_SR // 200, len(wav) // 2))
    if fade.size:
        wav[:len(fade)] *= fade
        wav[-len(fade):] *= fade[::-1]
    silence = np.zeros(BENCH_SR, dtype=np.float32)
    audio = np.concatenate((silence, wav, silence, wav, silence))
    offset = 1 + len(wav) / BENCH_SR
    return audio, [[start + .1, start + .9] for start in (0, offset, 2 * offset)]


def pitch_probe():
    """Known tones separated by exact silence. Omit note boundaries from F0 reference."""
    wave = np.zeros(BENCH_SR * 5, dtype=np.float32)
    grid = (np.arange(len(wave) // HOP) + .5) * HOP / BENCH_SR
    gold = np.zeros(len(grid))
    for start, hz in enumerate((110, 440, 880, 1200)):
        lo, hi = start * BENCH_SR, start * BENCH_SR + 3 * BENCH_SR // 4
        t = np.arange(hi - lo) / BENCH_SR
        fade = np.minimum(np.minimum(t, t[-1] - t) / .02, 1)
        wave[lo:hi] = fade * (.2 * np.sin(2 * np.pi * hz * t) + .07 * np.sin(4 * np.pi * hz * t))
        gold[(grid >= start + .06) & (grid < start + .69)] = hz
    intervals = [[start + .80, start + .95] for start in range(3)] + [[3.80, 4.95]]
    return wave, gold, intervals


def prepare_case(case, base, out, default_target):
    source = base / case["source"] if "source" in case else None
    construct = case.get("construct")
    intervals = []
    gold = None
    if construct == "pitch_probe":
        wav, gold, intervals = pitch_probe()
    elif construct == "silence":
        wav = np.zeros(2 * BENCH_SR, dtype=np.float32)
        intervals = [[.1, 1.9]]
    elif construct in (None, "pauses") and source:
        audio = read_audio(source)
        start = round(float(case.get("start_sec", 0)) * BENCH_SR)
        end = round(float(case["end_sec"]) * BENCH_SR) if "end_sec" in case else len(audio)
        if not 0 <= start < end <= len(audio):
            raise ValueError(f"{case['id']} has a crop outside its source recording")
        wav = audio[start:end]
        if construct == "pauses":
            wav, intervals = pause_probe(wav)
    else:
        raise ValueError(f"{case['id']} needs a source or a supported probe")
    intervals = case.get("intervals", intervals)
    duration = len(wav) / BENCH_SR
    last = 0
    for start, end in intervals:
        if not last <= start < end <= duration or round(end * BENCH_SR) <= round(start * BENCH_SR):
            raise ValueError(f"{case['id']} has invalid or overlapping silence intervals")
        last = end
    condition = case.get("condition", "clean")
    if construct == "silence" and condition != "clean":
        raise ValueError("The digital silence probe requires the clean condition")
    clean = read_audio(base / case["clean_source"]) if "clean_source" in case else wav
    if len(clean) != len(wav):
        raise ValueError(f"{case['id']} clean reference needs the same timeline")
    domain = case.get("domain", "control" if construct in ("silence", "pitch_probe", "pauses") else "speech")
    call_input = apply_condition(wav, condition, case["id"])
    paths = {"input_audio": save_audio(out, f"{case['id']}--source", call_input), "clean_audio": None}
    if condition != "clean" or "clean_source" in case:
        paths["clean_audio"] = save_audio(out, f"{case['id']}--clean", clean)
    return {
        **case, **paths, "condition": condition, "domain": domain, "duration_sec": duration,
        "label": case.get("label", case["id"]), "target": case.get("target", default_target),
        "primary": case.get("primary", PRESETS.get(domain, PRESETS["singing"])),
        "intervals": intervals, "models": [],
        "source_sha256": fingerprint(source) if source else None,
        "clean_source_sha256": fingerprint(base / case["clean_source"]) if "clean_source" in case else None,
        "input_sha256": fingerprint(out / paths["input_audio"]),
    }, gold


def token_error(reference, estimate):
    def tokens(text):
        text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
        return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)

    a, b = tokens(reference), tokens(estimate)
    if not a:
        return None
    last = list(range(len(b) + 1))
    for i, word in enumerate(a, 1):
        row = [i]
        for j, other in enumerate(b, 1):
            row.append(min(last[j] + 1, row[-1] + 1, last[j - 1] + (word != other)))
        last = row
    return 100 * last[-1] / len(a)


def transcribe(asr, wav, language):
    import soxr

    segments, _ = asr.transcribe(
        soxr.resample(wav, BENCH_SR, 16000, quality="HQ"), language=language,
        beam_size=3, condition_on_previous_text=False,
    )
    return " ".join(segment.text.strip() for segment in segments)


def score_output(case, source, out, ref_f0, evaluator, enrollment, source_embedding, asr):
    shift = float(case.get("pitch_shift", 0))
    metrics = {
        **dynamics_metrics(source, out),
        **silence_metrics(out, case["intervals"]),
        **spectral_metrics(source, out, ref_f0, shift),
        "duration_delta_ms": 1000 * (len(out) - len(source)) / BENCH_SR,
    }
    if case.get("score_pitch", True):
        pitch = pitch_track(out, len(ref_f0), floor=case.get("pitch_floor", 50))
        metrics.update(pitch_metrics(ref_f0, pitch, shift, valid_reference=case.get("construct") != "pitch_probe"))
    if evaluator.enable_contentvec and case["domain"] != "control":
        metrics["contentvec_cos"] = evaluator.contentvec_similarity(source, out)
    if enrollment is not None and np.max(np.abs(out)) > 1e-5:
        embedding = evaluator.wavlm_sv_embedding(out)
        if embedding is not None:
            metrics["sv_target"] = float(embedding @ enrollment)
            if source_embedding is not None:
                metrics["sv_source"] = float(embedding @ source_embedding)
                metrics["sv_margin"] = metrics["sv_target"] - metrics["sv_source"]
    transcript = case.get("source_asr_transcript")
    converted = transcribe(asr, out, case["language"]) if transcript is not None else None
    if converted is not None:
        key = "asr_wer_pct" if "transcript" in case else "asr_word_disagreement_pct"
        metrics[key] = token_error(transcript, converted)
    return {k: v if v is not None and math.isfinite(v) else None for k, v in metrics.items()}, converted


def run_diagnostics(config, config_path, results_dir, device, *, contentvec=True, wavlm=True):
    import parselmouth

    base = Path(config_path).resolve().parent
    out = Path(results_dir).resolve()
    for kind in ("cases", "models"):
        ids = [row["id"] for row in config[kind]]
        if not ids or len(ids) != len(set(ids)) or any(not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", i) for i in ids):
            raise ValueError(f"{kind} need unique lowercase IDs with single hyphens")
    (out / "audio").mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 2026))
    contentvec_repo = config.get("contentvec_repo") or "lengyue233/content-vec-best"
    report = {
        "schema_version": 1, "name": config.get("name", "Voice conversion diagnostics"),
        "reference_scope": config.get("reference_scope", ""), "sample_rate": BENCH_SR,
        "device": device, "config_sha256": fingerprint(config_path), "seed": seed,
        "evaluators": {"contentvec": contentvec_repo if contentvec else None,
                       "wavlm": "microsoft/wavlm-base-plus-sv" if wavlm else None,
                       "wavlm_revision": config.get("wavlm_revision")},
        "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "numpy": np.__version__, "parselmouth": parselmouth.__version__},
        "pitch_method": {"floor_hz": 50, "ceiling_hz": 2100, "hop_ms": 10, "high_hz": HIGH_F0_HZ},
        "models": [], "target_refs": {}, "conditioning_refs": {}, "results": [], "complete": False,
    }
    path = out / "diagnostics.json"

    def checkpoint():
        staged = path.with_suffix(".tmp")
        staged.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")
        staged.replace(path)

    asr = None
    if config.get("asr"):
        from faster_whisper import WhisperModel

        asr_cfg = config["asr"]
        asr = WhisperModel(asr_cfg.get("model", "small"), device="cpu", compute_type="int8",
                           revision=asr_cfg.get("revision"))
        report["asr"] = asr_cfg
    evaluator = MetricEvaluator(
        device=device, enable_contentvec=contentvec, enable_rmvpe=False,
        enable_wavlm_sv=wavlm, contentvec_repo=contentvec_repo,
        wavlm_revision=config.get("wavlm_revision"),
    )
    refs = {}
    for number, (target, paths) in enumerate(config.get("target_refs", {}).items()):
        paths = [paths] if isinstance(paths, str) else paths
        if not paths:
            raise ValueError(f"No enrollment recordings for {target}")
        waves = [read_audio(base / p) for p in paths]
        embeddings = [evaluator.wavlm_sv_embedding(wav) for wav in waves] if wavlm else []
        valid = [emb for emb in embeddings if emb is not None]
        mean = np.mean(valid, axis=0) if valid else None
        norm = np.linalg.norm(mean) if mean is not None else 0
        refs[target] = (waves[0], mean / norm if norm > 0 else None)
        report["target_refs"][target] = [
            {"audio": save_audio(out, f"enrollment--{number}-{i}", wav), "sha256": fingerprint(base / p)}
            for i, (p, wav) in enumerate(zip(paths, waves))
        ]

    conditioning = {}
    for number, (target, path) in enumerate(config.get("conditioning_refs", {}).items()):
        wav = read_audio(base / path)
        conditioning[target] = wav
        report["conditioning_refs"][target] = {
            "audio": save_audio(out, f"conditioning--{number}", wav), "sha256": fingerprint(base / path),
        }

    references = {}
    for row in config["cases"]:
        case, gold = prepare_case(row, base, out, config.get("target"))
        clean = read_audio(out / (case["clean_audio"] or case["input_audio"]))
        pitch = np.zeros(len(clean) // HOP)
        if case.get("score_pitch", True):
            pitch = gold if gold is not None else pitch_track(clean, len(pitch), floor=case.get("pitch_floor", 50))
        target_emb = refs.get(case["target"], (None, None))[1]
        source_emb = None
        if target_emb is not None and case.get("score_speaker", case["domain"] == "speech"):
            source_emb = evaluator.wavlm_sv_embedding(clean)
        case["source_asr_transcript"] = None
        if asr is not None and case.get("language") and case["domain"] == "speech":
            case["source_asr_transcript"] = case["transcript"] if "transcript" in case else transcribe(asr, clean, case["language"])
            if "transcript" in case and "asr_wer_pct" not in case["primary"]:
                case["primary"] = [*case["primary"], "asr_wer_pct"]
        references[case["id"]] = (pitch, target_emb if case.get("score_speaker", case["domain"] == "speech") else None, source_emb)
        report["results"].append(case)
    checkpoint()

    failures = 0
    for model in config["models"]:
        model_id = model["id"]
        cfg = {**model, "name": model.get("name", model_id)}
        model_info = {"id": model_id, "label": cfg["name"], "kind": cfg["kind"], "sha256": {}}
        report["models"].append(model_info)
        runner = None
        try:
            for key in ("model_path", "index_path", "rmvpe_path", "ref_encoder_path"):
                if cfg.get(key):
                    cfg[key] = str(base / cfg[key])
                    model_info["sha256"][key] = fingerprint(cfg[key])
            if cfg.get("cwd"):
                cfg["cwd"] = str(base / cfg["cwd"])
            if cfg["kind"] != "rendered":
                runner = build_runner(cfg, device)
                torch.manual_seed(seed)
                np.random.seed(seed)
                runner.setup()
            for case in report["results"]:
                case_id = case["id"]
                entry = {"model_id": model_id, "metrics": {}, "audio": None}
                case["models"].append(entry)
                try:
                    clean = read_audio(out / (case["clean_audio"] or case["input_audio"]))
                    if runner is None:
                        render = base / cfg["outputs"][case_id]
                        result = read_audio(render)
                        entry["rendered_sha256"] = fingerprint(render)
                        elapsed = None
                    else:
                        source = read_audio(out / case["input_audio"])
                        target = case["target"]
                        speaker = cfg.get("speaker_map", {}).get(target, cfg.get("speaker_id", target))
                        reference = conditioning.get(target, refs.get(target, (None, None))[0])
                        torch.manual_seed(seed)
                        np.random.seed(seed)
                        if device.startswith("cuda"):
                            torch.cuda.synchronize(device)
                        start = time.perf_counter()
                        result = runner.convert(source, BENCH_SR, speaker, reference, float(case.get("pitch_shift", 0)))
                        if device.startswith("cuda"):
                            torch.cuda.synchronize(device)
                        elapsed = time.perf_counter() - start
                    result = np.asarray(result, dtype=np.float32)
                    if result.ndim != 1 or not result.size or not np.isfinite(result).all():
                        raise ValueError("Converter returned empty, nonfinite or non-mono audio")
                    entry["audio"] = save_audio(out, f"{case_id}--{model_id}", result)
                    pitch, enrollment, source_emb = references[case_id]
                    scores, transcript = score_output(case, clean, result, pitch, evaluator, enrollment, source_emb, asr)
                    if elapsed is not None:
                        scores["conversion_rtf"] = elapsed / case["duration_sec"]
                    entry.update(metrics=scores, asr_transcript=transcript)
                    print(f"{case_id} / {model_id}", flush=True)
                except Exception as exc:
                    entry["error"] = f"{type(exc).__name__}: {exc}"
                    print(f"{case_id} / {model_id} failed: {entry['error']}", flush=True)
                    failures += 1
                checkpoint()
        except Exception as exc:
            model_info["error"] = f"{type(exc).__name__}: {exc}"
            print(f"{model_id} failed: {model_info['error']}", flush=True)
            failures += 1
        finally:
            if runner is not None:
                runner.teardown()
        checkpoint()

    report.update(complete=True, failures=failures)
    checkpoint()
    print(f"Diagnostics written to {path}")
    return failures
