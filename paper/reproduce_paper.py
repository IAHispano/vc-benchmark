"""One-command reproducibility and integrity verifier for VC_Benchmark_Paper.pdf.

Verifies:
  1. SHA-256 integrity of every archived dataset in paper/data/ against SHA256SUMS.txt.
  2. Exact Suite 1 (4,320 rows) and Suite 2 (448 rows) row counts, VC Score, VC-NoF0,
     source-clip clustered CIs, and Suite 3 exact 128-clip RVC v2 metrics.
  3. Zero personal filesystem paths leaked in paper scripts or archived data.
  4. Optional full regeneration of BENCHMARK.md and all 4 vector paper figures.

Usage:
    python paper/reproduce_paper.py --verify-only
    python paper/reproduce_paper.py --regenerate
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
DATA_DIR = PAPER_DIR / "data"
REPO_ROOT = PAPER_DIR.parent
sys.path.insert(0, str(REPO_ROOT))

from vc_benchmark.metrics import composite_vc_score_nof0
from vc_benchmark.report import generate_report
from vc_benchmark.stats import clustered_bootstrap_ci, pairwise_significance


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums() -> int:
    sums_path = DATA_DIR / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing checksum manifest: {sums_path}")
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        expected, rel = line.split(None, 1)
        target = DATA_DIR / rel.strip()
        if not target.is_file():
            raise FileNotFoundError(f"Missing archived data file: {target}")
        actual = sha256_file(target)
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}")
        checked += 1
    print(f"[OK] Verified SHA-256 checksums for {checked} files in paper/data/")
    return checked


def verify_suite_numbers() -> None:
    with gzip.open(DATA_DIR / "suite1_accuracy_results.jsonl.gz", "rt", encoding="utf-8") as f:
        s1 = [json.loads(line) for line in f if line.strip()]
    with gzip.open(DATA_DIR / "suite2_pitch_shift_results.jsonl.gz", "rt", encoding="utf-8") as f:
        s2 = [json.loads(line) for line in f if line.strip()]
    assert len(s1) == 4320, f"Expected 4320 Suite 1 rows, got {len(s1)}"
    assert len(s2) == 448, f"Expected 448 Suite 2 rows, got {len(s2)}"

    by_model = defaultdict(list)
    for r in s1:
        by_model[r["model"]].append(r)
    assert len(by_model) == 16

    hsvc_rows = by_model["HSVC V5 (48k, Multi-Spk)"]
    vc_mean = float(np.mean([r["vc_score"] for r in hsvc_rows]))
    nof0_mean = float(np.mean([composite_vc_score_nof0(r) for r in hsvc_rows]))
    assert abs(vc_mean - 67.8) < 0.1, vc_mean
    assert abs(nof0_mean - 64.2) < 0.1, nof0_mean

    # Verify clip-clustered CI runs cleanly
    clusters = defaultdict(list)
    for r in hsvc_rows:
        clusters[r["clip_id"]].append(r["vc_score"])
    cm, clo, chi = clustered_bootstrap_ci(clusters)
    assert clo < cm < chi

    # Verify Holm-Bonferroni VC-NoF0 0-loss tie among top paradigms
    nof0_map = {
        m: {f"{r['clip_id']}|{r['condition']}|{r['target_speaker']}": composite_vc_score_nof0(r) for r in mrows}
        for m, mrows in by_model.items()
    }
    sig_nof0 = pairwise_significance(nof0_map, alpha=0.05)
    assert sig_nof0["HSVC V5 (48k, Multi-Spk)"]["loses"] == 0
    assert sig_nof0["YingMusic-SVC (44.1k, 25 ODE)"]["loses"] == 0
    assert sig_nof0["Seed-VC Speech (22k, 25 ODE)"]["loses"] == 0

    rvc = json.loads((DATA_DIR / "p225_hsvc_v411_vs_rvc.json").read_text(encoding="utf-8"))
    assert abs(rvc["screen_128"]["rvc_200e_rmvpe"]["en_52"]["wer"] - 7.85) < 0.02
    assert abs(rvc["screen_128"]["rvc_200e_rmvpe"]["es_40"]["wer"] - 20.89) < 0.02

    shiro_v3 = json.loads((DATA_DIR / "p225_shiro_v3_screen.json").read_text(encoding="utf-8"))
    assert abs(shiro_v3["metrics"]["shiro_v3_ft_8step_ir75"]["en"]["wer"] - 8.43) < 0.02
    assert abs(shiro_v3["metrics"]["shiro_v3_ft_8step_ir0"]["es"]["wer"] - 13.40) < 0.02
    v52 = json.loads((DATA_DIR / "p225_hsvc_v52_ablation.json").read_text(encoding="utf-8"))
    assert abs(v52["phaseA_zero_retrain_inference"]["metrics"]["v5_tta2x_ir0"]["en"]["wer"] - 6.98) < 0.02
    assert v52["phaseB2_strong_deleak_ft"]["metrics"]["v52_deleak_ir0"]["singers"]["we"] > 0.50
    print("[OK] Verified Suite 1 (4,320), Suite 2 (448), VC-NoF0 significance, & Suite 3 numbers")


def verify_no_personal_paths() -> None:
    import re

    pat = re.compile(r"/(?:home|Users)/[A-Za-z0-9_.-]+")
    bad = []
    for p in list(DATA_DIR.glob("*.json")) + list(PAPER_DIR.glob("*.py")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if pat.search(txt):
            bad.append(str(p.relative_to(REPO_ROOT)))
    if bad:
        raise AssertionError(f"Personal filesystem paths found in: {bad}")
    print("[OK] Verified zero personal filesystem paths in paper scripts & data")


def regenerate_all() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        shutil.copy(DATA_DIR / "suite1_accuracy_results.jsonl.gz", tdp / "accuracy_results.jsonl.gz")
        shutil.copy(DATA_DIR / "suite1_stress_results.json", tdp / "stress_results.json")
        shutil.copy(DATA_DIR / "suite1_speed_results.json", tdp / "speed_results.json")
        generate_report(str(tdp), str(REPO_ROOT / "BENCHMARK.md"))
    subprocess.run([sys.executable, str(PAPER_DIR / "generate_figures.py")], cwd=str(PAPER_DIR), check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify & reproduce vc-benchmark paper artifacts.")
    ap.add_argument("--verify-only", action="store_true", help="Only verify checksums, numbers, and hygiene.")
    ap.add_argument("--regenerate", action="store_true", help="Also regenerate BENCHMARK.md and paper figures.")
    args = ap.parse_args()

    verify_checksums()
    verify_suite_numbers()
    verify_no_personal_paths()
    if args.regenerate and not args.verify_only:
        regenerate_all()
    print("[DONE] All vc-benchmark paper reproducibility checks passed.")


if __name__ == "__main__":
    main()
