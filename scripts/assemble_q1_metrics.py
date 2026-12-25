"""Assemble combined q1_metrics.json from per-set metrics files in
results/ (repository-relative; no external layout assumed).

Kaggle photographed-sequence metrics are preserved from the previous
combined file when present (model unchanged; not rerun). Missing
per-set files are reported and stored as null, never invented.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETS = {
    "dev_v2_tuning_set": "q1_dev_v2_metrics.json",
    "dev_v1_baseline": "q1_dev_v1baseline_metrics.json",
    "fresh_test_v2": "q1_fresh_v2_metrics.json",
    "fresh_test_v1_baseline": "q1_fresh_v1baseline_metrics.json",
    "old300_previously_seen_v2": "q1_old300_v2_metrics.json",
    "final_independent_test": "q1_final_independent_metrics.json",
    "dev_v2_gate90": "q1_dev_v2_gate90_metrics.json",
    "regression_gate90": "q1_fresh_v2_gate90_metrics.json",
    "final_independent_gate90": "q1_final_independent_gate90_metrics.json",
    "kit_sim_photorealistic_simulation": "q1_kit_sim_metrics.json",
    "kit_sim_by_condition": "q1_kit_sim_by_condition.json",
    "parcel_sim_procedural_plus_user15": "q1_parcel_sim_metrics.json",
    "printable_label_crops": "q1_printable_crops_metrics.json",
    "edge_cases": "q1_edge_cases.json",
    "calibration_fit": "q1_calibration.json",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path,
                    default=ROOT / "results",
                    help="directory holding q1_*_metrics.json files "
                         "(default: <repo>/results)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output file (default: <results-dir>/"
                         "q1_metrics.json)")
    args = ap.parse_args()
    results = args.results_dir
    if not results.is_dir():
        print("Results directory not found:", results)
        print("Run scripts/eval_q1.py first (see README 'Commands'),")
        print("or pass --results-dir <dir>.")
        return 2

    def load(name):
        p = results / name
        if not p.is_file():
            print("missing (stored as null):", p)
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    old = load("q1_metrics.json") or {}
    combined = {key: load(name) for key, name in SETS.items()}
    combined["old300_v1_original"] = (old.get("old300_v1_original")
                                      or old.get("simulated_camera_labels"))
    combined["kaggle_real_photo_sequences_test"] = old.get(
        "kaggle_real_photo_sequences_test")
    combined["provenance"] = {
        "date": "2026-12-25",
        "pipeline": "V2 (completeness gates incl. ink-coverage >= 0.90, "
                    "ink-span equal-cell sweep, calibrated confidence; "
                    "see results/q1_leading_zero_investigation.md)",
        "tuning": "thresholds tuned on dev set only (seed 20270101); "
                  "regression (seed 20270202), old-300 (previously "
                  "seen), kit and parcel sim not used for tuning; "
                  "final independent set (seed 20270303) evaluated "
                  "once before the ink-coverage gate change and once "
                  "after, both reported",
        "kit": "user-provided test kit sim images; photorealistic "
               "simulation, not physical photographs; 15 "
               "media-library images are byte-identical duplicates "
               "of kit sim subset",
        "kaggle": "V1 metrics preserved; model unchanged in V2, "
                  "Kaggle sequence evaluation not rerun",
        "physical_photos": "not performed; requirement unmet",
    }
    out = args.out or (results / "q1_metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
