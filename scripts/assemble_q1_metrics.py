"""Assemble combined V2 q1_metrics.json from per-set metrics files.
Kaggle photographed-sequence metrics are preserved from V1 (model
unchanged; not rerun in V2)."""
import json, os, shutil
ROOT = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), ".."))
R = os.path.join(ROOT, "results")
REPO = os.path.join(ROOT, "repos/gole-ml-genai-end-end-reader-tracking")

def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None

def main():
    old = load("q1_metrics.json") or {}
    combined = {
        "dev_v2_tuning_set": load("q1_dev_v2_metrics.json"),
        "dev_v1_baseline": load("q1_dev_v1baseline_metrics.json"),
        "fresh_test_v2": load("q1_fresh_v2_metrics.json"),
        "fresh_test_v1_baseline": load("q1_fresh_v1baseline_metrics.json"),
        "old300_previously_seen_v2": load("q1_old300_v2_metrics.json"),
        "old300_v1_original": old.get("simulated_camera_labels"),
        "kit_sim_photorealistic_simulation": load("q1_kit_sim_metrics.json"),
        "kit_sim_by_condition": load("q1_kit_sim_by_condition.json"),
        "parcel_sim_procedural_plus_user15": load("q1_parcel_sim_metrics.json"),
        "printable_label_crops": load("q1_printable_crops_metrics.json"),
        "edge_cases": load("q1_edge_cases.json"),
        "calibration_fit": load("q1_calibration.json"),
        "kaggle_real_photo_sequences_test": old.get(
            "kaggle_real_photo_sequences_test"),
        "provenance": {
            "date": "2026-12-25",
            "pipeline": "V2 (completeness gates, ink-span equal-cell "
                        "sweep, aspect-plausible pool restriction, "
                        "calibrated confidence)",
            "tuning": "thresholds tuned on dev set only (seed "
                      "20270101); fresh (seed 20270202), old-300 "
                      "(previously seen), kit and parcel sim not "
                      "used for threshold tuning",
            "kit": "user-provided test kit sim images; "
                   "photorealistic simulation, not physical "
                   "photographs; 15 media-library images are "
                   "byte-identical duplicates of kit sim subset",
            "kaggle": "V1 metrics preserved; model unchanged in V2, "
                      "Kaggle sequence evaluation not rerun",
            "physical_photos": "not performed; requirement unmet",
        },
    }
    out = os.path.join(R, "q1_metrics.json")
    json.dump(combined, open(out, "w"), indent=2)
    shutil.copy(out, os.path.join(REPO, "results/q1_metrics.json"))
    print("wrote", out)

if __name__ == "__main__":
    main()
