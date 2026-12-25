"""Q1 evaluation (V2).

Datasets (all synthetic simulated camera-view labels unless stated):
  data/labels_eval     V1 300-label set (previously seen; reported as such)
  data/labels_dev_v2   300-label dev set, seed 20270101 (threshold tuning)
  data/labels_fresh_v2 300-label fresh test set, seed 20270202 (final only)
Plus the Kaggle photographed printed Gole sequences, official test split,
per condition (segmentation + classification; not parcel labels).

Metrics include false-acceptance rate/count, accuracy among accepted,
rejection rate, whole-number exact match, per-digit accuracy, confidence
calibration (reliability bins + ECE on mean per-pair confidence vs exact
match), and breakdowns by distortion and by length. Error categories are
derived from pipeline diagnostics + truth relationship (see
categorise_error), not from the accept/reject flag alone.

Usage:
  python eval_q1.py --dataset data/labels_dev_v2 --prefix q1_dev_v2
  python eval_q1.py --all            # old-300 + dev + fresh + Kaggle
"""
import argparse, csv, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "src")))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from common import normalise_glyph  # noqa: E402
from pipeline import predict_image, load_model  # noqa: E402

ROOT = os.path.normpath(os.path.join(_HERE, ".."))


def cer(a, b):
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
            prev = cur
    return dp[len(b)] / max(len(b), 1)


def categorise_error(rec, res):
    """True-cause category for a non-exact reading, from evidence:
    pipeline diagnostics (flip, coverage, cell count vs strip ink) and
    the pred/truth relationship. Categories:
      detection            no strip/hypothesis found
      segmentation         wrong symbol count / truncated or extra cells /
                           low ink coverage (incl. spurious check-passing
                           truncations)
      orientation          winning hypothesis was 180-degree flipped
      classification       right count/coverage/orientation, wrong pair(s)
      validation_rejection reading rejected by check/confidence gates
                           (correct behaviour when the read was wrong;
                           counted separately from accepted errors)
    Accepted-but-wrong readings are never labelled 'validation'.
    """
    if rec["exact"]:
        return None
    if not rec["detected"]:
        return "detection"
    diag = res.get("diagnostics", {}) if isinstance(res, dict) else {}
    if not rec["accepted"]:
        return "validation_rejection"
    # incorrectly accepted from here
    if diag.get("flip180"):
        return "orientation"
    cov = diag.get("ink_coverage")
    if len(rec["pred"]) != len(rec["truth"]) or (
            cov is not None and cov < 0.85):
        return "segmentation"
    return "classification"


def evaluate_dataset(model, data_dir, predict_fn=None):
    predict_fn = predict_fn or predict_image
    rows = list(csv.DictReader(open(os.path.join(data_dir,
                                                 "annotations.csv"))))
    out = []
    for r in rows:
        path = os.path.join(data_dir, r["image_id"])
        res = predict_fn(path, model=model)
        pred = res.get("tracking_number", "") or ""
        truth = r["tracking_number"]
        exact = pred == truth
        diag = res.get("diagnostics", {})
        rec = {"image_id": r["image_id"], "truth": truth, "pred": pred,
               "exact": exact, "accepted": bool(res.get("accepted")),
               "detected": "tracking_number" in res,
               "distortion": r["distortion"], "n_pairs": int(r["n_pairs"]),
               "truth_digits": len(truth),
               "digit_correct": sum(1 for a, b in zip(pred, truth)
                                    if a == b),
               "digit_total": len(truth),
               "cer": cer(pred, truth),
               "processing_ms": res.get("processing_ms"),
               "mean_confidence": res.get("mean_confidence"),
               "calibrated_confidence": res.get("calibrated_confidence"),
               "min_confidence": (min(res["confidences"])
                                  if res.get("confidences") else None),
               "confidences": ";".join(str(c) for c in
                                       res.get("confidences", [])),
               "flip180": diag.get("flip180"),
               "variant": diag.get("variant"),
               "n_cells": diag.get("n_cells"),
               "pitch_ratio": diag.get("pitch_ratio"),
               "span_coverage": diag.get("span_coverage"),
               "ink_coverage": diag.get("ink_coverage"),
               "agreement": diag.get("agreement"),
               "rejection_reasons": ";".join(
                   res.get("rejection_reasons", [])),
               "failure_category": None}
        rec["failure_category"] = categorise_error(rec, res)
        out.append(rec)
    return out, summarise(out)


def _agg(rs):
    if not rs:
        return {"n": 0}
    n = len(rs)
    acc = [r for r in rs if r["accepted"]]
    wrong_acc = [r for r in acc if not r["exact"]]
    return {
        "n": n,
        "whole_number_exact_match": float(np.mean([r["exact"]
                                                   for r in rs])),
        "accepted_exact_rate": float(np.mean([r["exact"] and r["accepted"]
                                              for r in rs])),
        "per_digit_acc": float(sum(r["digit_correct"] for r in rs) /
                               max(sum(r["digit_total"] for r in rs), 1)),
        "detection_rate": float(np.mean([r["detected"] for r in rs])),
        "rejection_rate": float(1 - np.mean([r["accepted"] for r in rs])),
        "accepted_count": len(acc),
        "incorrect_acceptance_count": len(wrong_acc),
        "false_acceptance_rate": len(wrong_acc) / n,
        "false_acceptance_among_accepted": (len(wrong_acc) / len(acc)
                                            if acc else None),
        "accuracy_among_accepted": (float(np.mean([r["exact"]
                                                   for r in acc]))
                                    if acc else None),
        "mean_cer": float(np.mean([r["cer"] for r in rs])),
    }


def calibration(rs, key="mean_confidence", n_bins=10):
    """Reliability bins + ECE: confidence vs whole-number exact match."""
    pts = [(r[key], r["exact"]) for r in rs if r.get(key) is not None]
    if not pts:
        return {"n": 0, "ece": None, "bins": []}
    bins, ece = [], 0.0
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        sel = [(c, e) for c, e in pts
               if lo <= c < hi or (i == n_bins - 1 and c == hi)]
        if not sel:
            bins.append({"bin": [lo, hi], "n": 0,
                         "mean_confidence": None, "exact_rate": None})
            continue
        mc = float(np.mean([c for c, _ in sel]))
        er = float(np.mean([e for _, e in sel]))
        ece += len(sel) / len(pts) * abs(mc - er)
        bins.append({"bin": [lo, hi], "n": len(sel),
                     "mean_confidence": mc, "exact_rate": er})
    return {"n": len(pts), "ece": float(ece), "bins": bins,
            "note": "confidence = mean per-pair geometric-mean softmax "
                    "confidence of the winning hypothesis; outcome = "
                    "whole-number exact match"}


def summarise(out):
    ms = [r["processing_ms"] for r in out if r["processing_ms"] is not None]
    cats = {}
    for r in out:
        if r["failure_category"]:
            cats[r["failure_category"]] = cats.get(
                r["failure_category"], 0) + 1
    return {
        "overall": _agg(out),
        "latency_ms": {"mean": float(np.mean(ms)),
                       "median": float(np.median(ms)),
                       "p95": float(np.percentile(ms, 95))} if ms else None,
        "calibration_mean_confidence": calibration(out),
        "calibration_calibrated_confidence": calibration(
            out, key="calibrated_confidence"),
        "by_distortion": {k: _agg([r for r in out
                                   if r["distortion"] == k])
                          for k in sorted({r["distortion"] for r in out})},
        "by_length_pairs": {str(k): _agg([r for r in out
                                          if r["n_pairs"] == k])
                            for k in sorted({r["n_pairs"] for r in out})},
        "by_length_digits": {str(k): _agg([r for r in out
                                           if r["truth_digits"] == k])
                             for k in sorted({r["truth_digits"]
                                              for r in out})},
        "failure_categories": cats,
        "incorrectly_accepted": [
            {"image_id": r["image_id"], "truth": r["truth"],
             "pred": r["pred"], "distortion": r["distortion"],
             "mean_confidence": r["mean_confidence"],
             "category": r["failure_category"]}
            for r in out if r["accepted"] and not r["exact"]],
    }


def write_outputs(out, metrics, prefix, results_dir=None):
    results_dir = results_dir or os.path.join(ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, prefix + "_predictions.csv"),
              "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    with open(os.path.join(results_dir, prefix + "_metrics.json"),
              "w") as f:
        json.dump(metrics, f, indent=2)
    return results_dir


def eval_kaggle_sequences(model):
    """Segment + classify Kaggle test-split gole sequences per condition."""
    meta = list(csv.DictReader(open(os.path.join(
        ROOT, "data/kaggle/metadata.csv"))))
    labels = {r["row_id"]: r for r in csv.DictReader(open(os.path.join(
        ROOT, "data/kaggle/labels.csv")))}
    from PIL import Image
    by_cond = {}
    for r in meta:
        if r["script"] != "gole" or r["split"] != "test":
            continue
        a = np.asarray(Image.open(os.path.join(
            ROOT, "data/kaggle", r["file"])).convert("L"))
        ink = a < (np.median(a) - 60)
        col = ink.any(axis=0)
        runs, start = [], None
        for i, v in enumerate(col):
            if v and start is None:
                start = i
            if not v and start is not None:
                runs.append((start, i)); start = None
        if start is not None:
            runs.append((start, len(col)))
        runs = [(s, e) for s, e in runs if e - s >= 8]
        truth_pairs = labels[r["row_id"]]["gole_glyphs"].split()
        cond = by_cond.setdefault(r["condition"],
                                  {"n": 0, "seg_ok": 0, "exact": 0,
                                   "digit_ok": 0, "digit_total": 0})
        cond["n"] += 1
        cond["digit_total"] += len(truth_pairs)
        if len(runs) != len(truth_pairs):
            continue
        cond["seg_ok"] += 1
        ys = np.where(ink[:, runs[0][0]:runs[-1][1]].any(axis=1))[0]
        y0, y1 = max(0, ys.min() - 4), min(a.shape[0], ys.max() + 5)
        cells = [normalise_glyph(a[y0:y1, max(0, s - 3):e + 3])
                 for s, e in runs]
        mp, up = model.predict(np.stack(cells)[..., None], verbose=0)
        pred = [f"{int(mp[i].argmax())}{int(up[i].argmax())}"
                for i in range(len(cells))]
        cond["digit_ok"] += sum(p == t for p, t in zip(pred, truth_pairs))
        cond["exact"] += int(pred == truth_pairs)
    return {k: {"n": v["n"], "segmentation_rate": v["seg_ok"] / v["n"],
                "whole_number_exact_match": v["exact"] / v["n"],
                "per_digit_acc": v["digit_ok"] / v["digit_total"]}
            for k, v in sorted(by_cond.items())}


DATASETS = {
    "q1_old300_v2": ("data/labels_eval",
                     "V1 300-label set, previously seen (not a fresh test)"),
    "q1_dev_v2": ("data/labels_dev_v2",
                  "dev set seed 20270101, used for threshold tuning"),
    "q1_fresh_v2": ("data/labels_fresh_v2",
                    "fresh test set seed 20270202, final evaluation only"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", help="dataset dir with annotations.csv")
    ap.add_argument("--prefix", help="output prefix under results/")
    ap.add_argument("--all", action="store_true",
                    help="old-300 + dev + fresh + Kaggle sequences")
    args = ap.parse_args()
    if args.dataset and not os.path.isabs(args.dataset):
        cand = os.path.join(ROOT, args.dataset)
        if os.path.isdir(cand):
            args.dataset = cand
    if args.dataset and not os.path.isfile(
            os.path.join(args.dataset, "annotations.csv")):
        print("Dataset not found:", args.dataset)
        print("Expected a directory containing annotations.csv and the")
        print("label images. Generate sets with scripts/gen_labels.py,")
        print("or pass --dataset <dir> (absolute, or relative to the")
        print("repository root). See README 'Commands'.")
        return 2
    from pipeline import MODEL_PATH
    if not os.path.isfile(os.environ.get("GOLE_MODEL", MODEL_PATH)):
        print("Model not found:", os.environ.get("GOLE_MODEL", MODEL_PATH))
        print("Train it with scripts/train_main.py (needs the font and")
        print("Kaggle glyph data, see README) or set GOLE_MODEL to a")
        print("trained gole_two_head.keras file.")
        return 2
    model = load_model()
    if args.dataset:
        out, metrics = evaluate_dataset(model, args.dataset)
        metrics["dataset"] = args.dataset
        write_outputs(out, metrics, args.prefix or "q1_eval")
        print(json.dumps(metrics["overall"], indent=2))
        return 0
    combined = {}
    for prefix, (rel, note) in DATASETS.items():
        data_dir = os.path.join(ROOT, rel)
        if not os.path.isdir(data_dir):
            print("skip (missing):", rel)
            continue
        out, metrics = evaluate_dataset(model, data_dir)
        metrics["dataset"] = rel
        metrics["provenance_note"] = note
        write_outputs(out, metrics, prefix)
        combined[prefix] = metrics
        print(prefix, json.dumps(metrics["overall"]))
    if os.path.isfile(os.path.join(ROOT, "data/kaggle/metadata.csv")):
        combined["kaggle_real_photo_sequences_test"] = \
            eval_kaggle_sequences(model)
    combined["provenance"] = (
        "Synthetic simulated camera-view labels (seeds in dataset notes); "
        "Kaggle = photographed printed sequences, not parcel labels, "
        "not our photographs. Physical printed-and-photographed labels "
        "were not performed.")
    # q1_metrics.json keeps the V1 top-level key for the old-300 set.
    legacy = {"simulated_camera_labels": combined.get("q1_old300_v2"),
              "kaggle_real_photo_sequences_test":
                  combined.get("kaggle_real_photo_sequences_test"),
              "v2_datasets": {k: combined[k] for k in DATASETS
                              if k in combined},
              "provenance": combined["provenance"]}
    with open(os.path.join(ROOT, "results/q1_metrics.json"), "w") as f:
        json.dump(legacy, f, indent=2)
    print("wrote results/q1_metrics.json + per-dataset JSON/CSV")
    return 0


if __name__ == "__main__":
    sys.exit(main())
