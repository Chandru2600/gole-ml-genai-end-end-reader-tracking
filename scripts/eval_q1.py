"""Q1 evaluation:
A) 300 independent simulated camera-view synthetic labels (end-to-end).
B) Kaggle real photographed printed Gole sequences, official test split,
   per condition (segmentation + classification; not parcel labels).
"""
import csv, json, os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)  # sibling scripts in scripts/
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "src")))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from common import normalise_glyph
from pipeline import predict_image, load_model

ROOT = os.path.normpath(os.path.join(_HERE, ".."))  # repo root

# Expected repo layout (all paths below are repo-relative):
#   data/kaggle/{metadata.csv,labels.csv,images/...}  Kaggle dataset
#       (scripts/download_dataset.py; not redistributed, see README)
#   data/*.npz, data/labels_train/, data/labels_eval/  generated data
#   models/   trained model files (added by the coordinator / training)
#   results/  metrics JSON + plots written by the training/eval scripts
#   node_modules/  from `npm install @gole-number-system/gole-core`
#       (bundles the official GoleStandard fonts; or set $GOLE_PUA_TTF)


def cer(a, b):
    # Levenshtein / len(b)
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1,
                        prev + (ca != cb))
            prev = cur
    return dp[len(b)] / max(len(b), 1)


def eval_labels(model):
    rows = list(csv.DictReader(open(os.path.join(
        ROOT, "data/labels_eval/annotations.csv"))))
    out, failures = [], []
    for r in rows:
        path = os.path.join(ROOT, "data/labels_eval", r["image_id"])
        res = predict_image(path, model=model)
        pred = res.get("tracking_number", "")
        truth = r["tracking_number"]
        exact = pred == truth
        digit_ok = sum(1 for a, b in zip(pred, truth) if a == b)
        rec = {"image_id": r["image_id"], "truth": truth, "pred": pred,
               "exact": exact, "accepted": bool(res.get("accepted")),
               "detected": "tracking_number" in res,
               "distortion": r["distortion"], "n_pairs": int(r["n_pairs"]),
               "digit_correct": digit_ok, "digit_total": len(truth),
               "cer": cer(pred, truth),
               "processing_ms": res.get("processing_ms"),
               "mean_confidence": res.get("mean_confidence"),
               "failure_category": None if exact else
               res.get("failure_category", "classification")}
        out.append(rec)
        if not exact and len(failures) < 24:
            failures.append((path, rec, res))
    def agg(rs):
        return {"n": len(rs),
                "whole_number_exact_match": float(np.mean(
                    [r["exact"] for r in rs])) if rs else None,
                "per_digit_acc": float(sum(r["digit_correct"] for r in rs) /
                                       max(sum(r["digit_total"] for r in rs), 1)),
                "detection_rate": float(np.mean(
                    [r["detected"] for r in rs])) if rs else None,
                "rejection_rate": float(1 - np.mean(
                    [r["accepted"] for r in rs])) if rs else None,
                "mean_cer": float(np.mean([r["cer"] for r in rs]))
                if rs else None}
    metrics = {"overall": agg(out),
               "latency_ms": {"mean": float(np.mean(
                   [r["processing_ms"] for r in out])),
                   "median": float(np.median(
                       [r["processing_ms"] for r in out])),
                   "p95": float(np.percentile(
                       [r["processing_ms"] for r in out], 95))},
               "by_distortion": {k: agg([r for r in out
                                         if r["distortion"] == k])
                                 for k in sorted({r["distortion"]
                                                  for r in out})},
               "by_length_pairs": {str(k): agg([r for r in out
                                                if r["n_pairs"] == k])
                                   for k in sorted({r["n_pairs"]
                                                    for r in out})},
               "failure_categories": {}}
    for r in out:
        if r["failure_category"]:
            metrics["failure_categories"][r["failure_category"]] = \
                metrics["failure_categories"].get(
                    r["failure_category"], 0) + 1
    # annotated failure sheet
    import cv2
    tiles = []
    for path, rec, res in failures[:12]:
        im = cv2.imread(path)
        im = cv2.resize(im, (490, 310))
        cv2.putText(im, f"{rec['failure_category']} truth={rec['truth']}",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.putText(im, f"pred={rec['pred'] or 'NONE'} {rec['distortion']}",
                    (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        tiles.append(im)
    if tiles:
        while len(tiles) < 12:
            tiles.append(np.full_like(tiles[0], 255))
        sheet = np.vstack([np.hstack(tiles[i:i + 3])
                           for i in range(0, 12, 3)])
        cv2.imwrite(os.path.join(ROOT, "results/q1_failures.png"), sheet)
    with open(os.path.join(ROOT, "results/q1_eval_predictions.csv"),
              "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    return metrics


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


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    model = load_model()
    metrics = {"simulated_camera_labels": eval_labels(model),
               "kaggle_real_photo_sequences_test": eval_kaggle_sequences(model),
               "provenance": "A synthetic simulated; B measured on Kaggle "
                             "photographed printed sequences (not parcel "
                             "labels, not our photographs)"}
    print(json.dumps(metrics, indent=2))
    json.dump(metrics, open(os.path.join(
        ROOT, "results/q1_metrics.json"), "w"), indent=2)
    # plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bd = metrics["simulated_camera_labels"]["by_distortion"]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(list(bd.keys()),
           [v["whole_number_exact_match"] * 100 for v in bd.values()],
           color="#0f766e")
    ax.set_ylabel("whole-number exact match %")
    ax.set_title("Q1 simulated camera labels by distortion (synthetic)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results/q1_by_distortion.png"), dpi=150)
    bk = metrics["kaggle_real_photo_sequences_test"]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(list(bk.keys()),
           [v["whole_number_exact_match"] * 100 for v in bk.values()],
           color="#3d7ea6")
    ax.set_ylabel("whole-number exact match %")
    ax.set_title("Kaggle photographed sequences, test split, by condition")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results/q1_kaggle_conditions.png"),
                dpi=150)
