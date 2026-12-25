"""Dedicated sequential Q1 latency benchmark: single process, model
loaded once (load timed separately, excluded), 5 warm-up images,
wall time per predict_image over the first --n dataset images.

The dataset is generated data (not redistributed in this repo); point
--dataset at a directory containing annotations.csv + label images.
"""
import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path,
                    default=ROOT / "data" / "labels_fresh_v2",
                    help="dataset dir with annotations.csv "
                         "(default: <repo>/data/labels_fresh_v2)")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" /
                    "q1_latency_benchmark.json")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    ann = args.dataset / "annotations.csv"
    if not ann.is_file():
        print("Dataset not found:", args.dataset)
        print("Expected annotations.csv + label images there. Generate")
        print("label sets with scripts/gen_labels.py, or pass")
        print("--dataset <dir>. See README 'Commands'.")
        return 2
    from pipeline import MODEL_PATH, load_model, predict_image
    if not Path(os.environ.get("GOLE_MODEL", MODEL_PATH)).is_file():
        print("Model not found:",
              os.environ.get("GOLE_MODEL", MODEL_PATH))
        print("Train with scripts/train_main.py or set GOLE_MODEL.")
        return 2
    t0 = time.perf_counter()
    model = load_model()
    load_s = time.perf_counter() - t0
    rows = list(csv.DictReader(ann.open(encoding="utf-8")))[:args.n]
    paths = [str(args.dataset / r["image_id"]) for r in rows]
    for p in paths[:5]:
        predict_image(p, model=model)
    times = []
    for p in paths:
        t = time.perf_counter()
        predict_image(p, model=model)
        times.append((time.perf_counter() - t) * 1000)
    s = sorted(times)

    def pct(q):
        return s[min(len(s) - 1, int(q * len(s)))]

    out = {"methodology": "single-process sequential wall-clock per "
           "image, model loaded once before timing (load excluded, "
           "reported separately), 5 warm-up images, n=%d first "
           "images of %s" % (len(times), args.dataset.name),
           "hardware": platform.processor() or platform.machine(),
           "cpu_count": os.cpu_count(),
           "model_load_s": round(load_s, 3), "n": len(times),
           "mean_ms": round(statistics.mean(times), 2),
           "median_ms": round(statistics.median(times), 2),
           "p95_ms": round(pct(0.95), 2),
           "min_ms": round(min(times), 2),
           "max_ms": round(max(times), 2),
           "raw_ms": [round(x, 2) for x in times]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print({k: v for k, v in out.items() if k != "raw_ms"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
