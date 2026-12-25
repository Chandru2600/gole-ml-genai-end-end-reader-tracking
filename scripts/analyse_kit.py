"""Per-condition analysis for user test kit predictions (analysis only;
conditions never used for prediction or tuning).

The user test kit (images + conditions.json) is not redistributed in
this repo; pass --conditions / set GOLE_KIT_CONDITIONS to its
conditions.json. Predictions default to
results/q1_kit_sim_predictions.csv.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_q1 import _agg  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path,
                    default=ROOT / "results" /
                    "q1_kit_sim_predictions.csv")
    ap.add_argument("--conditions", type=Path,
                    default=Path(os.environ.get(
                        "GOLE_KIT_CONDITIONS",
                        ROOT / "user_test_kit" / "conditions.json")))
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" /
                    "q1_kit_sim_by_condition.json")
    args = ap.parse_args()
    for p in (args.predictions, args.conditions):
        if not p.is_file():
            print("Missing input:", p)
            print("The user test kit is not redistributed here; pass")
            print("--conditions <kit>/conditions.json (or set")
            print("GOLE_KIT_CONDITIONS) and --predictions <csv> from")
            print("scripts/eval_q1.py. See README.")
            return 2
    rows = list(csv.DictReader(args.predictions.open(encoding="utf-8")))
    cond = json.loads(args.conditions.read_text(encoding="utf-8"))
    for r in rows:
        gid = r["image_id"].replace(".jpg", "")
        r["surface"] = cond[gid]["surface"]
        r["blur"] = float(cond[gid]["blur"])
        r["brightness"] = cond[gid]["brightness"]
        r["exact"] = r["exact"] == "True"
        r["accepted"] = r["accepted"] == "True"
        r["detected"] = r["detected"] == "True"
        r["digit_correct"] = int(r["digit_correct"])
        r["digit_total"] = int(r["digit_total"])
        r["cer"] = float(r["cer"])

    def bins(key, edges):
        return {f"{edges[i]}-{edges[i + 1]}": _agg(
            [r for r in rows
             if edges[i] <= r[key] < edges[i + 1]
             or (i == len(edges) - 2 and r[key] == edges[i + 1])])
            for i in range(len(edges) - 1)}

    res = {"overall": _agg(rows),
           "by_surface": {k: _agg([r for r in rows
                                   if r["surface"] == k])
                          for k in sorted({r["surface"]
                                           for r in rows})},
           "by_blur": bins("blur", [0.35, 0.5, 0.65, 0.8, 0.9]),
           "by_brightness": bins("brightness", [80, 90, 95, 101]),
           "media_library_15_subset": _agg(
               [r for r in rows
                if r["image_id"].replace(".jpg", "") in
                {f"G-{i:03d}" for i in list(range(40, 44))
                 + list(range(110, 121))}]),
           "note": "media_library 15 images are byte-identical "
                   "duplicates of kit sim images (md5-verified); "
                   "subset reported, not double-counted"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
