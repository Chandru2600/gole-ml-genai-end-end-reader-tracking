"""Professional gallery figure for the parcel-simulation set.

Grid of diverse scenarios (user-provided + procedural) with truth /
prediction / accept status captions. Provenance is printed on the
figure: photorealistic simulation, not physical photographs.
"""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), ".."))


def make_gallery(pred_csv, data_dir, out_paths, n=20):
    rows = list(csv.DictReader(open(pred_csv)))
    ann = {r["image_id"]: r for r in csv.DictReader(
        open(os.path.join(data_dir, "annotations.csv")))}
    # diverse selection: user-provided first (up to 6), then one per
    # procedural scenario, then fill
    user = [r for r in rows if r["image_id"].startswith("user_")][:6]
    seen, proc = set(), []
    for r in rows:
        if r["image_id"].startswith("user_"):
            continue
        sc = ann[r["image_id"]]["scenario"]
        if sc not in seen:
            seen.add(sc); proc.append(r)
    sel = (user + proc)[:n]
    cols, rows_n = 5, (len(sel) + 4) // 5
    tw, th, cap = 420, 315, 64
    sheet = np.full((rows_n * (th + cap) + 92, cols * tw + 24, 3),
                    255, np.uint8)
    cv2.putText(sheet, "Photorealistic parcel-label simulation "
                "(procedural compositing + user-provided generated "
                "images) - NOT physical photographs",
                (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 2)
    cv2.putText(sheet, "Official-font Gole glyphs + Code128 composited "
                "on independently generated parcel scenes; fictional "
                "shipping data", (14, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (70, 70, 70), 1)
    for i, r in enumerate(sel):
        img = cv2.imread(os.path.join(data_dir, r["image_id"]))
        img = cv2.resize(img, (tw - 12, th - 8))
        x = 12 + (i % cols) * tw
        y = 80 + (i // cols) * (th + cap)
        sheet[y:y + th - 8, x:x + tw - 12] = img
        ok = r["exact"] == "True" and r["accepted"] == "True"
        rej = r["accepted"] != "True"
        color = (0, 140, 0) if ok else ((0, 140, 220) if rej
                                        else (0, 0, 220))
        status = "ACCEPTED" if ok else ("REJECTED" if rej
                                         else "FALSE ACCEPT")
        src = "user-provided" if r["image_id"].startswith("user_") \
            else ann[r["image_id"]]["scenario"]
        cv2.putText(sheet, f"{r['image_id']}  {src}"[:52],
                    (x, y + th + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                    (0, 0, 0), 1)
        cv2.putText(sheet, f"truth {r['truth']}", (x, y + th + 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 1)
        cv2.putText(sheet, f"pred  {r['pred'] or '-'}  {status}",
                    (x, y + th + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                    color, 1)
    for p in out_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        cv2.imwrite(p, sheet)
        print("gallery", p, sheet.shape)
    return sel


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions",
                    default=os.path.join(ROOT, "results", "q1_parcel_sim_predictions.csv"))
    ap.add_argument("--data-dir",
                    default=os.path.join(ROOT, "data", "parcel_sim_v2"),
                    help="directory with annotations.csv + images")
    ap.add_argument("--out", action="append", default=None,
                    help="output PNG (repeatable; default: results/ "
                         "and assets/)")
    args = ap.parse_args()
    if not os.path.isfile(args.predictions) or not os.path.isfile(
            os.path.join(args.data_dir, "annotations.csv")):
        print("Missing predictions or dataset annotations:")
        print(" ", args.predictions)
        print(" ", os.path.join(args.data_dir, "annotations.csv"))
        print("Generate it with scripts/gen_parcel_sim.py (+ scripts/integrate_user_parcel.py), or pass --data-dir <dir>.")
        sys.exit(2)
    outs = args.out or [os.path.join(ROOT, "results", "q1_parcel_sim_gallery.png"),
                        os.path.join(ROOT, "assets", "q1_parcel_sim_gallery.png")]
    make_gallery(args.predictions, args.data_dir, outs)
