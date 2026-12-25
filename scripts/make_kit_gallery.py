"""Gallery figure for user-provided test-kit sim images.
Provenance printed on figure: photorealistic simulation (ChatGPT +
AI parcel backgrounds, per Dataset_notes.txt), NOT physical photos.
Reader inputs were sim/*.jpg only; scored after inference."""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
ROOT = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), ".."))

def make_gallery(pred_csv, data_dir, out_paths, n=20):
    rows = list(csv.DictReader(open(pred_csv)))
    ann = {r["image_id"]: r for r in csv.DictReader(
        open(os.path.join(data_dir, "annotations.csv")))}
    # diverse: round-robin by surface, include failures if any
    fails = [r for r in rows if r["exact"] != "True"][:4]
    sel, seen = list(fails), {r["image_id"] for r in fails}
    by_surface = {}
    for r in rows:
        by_surface.setdefault(ann[r["image_id"]]["surface"], []).append(r)
    i = 0
    while len(sel) < n:
        added = False
        for surf in sorted(by_surface):
            lst = by_surface[surf]
            if i < len(lst) and lst[i]["image_id"] not in seen:
                sel.append(lst[i]); seen.add(lst[i]["image_id"]); added = True
            if len(sel) >= n:
                break
        i += 1
        if not added and i > 200:
            break
    sel = sel[:n]
    cols, rows_n = 5, (len(sel) + 4) // 5
    tw, th, cap = 420, 420, 64
    sheet = np.full((rows_n * (th + cap) + 92, cols * tw + 24, 3),
                    255, np.uint8)
    cv2.putText(sheet, "User-provided test kit: photorealistic "
                "simulation - NOT physical photographs",
                (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (0, 0, 0), 2)
    cv2.putText(sheet, "120 sim images, 4 repeating AI backgrounds, "
                "paired digital originals; read from Gole strip only",
                (14, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (70, 70, 70), 1)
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
        cv2.putText(sheet, f"{r['image_id']}  "
                    f"{ann[r['image_id']]['surface']}"[:52],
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
                    default=os.path.join(ROOT, "results", "q1_kit_sim_predictions.csv"))
    ap.add_argument("--data-dir",
                    default=os.environ.get('GOLE_KIT_DIR', os.path.join(ROOT, "user_test_kit", "sim")),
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
        print("The user test kit is not redistributed in this repo; pass --data-dir <kit>/sim (annotations.csv + images) or set GOLE_KIT_DIR.")
        sys.exit(2)
    outs = args.out or [os.path.join(ROOT, "results", "q1_kit_sim_gallery.png"),
                        os.path.join(ROOT, "assets", "q1_kit_sim_gallery.png")]
    make_gallery(args.predictions, args.data_dir, outs)
