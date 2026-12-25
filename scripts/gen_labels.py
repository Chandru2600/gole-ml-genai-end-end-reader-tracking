"""Generate synthetic parcel labels:
- data/labels_train/ 5000 labels (distorted), annotations CSV/JSON
- data/labels_eval/ 300 independent simulated camera-view labels
- docs printable PDF (120 labels) via reportlab in repo1/docs/
Glyphs: official font rendering (majority) + Kaggle glyph compositing
(diversity) when a glyph bank is available. All fictional data.
"""
import csv, json, os, random, sys
import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)  # sibling scripts in scripts/
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "src")))
from common import SEED
from labels import render_label, distort, make_tracking

ROOT = os.path.normpath(os.path.join(_HERE, ".."))  # repo root

# Expected repo layout (all paths below are repo-relative):
#   data/kaggle/{metadata.csv,labels.csv,images/...}  Kaggle dataset
#       (scripts/download_dataset.py; not redistributed, see README)
#   data/*.npz, data/labels_train/, data/labels_eval/  generated data
#   models/   trained model files (added by the coordinator / training)
#   results/  metrics JSON + plots written by the training/eval scripts
#   node_modules/  from `npm install @gole-number-system/gole-core`
#       (bundles the official GoleStandard fonts; or set $GOLE_PUA_TTF)


def glyph_bank():
    """pair_str -> one Kaggle glyph crop image path (train split only)."""
    bank_dir = os.path.join(ROOT, "data/glyph_bank")
    if os.path.isdir(bank_dir):
        return {f[:2]: os.path.join(bank_dir, f)
                for f in os.listdir(bank_dir) if f.endswith(".png")}
    return {}


def build_glyph_bank():
    """Extract one clean crop per pair from Kaggle train split for
    compositing diversity (internal use, not redistributed)."""
    import csv as _csv
    if not os.path.isfile(os.path.join(ROOT, "data/kaggle/metadata.csv")):
        print("Kaggle data not found under data/kaggle/; "
              "generating font-only labels (see README setup).")
        return {}
    meta = list(_csv.DictReader(open(os.path.join(
        ROOT, "data/kaggle/metadata.csv"))))
    labels = {r["row_id"]: r for r in _csv.DictReader(open(os.path.join(
        ROOT, "data/kaggle/labels.csv")))}
    out = os.path.join(ROOT, "data/glyph_bank")
    os.makedirs(out, exist_ok=True)
    got = {}
    for r in meta:
        if r["script"] != "gole" or r["condition"] != "as_captured" \
                or r["split"] != "train":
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
        pairs = labels[r["row_id"]]["gole_glyphs"].split()
        if len(runs) != len(pairs):
            continue
        ys = np.where(ink[:, runs[0][0]:runs[-1][1]].any(axis=1))[0]
        y0, y1 = max(0, ys.min() - 4), min(a.shape[0], ys.max() + 5)
        for (s, e), pair in zip(runs, pairs):
            if pair not in got:
                crop = Image.fromarray(a[y0:y1, max(0, s - 3):e + 3])
                p = os.path.join(out, f"{pair}.png")
                crop.save(p); got[pair] = p
    print("glyph bank pairs:", len(got))
    return got


def _one(args):
    i, out_dir, seed = args
    rng = random.Random(seed + i * 7919)
    bank = glyph_bank()
    tracking = make_tracking(rng)
    img, ann = render_label(tracking, bank, rng, layout=i % 3)
    img, kind = distort(img, rng)
    name = f"label_{i:05d}.jpg"
    img.save(os.path.join(out_dir, name), quality=82)
    return {"image_id": name, "tracking_number": tracking,
            "n_pairs": len(ann["pairs"]), "distortion": kind,
            "gole_region": json.dumps(ann["gole_region"]),
            "digit_boxes": json.dumps(ann["digit_boxes"]),
            "split": os.path.basename(out_dir),
            "provenance": "synthetic"}


def generate(n, out_dir, seed, distort_all=True):
    os.makedirs(out_dir, exist_ok=True)
    from multiprocessing import Pool
    with Pool(4) as pool:
        rows = pool.map(_one, [(i, out_dir, seed) for i in range(n)],
                        chunksize=25)
    print(out_dir, len(rows))
    with open(os.path.join(out_dir, "annotations.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return rows


def printable_pdf(path, n=120, seed=999):
    """120 fictional labels, 6 per A4 page, for real print+photo testing
    (prepared; printing/photographing not performed by us)."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    import io
    rng = random.Random(seed)
    bank = glyph_bank()
    c = canvas.Canvas(path, pagesize=A4)
    W, H = A4
    rows = []
    for i in range(n):
        tracking = make_tracking(rng)
        img, ann = render_label(tracking, bank, rng, layout=i % 3)
        buf = io.BytesIO(); img.resize((500,316)).save(buf, format="JPEG", quality=62); buf.seek(0)
        slot = i % 6
        x = 28 + (slot % 2) * (W / 2 - 14)
        y = H - 28 - (slot // 2 + 1) * ((H - 56) / 3)
        c.drawImage(ImageReader(buf), x, y, width=W / 2 - 42,
                    height=(H - 56) / 3 - 14)
        c.setFont("Helvetica", 7)
        c.drawString(x, y - 9, f"Sheet label {i + 1:03d} (fictional)")
        rows.append({"label_no": i + 1, "tracking_number": tracking})
        if slot == 5 and i != n - 1:
            c.showPage()
    c.save()
    with open(path.replace(".pdf", "_ground_truth.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label_no", "tracking_number"])
        w.writeheader(); w.writerows(rows)
    print("printable pdf", path, n)


if __name__ == "__main__":
    build_glyph_bank()
    generate(5000, os.path.join(ROOT, "data/labels_train"), SEED)
    generate(300, os.path.join(ROOT, "data/labels_eval"), SEED + 777)
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    printable_pdf(os.path.join(ROOT, "docs", "printable_labels_120.pdf"))
