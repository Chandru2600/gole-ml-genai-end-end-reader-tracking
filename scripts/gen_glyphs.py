"""Build glyph datasets:
1) font_glyphs.npz  - synthetic variations rendered with official
   GoleStandard PUA font (npm @esetu-solutions/gole-number-system-fonts
   v1.0.2, unmodified). Train/val/test split by variation seed.
2) kaggle_glyphs.npz - glyphs segmented from Kaggle as_captured sequence
   crops (verified recipe), keeping official page splits.
Outputs float32 X in [0,1] ink=1, 32x32; y = pair 0..99.
"""
import csv, os, random, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)  # sibling scripts in scripts/
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "src")))
from common import normalise_glyph, set_seeds, SEED
from labels import GOLE_PUA_TTF

ROOT = os.path.normpath(os.path.join(_HERE, ".."))  # repo root

# Expected repo layout (all paths below are repo-relative):
#   data/kaggle/{metadata.csv,labels.csv,images/...}  Kaggle dataset
#       (scripts/download_dataset.py; not redistributed, see README)
#   data/*.npz, data/labels_train/, data/labels_eval/  generated data
#   models/   trained model files (added by the coordinator / training)
#   results/  metrics JSON + plots written by the training/eval scripts
#   node_modules/  from `npm install @gole-number-system/gole-core`
#       (bundles the official GoleStandard fonts; or set $GOLE_PUA_TTF)
DATA = os.path.join(ROOT, "data")


def render_pair(pair, size=160):
    ch = chr(0xE441 + pair)
    img = Image.new("L", (size, size), 255)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(GOLE_PUA_TTF, int(size * 0.92))
    bbox = d.textbbox((0, 0), ch, font=font)
    d.text(((size - (bbox[2] - bbox[0])) / 2 - bbox[0],
            (size - (bbox[3] - bbox[1])) / 2 - bbox[1]), ch, font=font, fill=15)
    return img


def vary(img, rng):
    """Camera/print-like variation of a rendered glyph."""
    a = np.asarray(img).astype(np.float32)
    # background grey + ink darkness
    bg = rng.uniform(165, 255); ink = rng.uniform(0, 80)
    a = ink + (a / 255.0) * (bg - ink)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    # scale / stretch
    sx, sy = rng.uniform(0.82, 1.12), rng.uniform(0.82, 1.12)
    img = img.resize((max(8, int(img.width * sx)),
                      max(8, int(img.height * sy))), Image.LANCZOS)
    canvas = Image.new("L", (190, 190), int(bg))
    canvas.paste(img, ((190 - img.width) // 2 + rng.randint(-8, 8),
                       (190 - img.height) // 2 + rng.randint(-8, 8)))
    img = canvas.rotate(rng.uniform(-9, 9), resample=Image.BILINEAR,
                        fillcolor=int(bg))
    if rng.random() < 0.35:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.8)))
    a = np.asarray(img).astype(np.float32)
    if rng.random() < 0.4:  # lighting gradient
        grad = np.linspace(rng.uniform(0.65, 1.0), 1.0, a.shape[1],
                           dtype=np.float32)
        a *= grad[None, :]
    if rng.random() < 0.5:  # sensor noise
        a += np.random.default_rng(rng.randint(0, 10**6)).normal(
            0, rng.uniform(3, 13), a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


def font_dataset(per_pair=420):
    rng = random.Random(SEED)
    base = {p: render_pair(p) for p in range(100)}
    X, y, split = [], [], []
    for pair in range(100):
        for i in range(per_pair):
            X.append(normalise_glyph(vary(base[pair], rng)))
            y.append(pair)
            split.append(0 if i < per_pair * 0.8 else
                         (1 if i < per_pair * 0.9 else 2))
    X = np.stack(X)[..., None].astype(np.float32)
    y = np.array(y); split = np.array(split)
    idx = np.random.default_rng(SEED).permutation(len(y))
    return X[idx], y[idx], split[idx]


def kaggle_glyphs():
    """Segment glyphs from as_captured gole crops; official splits kept."""
    meta = list(csv.DictReader(open(os.path.join(DATA, "kaggle",
                                                 "metadata.csv"))))
    labels = {r["row_id"]: r for r in csv.DictReader(
        open(os.path.join(DATA, "kaggle", "labels.csv")))}
    X, y, split, rows = [], [], [], []
    dropped = 0
    for r in meta:
        if r["script"] != "gole" or r["condition"] != "as_captured":
            continue
        a = np.asarray(Image.open(os.path.join(
            DATA, "kaggle", r["file"])).convert("L"))
        th = np.median(a) - 60
        ink = a < th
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
            dropped += 1
            continue
        ys = np.where(ink[:, runs[0][0]:runs[-1][1]].any(axis=1))[0]
        y0, y1 = max(0, ys.min() - 4), min(a.shape[0], ys.max() + 5)
        for (s, e), pair in zip(runs, pairs):
            crop = a[y0:y1, max(0, s - 3):e + 3]
            X.append(normalise_glyph(crop))
            y.append(int(pair)); split.append(r["split"]); rows.append(r["row_id"])
    print(f"kaggle glyphs {len(y)} dropped_rows {dropped}")
    return (np.stack(X)[..., None].astype(np.float32), np.array(y),
            np.array(split), np.array(rows))


if __name__ == "__main__":
    import argparse as _ap
    _ap.ArgumentParser(description=__doc__).parse_args()
    from labels import GOLE_PUA_TTF as _ttf
    if not os.path.isfile(_ttf):
        print("Official Gole PUA font not found:", _ttf)
        print("Run: npm install @gole-number-system/gole-core")
        print("(or set GOLE_PUA_TTF to the font file; see README).")
        sys.exit(2)
    if not os.path.isfile(os.path.join(DATA, "kaggle", "metadata.csv")):
        print("Kaggle dataset not found under data/kaggle/.")
        print("Run scripts/download_dataset.py (own Kaggle account) and")
        print("unzip it into data/kaggle/; see README.")
        sys.exit(2)
    os.makedirs(DATA, exist_ok=True)
    set_seeds()
    X, y, s = font_dataset()
    np.savez_compressed(os.path.join(DATA, "font_glyphs.npz"),
                        X=X, y=y, split=s)
    print("font", X.shape, {k: int((s == k).sum()) for k in (0, 1, 2)})
    X, y, s, rows = kaggle_glyphs()
    np.savez_compressed(os.path.join(DATA, "kaggle_glyphs.npz"),
                        X=X, y=y, split=s, row_id=rows)
    print("kaggle", X.shape, {k: int((s == k).sum())
                              for k in ("train", "validation", "test")})
