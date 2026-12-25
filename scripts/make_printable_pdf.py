"""Improved printable 120-label PDF (V2 clean design) + ground truth.

20 A4 pages, 6 labels/page, print at 100% scale. Tracking IDs cover
payload lengths 6..19 (odd and even totals 8..21 digits, incl.
21-digit and leading-zero IDs) with the check-pair convention in
common.py. Glyphs: official GoleStandard PUA font via labels.font_glyph.
All companies/hubs/addresses are fictional.

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in
"""
import csv, io, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "src")))
from clean_label import render_clean_label  # noqa: E402
from labels import barcode_bits, font_glyph  # noqa: E402
from labels import make_tracking  # noqa: E402

SEED = 20270404
PAYLOAD_LENS = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]


def generate_ids(n=120, seed=SEED, exclude=()):
    rng = random.Random(seed)
    ids, seen = [], set(exclude)
    i = 0
    while len(ids) < n:
        payload_len = PAYLOAD_LENS[i % len(PAYLOAD_LENS)]
        i += 1
        tracking = make_tracking(rng, payload_len=payload_len)
        # force a leading zero on every 5th label for coverage
        if len(ids) % 5 == 4 and not tracking.startswith("0"):
            from common import make_tracking_id
            payload = "0" + tracking[1:-2]
            tracking = make_tracking_id(payload)
        if tracking in seen:
            continue
        seen.add(tracking)
        ids.append(tracking)
    return ids


def _draw_label_vector(c, x, y, w, meta, tracking, label_id):
    """Draw one label as vector text/rects + glyph/barcode images.
    Coordinates mirror clean_label's 1200x760 design space."""
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase.pdfmetrics import stringWidth
    h = w * 760 / 1200
    sx, sy = w / 1200, h / 760

    def X(v):
        return x + v * sx

    def Y(v):  # design y (top origin) -> PDF y
        return y + h - v * sy

    def text(vx, vy, s, size, bold=False, right=False, gray=0):
        font = "Helvetica-Bold" if bold else "Helvetica"
        c.setFont(font, size * sx)
        c.setFillGray(gray)
        tx = X(vx) - (stringWidth(s, font, size * sx) if right else 0)
        c.drawString(tx, Y(vy + size * 0.82), s)

    c.setStrokeGray(0); c.setLineWidth(1.1)
    c.rect(X(6), Y(754), 1188 * sx, 748 * sy)
    c.setFillGray(0)
    c.rect(X(6), Y(86), 1188 * sx, 80 * sy, stroke=0, fill=1)
    text(36, 28, f"{meta['company']}  /  {meta['service']}", 38, True,
         gray=1)
    text(1164, 28, label_id, 38, True, right=True, gray=1)
    text(36, 112, "SHIP TO  \u2022  HUB TRANSFER", 24, True)
    text(36, 146, meta["hub"], 46, True)
    text(36, 204, f"{meta['name']}, {meta['street']}", 30, gray=0.12)
    text(36, 242, f"Bay {meta['bay']:02d}, Example Park / {meta['city']}",
         30, gray=0.12)
    text(1164, 140, meta["zone"], 58, True, right=True)
    text(1164, 212, f"{meta['weight_kg']:.1f} kg  \u2022  "
         f"{meta['pieces']} pc", 28, right=True, gray=0.12)
    text(36, 302, "GOLE TRACKING ID", 26, True)
    c.setLineWidth(1.4)
    c.rect(X(36), Y(542), 1128 * sx, 200 * sy)
    p = c.beginPath()
    p.moveTo(X(36), Y(342)); p.lineTo(X(62), Y(342))
    p.lineTo(X(36), Y(368)); p.close()
    c.setFillGray(0); c.drawPath(p, stroke=0, fill=1)
    pairs = meta["pairs"]; n = len(pairs)
    cell = min(168, (1128 - 80) / max(n, 1))
    gx = 36 + (1128 - cell * n) / 2
    gy = 342 + (200 - cell) / 2
    for i, pair in enumerate(pairs):
        glyph, mask = font_glyph(pair, 320)
        rgba = glyph.convert("RGBA"); rgba.putalpha(mask)
        buf = io.BytesIO(); rgba.save(buf, format="PNG"); buf.seek(0)
        c.drawImage(ImageReader(buf), X(gx + i * cell), Y(gy + cell),
                    width=cell * sx, height=cell * sy, mask="auto")
    # One PDF point per module gives whole pixels at multiples of 72 dpi.
    bits = barcode_bits(tracking)
    unit = min(1.0, (w - 16) / (len(bits) + 24))
    start = X(600) - len(bits) * unit / 2
    c.setFillGray(0)
    import re
    for run in re.finditer("1+", bits):
        c.rect(start + run.start() * unit, Y(682), len(run.group()) * unit,
               104 * sy, fill=1, stroke=0)
    text(36, 706, "DRAFT  \u2022  TEST CONSIGNMENT  /  NOT FOR SHIPPING",
         22, True)
    text(1164, 706, "Fictional data", 22, right=True, gray=0.25)
    return h



def build_pdf(path, n=120, seed=SEED, exclude=(), label_png_dir=None):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    rng = random.Random(seed + 1)
    ids = generate_ids(n, seed, exclude)
    c = canvas.Canvas(path, pagesize=A4)
    c.setTitle("Gole parcel labels - 120 fictional print-test labels")
    c.setAuthor("eSetu Gole assessment (AI-assisted)")
    W, H = A4
    rows = []
    per_page = 6
    pages = (n + per_page - 1) // per_page
    for i, tracking in enumerate(ids):
        slot = i % per_page
        page = i // per_page + 1
        if slot == 0:
            c.setFont("Helvetica-Bold", 9)
            c.drawString(28, H - 26, "GOLE  /  PARCEL READER")
            c.drawCentredString(W / 2, H - 26,
                                "PRINT TEST  •  A4  /  100% SCALE  •  "
                                "DO NOT FIT TO PAGE")
            c.drawRightString(W - 28, H - 26, f"{page:02d}  /  {pages:02d}")
            c.setFont("Helvetica", 7.5)
            c.drawString(28, 22, "Gole Number System™ by eSetu Solutions "
                         "Pvt. Ltd. – https://www.esetu.in")
            c.drawRightString(W - 28, 22,
                              "Fictional data  /  Not for shipping")
        label_id = f"G-{i + 1:03d}"
        img, meta = render_clean_label(tracking, rng, label_id=label_id,
                                       size=(1000, 633))
        if label_png_dir:
            os.makedirs(label_png_dir, exist_ok=True)
            img.save(os.path.join(label_png_dir, label_id + ".png"))
        col, row = slot % 2, slot // 2
        x = 28 + col * (W / 2 - 20)
        w = W / 2 - 48
        h = (H - 92) / 3 - 12
        y = H - 44 - (row + 1) * (h + 10)
        lh = w * 760 / 1200
        ly = y + (h - lh) / 2
        # dashed cut line
        c.saveState()
        c.setDash(3, 3)
        c.setStrokeColorRGB(0.55, 0.55, 0.55)
        c.rect(x - 4, ly - 4, w + 8, lh + 8)
        c.restoreState()
        _draw_label_vector(c, x, ly, w, meta, tracking, label_id)
        rows.append({"label_id": label_id, "page": page,
                     "position": slot + 1,
                     "tracking_number": tracking,
                     "payload": tracking[:-2],
                     "check_pair": tracking[-2:],
                     "parity": "odd" if len(tracking) % 2 else "even",
                     "n_digits": len(tracking),
                     "n_pairs": len(meta["pairs"]),
                     "company": meta["company"],
                     "service": meta["service"], "hub": meta["hub"]})
        if slot == per_page - 1 and i != n - 1:
            c.showPage()
    c.save()
    return rows


def write_ground_truth(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    import argparse as _ap
    _ap.ArgumentParser(description=__doc__).parse_args()
    from labels import GOLE_PUA_TTF as _ttf
    if not os.path.isfile(_ttf):
        print("Official Gole PUA font not found:", _ttf)
        print("Run: npm install @gole-number-system/gole-core")
        print("(or set GOLE_PUA_TTF; see README).")
        sys.exit(2)
    ROOT = os.path.normpath(os.path.join(_HERE, ".."))
    # exclude IDs used in train/dev/fresh/old sets when available
    exclude = set()
    for rel in ["data/labels_train/annotations.csv",
                "data/labels_eval/annotations.csv",
                "data/labels_dev_v2/annotations.csv",
                "data/labels_fresh_v2/annotations.csv",
                "data/parcel_sim_v2/annotations.csv"]:
        p = os.path.join(ROOT, rel)
        if os.path.isfile(p):
            exclude |= {r["tracking_number"]
                        for r in csv.DictReader(open(p))}
    docs = os.path.join(ROOT, "docs")
    os.makedirs(docs, exist_ok=True)
    pdf = os.path.join(docs, "printable_labels_120.pdf")
    rows = build_pdf(pdf, exclude=exclude,
                     label_png_dir=os.path.join(
                         ROOT, "results/printable_label_crops"))
    write_ground_truth(rows, pdf.replace(".pdf", "_ground_truth.csv"))
    print("wrote", pdf, len(rows), "labels; excluded pool", len(exclude))
