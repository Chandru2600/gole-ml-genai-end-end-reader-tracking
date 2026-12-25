"""Synthetic parcel-label generation by compositing Kaggle glyph images.

Glyphs are composited from the Kaggle dataset images (assessment Q1 allows
compositing glyphs); no glyph shapes are hand-drawn or AI-generated.
Barcode (Code128) is rendered separately and never overlaid.
All names/addresses/companies are fictional.

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in
"""
import io, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import gole_pairs_for_id, make_tracking_id  # noqa: E402

def _latin_font(bold=False):
    names = (["DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf",
              "Arial Bold.ttf"] if bold else
             ["DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"])
    dirs = ["/usr/share/fonts/truetype/dejavu",
            "/usr/share/fonts/truetype/liberation",
            "/usr/share/fonts", "/Library/Fonts",
            os.path.join(os.environ["WINDIR"], "Fonts")
            if os.environ.get("WINDIR") else ""]
    for d in dirs:
        for n in names:
            p = os.path.join(d, n)
            if os.path.isfile(p):
                return p
    return os.path.join(dirs[0], names[0])  # default; error names it


FONT = _latin_font()
FONTB = _latin_font(bold=True)
COMPANIES = ["SwiftKart Logistics", "Deccan Parcel Co.", "NorthBridge Couriers",
             "Lotus Freight Lines", "AstraShip Services"]
NAMES = ["A. Sharma", "R. Iyer", "K. Patel", "M. Khan", "S. Reddy",
         "P. Nair", "D. Bose", "V. Kulkarni"]
STREETS = ["14 MG Road", "221 Lake View Layout", "9 Industrial Estate",
           "77 Station Road", "5 Temple Street", "310 Ring Road"]
CITIES = ["Bengaluru 560001", "Pune 411001", "Hyderabad 500001",
          "Chennai 600001", "Hubballi 580020", "Mysuru 570001"]


def _resolve_pua_ttf():
    """Locate the official GoleStandard PUA font (unmodified).

    Search order: $GOLE_PUA_TTF, then <repo>/node_modules (created by
    `npm install @gole-number-system/gole-core`, which depends on
    @esetu-solutions/gole-number-system-fonts), then a fonts checkout
    from scripts/download_fonts.py, then ./node/node_modules.
    The font file itself is never bundled in this repository.
    """
    env = os.environ.get("GOLE_PUA_TTF")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    rels = [
        os.path.join("node_modules", "@esetu-solutions",
                     "gole-number-system-fonts", "fonts", "PUA",
                     "GoleStandard_PUA.ttf"),
        os.path.join("gole-number-system-fonts", "fonts", "PUA",
                     "GoleStandard_PUA.ttf"),
        os.path.join("node", "node_modules", "@esetu-solutions",
                     "gole-number-system-fonts", "fonts", "PUA",
                     "GoleStandard_PUA.ttf"),
    ]
    candidates = [os.path.join(base, rel)
                  for base in (os.path.normpath(os.path.join(here, "..")),
                               here, os.getcwd())
                  for rel in rels]
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return candidates[0]  # default; error at use site names this path


GOLE_PUA_TTF = _resolve_pua_ttf()


def font_glyph(pair, size, ink=(10, 10, 10)):
    """Render one Gole glyph with the official GoleStandard PUA font
    (chr(0xE441+pair)). Returns (RGB image, alpha mask), size x size."""
    from PIL import ImageDraw, ImageFont
    ch = chr(0xE441 + int(pair))
    canvas = Image.new("L", (size * 2, size * 2), 0)
    d = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(GOLE_PUA_TTF, int(size * 1.5))
    bbox = d.textbbox((0, 0), ch, font=font)
    d.text(((size * 2 - (bbox[2] - bbox[0])) / 2 - bbox[0],
            (size * 2 - (bbox[3] - bbox[1])) / 2 - bbox[1]),
           ch, font=font, fill=255)
    mask = canvas.resize((size, size), Image.LANCZOS)
    glyph = Image.new("RGB", (size, size), ink)
    return glyph, mask


def glyph_mask(path, size):
    """Load a Kaggle glyph image, return (size x size) RGBA with ink kept,
    background transparent. Ink = pixels far from the corner background."""
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype(int)
    bg = np.median(np.concatenate([a[:5, :5].reshape(-1, 3),
                                   a[-5:, -5:].reshape(-1, 3)]), axis=0)
    dist = np.abs(a - bg).sum(axis=2)
    ink = dist > 90
    if ink.any():
        ys, xs = np.where(ink)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        im = im.crop((x0, y0, x1, y1))
        ink = ink[y0:y1, x0:x1]
    # square-pad
    w, h = im.size
    side = max(w, h)
    sq = Image.new("RGB", (side, side), tuple(bg.astype(int)))
    sq.paste(im, ((side - w) // 2, (side - h) // 2))
    mask = Image.new("L", (w, h), 0)
    mask.putdata((ink * 255).astype(np.uint8).ravel().tolist())
    sqm = Image.new("L", (side, side), 0)
    sqm.paste(mask, ((side - w) // 2, (side - h) // 2))
    return sq.resize((size, size), Image.LANCZOS), \
        sqm.resize((size, size), Image.LANCZOS)


def barcode_bits(digits):
    """Code 128 modules including the standard checksum and stop pattern."""
    import barcode
    return barcode.get("code128", digits).build()[0]


def barcode_image(payload_digits, width=520, height=110):
    """Centre integer-width bars, leaving at least 12 modules on each side."""
    bits = barcode_bits(payload_digits)
    unit = width // (len(bits) + 24)
    if unit < 1:
        raise ValueError("Insufficient width for Code 128 quiet zones")
    x = (width - unit * len(bits)) // 2
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    for bit in bits:
        if bit == "1":
            draw.rectangle((x, 1, x + unit - 1, height - 2), fill="black")
        x += unit
    return image


def make_tracking(rng, payload_len=None):
    """Fictional tracking ID: payload (leading zeros allowed) + mod-97
    check pair (see common.py for the format). Default payload lengths
    are even (6..18, total 8..20 digits) as in V1; an explicit odd
    payload_len (7..19, total 9..21 digits incl. 21-digit IDs) uses
    the length-tagged check pair so the reader can distinguish the
    padded odd-length ID from an even ID with a leading zero."""
    if payload_len is None:
        payload_len = rng.choice([6, 8, 8, 10, 10, 12, 12, 14, 16, 18])
    payload = "".join(rng.choice("0123456789") for _ in range(payload_len))
    if rng.random() < 0.25:  # force leading zeros sometimes
        k = rng.randint(1, 3)
        payload = "0" * k + payload[k:]
    return make_tracking_id(payload)


def render_label(tracking, glyph_paths, rng, layout=0):
    """Render one clean label. glyph_paths: dict pair_str -> image path.
    Returns (PIL image, annotation dict with gole region + digit boxes)."""
    W, H = 980, 620
    img = Image.new("RGB", (W, H), (252, 252, 250))
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, W - 9, H - 9], outline=(30, 30, 30), width=3)
    company = rng.choice(COMPANIES)
    d.text((36, 28), company, font=ImageFont.truetype(FONTB, 34),
           fill=(15, 60, 90))
    d.text((36, 76), "PARCEL LABEL  •  FRAGILE" if layout % 2 else
           "PARCEL LABEL", font=ImageFont.truetype(FONT, 22), fill=(90, 90, 90))
    d.line([36, 112, W - 36, 112], fill=(180, 180, 180), width=2)
    d.text((36, 128), "TO:", font=ImageFont.truetype(FONTB, 24), fill=(0, 0, 0))
    addr = [rng.choice(NAMES), rng.choice(STREETS), rng.choice(CITIES)]
    for i, line in enumerate(addr):
        d.text((110, 128 + i * 32), line,
               font=ImageFont.truetype(FONT, 26), fill=(20, 20, 20))
    d.text((640, 128), f"Wt: {rng.uniform(0.2, 9.9):.1f} kg",
           font=ImageFont.truetype(FONT, 24), fill=(20, 20, 20))
    d.text((640, 164), f"PIN {rng.randint(100000, 999999)}",
           font=ImageFont.truetype(FONT, 24), fill=(20, 20, 20))
    # Gole tracking region
    pairs = gole_pairs_for_id(tracking)  # odd IDs: leading pad pair
    n = len(pairs)
    cell = min(96, (W - 120) // max(n, 1))
    gw = cell * n
    gx, gy = (W - gw) // 2, 278
    d.text((36, gy - 40), "TRACKING (GOLE):",
           font=ImageFont.truetype(FONTB, 24), fill=(0, 0, 0))
    d.rectangle([gx - 14, gy - 14, gx + gw + 14, gy + cell + 14],
                outline=(15, 60, 90), width=3)
    boxes = []
    for i, pair in enumerate(pairs):
        if glyph_paths and pair in glyph_paths and rng.random() < 0.35:
            glyph, mask = glyph_mask(glyph_paths[pair], cell - 10)
        else:
            glyph, mask = font_glyph(pair, cell - 10)
        x = gx + i * cell + 5
        img.paste(glyph, (x, gy + 5), mask)
        boxes.append({"pair": pair, "x": x, "y": gy + 5,
                      "w": cell - 10, "h": cell - 10})
    # Barcode (untouched region)
    bc = barcode_image(tracking)
    bx, by = (W - bc.width) // 2, gy + cell + 56
    img.paste(bc, (bx, by))
    ann = {"tracking_number": tracking, "pairs": pairs,
           "gole_region": {"x": gx - 14, "y": gy - 14,
                           "w": gw + 28, "h": cell + 28},
           "digit_boxes": boxes,
           "barcode_region": {"x": bx, "y": by, "w": bc.width,
                              "h": bc.height},
           "layout": layout}
    return img, ann


def distort(img, rng, kind=None):
    """Camera-like distortion. Returns (image, kind). Coordinates are NOT
    tracked through distortion; evaluation uses end-to-end pipeline."""
    import cv2
    kinds = ["clean", "perspective", "rotation", "blur", "lowlight",
             "shadow", "noise_jpeg", "occlusion", "background"]
    kind = kind or rng.choice(kinds)
    a = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    h, w = a.shape[:2]
    if kind == "perspective":
        m = 70
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[rng.uniform(0, m), rng.uniform(0, m)],
                          [w - rng.uniform(0, m), rng.uniform(0, m)],
                          [w - rng.uniform(0, m), h - rng.uniform(0, m)],
                          [rng.uniform(0, m), h - rng.uniform(0, m)]])
        M = cv2.getPerspectiveTransform(src, dst)
        a = cv2.warpPerspective(a, M, (w, h), borderValue=(200, 195, 185))
    elif kind == "rotation":
        ang = rng.uniform(-14, 14)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, rng.uniform(0.9, 1.0))
        a = cv2.warpAffine(a, M, (w, h), borderValue=(205, 200, 190))
    elif kind == "blur":
        k = rng.choice([5, 7, 9])
        a = cv2.GaussianBlur(a, (k, k), 0)
        if rng.random() < 0.5:  # motion blur
            ker = np.zeros((9, 9), np.float32); ker[4, :] = 1 / 9
            a = cv2.filter2D(a, -1, ker)
    elif kind == "lowlight":
        a = np.clip(a.astype(np.float32) * rng.uniform(0.35, 0.6), 0, 255)
        a = a.astype(np.uint8)
    elif kind == "shadow":
        grad = np.linspace(rng.uniform(0.4, 0.7), 1.0, w, dtype=np.float32)
        a = np.clip(a.astype(np.float32) * grad[None, :, None], 0, 255)
        a = a.astype(np.uint8)
    elif kind == "noise_jpeg":
        noise = np.random.default_rng(rng.randint(0, 10**6)).normal(
            0, 9, a.shape)
        a = np.clip(a.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", a,
                               [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 65)])
        a = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    elif kind == "occlusion":
        x, y = rng.randint(0, w - 220), rng.randint(0, 160)
        cv2.rectangle(a, (x, y), (x + rng.randint(120, 220),
                                   y + rng.randint(40, 90)),
                      (120, 110, 100), -1)
    elif kind == "background":
        bg = np.full((h + 160, w + 160, 3),
                     (rng.randint(90, 170), rng.randint(80, 150),
                      rng.randint(70, 130)), np.uint8)
        bg[80:80 + h, 80:80 + w] = a
        a = bg
    return Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB)), kind
