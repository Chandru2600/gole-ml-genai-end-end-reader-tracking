"""Q1 end-to-end Gole tracking-number reader (OpenCV + CNN), V2.

Pipeline: image-quality assessment -> orientation handling -> Gole-strip
detection (contours, incl. CLAHE/adaptive-threshold candidates) ->
perspective warp -> segmentation hypotheses (ink-projection with
border-line removal and run split/merge, equal-cell sweep over plausible
symbol counts, unsharp/CLAHE variants, both orientations) -> two-head
CNN classification -> decimal decoding -> completeness validation
(ink coverage, symbol-count/aspect consistency, boundary clipping,
multi-hypothesis agreement, calibrated confidence) + length/mod-97
check validation. A reading is accepted only if every gate passes;
otherwise it is returned rejected with reasons and a rescan flag when
image quality is the likely cause. The answer is read only from the
visible Gole glyphs: barcode, filename and metadata are never used.

V2 changes vs V1 (see results/q1_failure_investigation/): V1 scored
hypotheses by mean confidence + 0.6 for a passing check pair, which let
truncated/flipped segmentations that accidentally passed mod-97 beat
the correct reading. V2 gates on segmentation completeness first and
uses a smaller check bonus, an orientation penalty, agreement and
coverage terms, a minimum ID length (8 digits) and higher confidence
thresholds tuned on a separate dev set (seed 20270101).

V2 final correction (see results/q1_final_investigation/): the
aspect-mismatch score penalty and the aspect-plausible pool
restriction assumed glyph pitch ~= 0.82 x strip height, which is false
for wide-margin label designs (pitch ~= 0.31 x strip height) and varies
with candidate-crop tightness; both let wrong-count readings that
passed mod-97 by chance outrank the correct eligible reading. They are
removed. A symbol-spacing uniformity gate is added instead: an
inserted fragment cell (a detached piece of a glyph segmented as an
extra symbol) sits much closer to its neighbour than the median pitch
(min/median spacing 0.44-0.47 in the investigated false accepts vs
>= 0.83 for correct dev winners; gate 0.65, tuned on dev only).

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in
"""
import base64, math, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import normalise_glyph, validate_tracking  # noqa: E402

_MODEL = None
MODEL_PATH = os.environ.get(
    "GOLE_MODEL", os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "models",
        "gole_two_head.keras")))

# Acceptance gates / scoring weights. Tuned on the dev set
# (data/labels_dev_v2, seed 20270101) only; the fresh test set
# (seed 20270202) and the V1 300-label set were not used for tuning.
GATES = {
    "mean_conf": 0.88,        # mean per-pair confidence
    "min_conf": 0.60,         # weakest per-pair confidence
    "ink_coverage": 0.90,     # fraction of strip ink inside cell boxes;
    # dev accepted-exact winners were all >= 0.984 (n=286), so 0.90
    # keeps a wide margin below dev while rejecting segmentations
    # that drop a whole leading/trailing glyph (a dropped leading
    # "00" pair is invisible to mod-97; see
    # results/q1_leading_zero_investigation.md)
    "span_coverage": 0.55,    # cell span / ink span
    "pitch_ratio_lo": 0.25,   # cell pitch / strip height
    "pitch_ratio_hi": 1.35,
    "flip_mean_conf": 0.90,   # 180-degree readings need stronger evidence
    "flip_agreement": 2,      # ... and support from >=2 hypotheses
    "spacing_min_over_med": 0.65,  # min/median symbol-centre spacing;
    # inserted fragment cells sit at ~0.45, correct dev winners >= 0.83
}
WEIGHTS = {"check": 0.25, "coverage": 0.15, "agreement": 0.03,
           "flip": 0.05, "edge_clip": 0.20}
# Platt calibration of mean confidence -> P(whole number exact),
# fitted on the dev set (see results/q1_calibration.json).
CAL = {"a": 0.8814, "b": -0.8804}


def load_model(path=None):
    global _MODEL
    if _MODEL is None:
        import tensorflow as tf
        _MODEL = tf.keras.models.load_model(path or MODEL_PATH)
    return _MODEL


def calibrate(mean_conf):
    c = min(max(mean_conf, 0.05), 0.995)
    z = CAL["a"] * math.log(c / (1 - c)) + CAL["b"]
    return 1.0 / (1.0 + math.exp(-z))


def _order_points(pts):
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def _warp(img, quad):
    import cv2
    q = _order_points(quad)
    w = int(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))
    h = int(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])))
    if w < 80 or h < 30:
        return None
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(img, M, (w, h))


def _quads_from_edges(edges, shape):
    import cv2
    H, W = shape
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 0.008 * H * W or area > 0.60 * H * W:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) != 4:
            rect = cv2.minAreaRect(c)
            approx = cv2.boxPoints(rect).reshape(-1, 1, 2)
        q = _order_points(approx)
        w = np.linalg.norm(q[1] - q[0]); h = np.linalg.norm(q[3] - q[0])
        if h == 0:
            continue
        aspect = w / h
        # Gole strip: 4..11 square cells + padding -> aspect ~3..10
        if 2.2 <= aspect <= 11.5 and w > 0.25 * W:
            cands.append((area, approx))
    return cands


def _candidates(bgr):
    """Candidate Gole-strip quadrilaterals, best first. V1 Canny
    candidates plus CLAHE-enhanced edges (helps blur/low contrast);
    near-duplicates removed."""
    import cv2
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(blur, 50, 150),
                       np.ones((3, 3), np.uint8), iterations=1)
    cands = _quads_from_edges(edges, gray.shape)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    edges2 = cv2.dilate(cv2.Canny(cv2.GaussianBlur(clahe, (5, 5), 0),
                                  40, 120),
                        np.ones((3, 3), np.uint8), iterations=1)
    cands += _quads_from_edges(edges2, gray.shape)
    cands.sort(key=lambda t: -t[0])
    uniq = []
    for area, q in cands:
        if all(np.abs(q.reshape(4, 2) - u.reshape(4, 2)).mean() > 8
               for _, u in uniq):
            uniq.append((area, q))
    return [q for _, q in uniq[:8]]


def image_quality(bgr):
    """Blur/contrast/brightness assessment for rescan decisions."""
    import cv2
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    p5, p95 = (float(np.percentile(gray, 5)),
               float(np.percentile(gray, 95)))
    return {"laplacian_var": round(lap_var, 1),
            "contrast_p95_p5": round(p95 - p5, 1),
            "brightness_p95": round(p95, 1),
            "low_quality": bool(lap_var < 60 or (p95 - p5) < 60)}


def _ink_mask(gray, adaptive=False):
    """Binary ink mask of a strip with border lines removed.

    Long horizontal/vertical lines (the strip rectangle, which under
    perspective warp can run diagonally through the glyph row and merge
    several glyphs into one projection run) are detected by
    morphological opening and subtracted."""
    import cv2
    h, w = gray.shape
    if adaptive:
        bw = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 51, 12)
        ink = bw < 128
    else:
        th = min(np.median(gray) - 40, 200)
        ink = gray < th
    ink_u8 = (ink.astype(np.uint8)) * 255
    hk = cv2.getStructuringElement(cv2.MORPH_RECT,
                                   (max(15, w // 18), 1))
    horiz = cv2.morphologyEx(ink_u8, cv2.MORPH_OPEN, hk) > 0
    vk = cv2.getStructuringElement(cv2.MORPH_RECT,
                                   (1, max(15, h // 2)))
    vert = cv2.morphologyEx(ink_u8, cv2.MORPH_OPEN, vk) > 0
    ink = ink & ~horiz & ~vert
    ink[ink.mean(axis=1) > 0.85, :] = False
    ink[:, ink.mean(axis=0) > 0.85] = False
    # remove border-frame and corner-mark components: components
    # touching an edge that span most of the strip, or tiny edge specks
    ncomp, lab, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    for i in range(1, ncomp):
        x, y, cw, ch, area = stats[i]
        touches = x == 0 or y == 0 or x + cw >= w or y + ch >= h
        border_frag = ((x < 0.04 * w or x + cw > 0.96 * w) and ch > 0.35 * h
                       and cw < 0.06 * w) or \
                      ((y < 0.04 * h or y + ch > 0.96 * h) and cw > 0.35 * w
                       and ch < 0.06 * h)
        if border_frag or (touches and (cw > 0.6 * w or ch > 0.6 * h
                                        or area < 0.0008 * w * h)):
            ink[lab == i] = False
    return ink


def _runs_from_mask(ink):
    col = ink.any(axis=0)
    runs, start = [], None
    for i, v in enumerate(col):
        if v and start is None:
            start = i
        if not v and start is not None:
            runs.append([start, i]); start = None
    if start is not None:
        runs.append([start, len(col)])
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= 2:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    return [r for r in merged if r[1] - r[0] >= 4]


def _segment_detailed(strip_bgr, adaptive=False):
    """Ink-projection segmentation with run split/merge by expected
    cell pitch. Returns (cells, boxes) with boxes as (x0, x1) in strip
    coordinates, or None."""
    import cv2
    gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    inset_y, inset_x = max(4, int(0.10 * h)), max(6, int(0.02 * w))
    inner = gray[inset_y:h - inset_y, inset_x:w - inset_x]
    ih, iw = inner.shape
    if ih < 20 or iw < 60:
        return None
    ink = _ink_mask(inner, adaptive=adaptive)
    if ink.sum() < 50:
        return None
    runs = _runs_from_mask(ink)
    # drop residual border slivers at the very edges
    runs = [r for r in runs if not (r[1] - r[0] < 0.16 * 0.82 * ih
                                    and (r[0] <= 0.03 * iw
                                         or r[1] >= 0.97 * iw))]
    if not runs:
        return None
    pitch = 0.82 * ih  # expected glyph pitch from strip height
    # split runs much wider than one pitch at projection valleys
    col_ink = ink.sum(axis=0).astype(float)
    split = []
    for s, e in runs:
        k = int(round((e - s) / pitch))
        if k >= 2 and (e - s) > 1.45 * pitch:
            bounds = [s]
            for j in range(1, k):
                lo = int(s + (j - 0.35) * (e - s) / k)
                hi = int(s + (j + 0.35) * (e - s) / k)
                lo, hi = max(s + 2, lo), min(e - 2, hi)
                bounds.append(lo + int(np.argmin(col_ink[lo:hi])))
            bounds.append(e)
            split += [[bounds[j], bounds[j + 1]] for j in range(k)]
        else:
            split.append([s, e])
    # merge fragments of one glyph (centres closer than half a pitch)
    merged = []
    for r in split:
        if merged and (r[0] + r[1]) / 2 - (merged[-1][0] +
                                           merged[-1][1]) / 2 < 0.5 * pitch:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    runs = merged
    if not (2 <= len(runs) <= 11):
        return None
    ys = np.where(ink[:, runs[0][0]:runs[-1][1]].any(axis=1))[0]
    if len(ys) == 0:
        return None
    y0, y1 = max(0, ys.min() - 3), min(ih, ys.max() + 4)
    cells, boxes = [], []
    for s, e in runs:
        cells.append(inner[y0:y1, max(0, s - 3):e + 3])
        boxes.append((inset_x + max(0, s - 3), inset_x + e + 3))
    return cells, boxes


def _segment(strip_bgr):
    out = _segment_detailed(strip_bgr)
    return out[0] if out else None


def _equal_cells(strip_bgr, n):
    import cv2
    gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    inset_y, inset_x = max(2, int(0.10 * h)), max(2, int(0.02 * w))
    inner = gray[inset_y:h - inset_y, inset_x:w - inset_x]
    cell_w = inner.shape[1] / n
    cells = [inner[:, int(i * cell_w):int((i + 1) * cell_w)]
             for i in range(n)]
    boxes = [(inset_x + int(i * cell_w),
              inset_x + int((i + 1) * cell_w)) for i in range(n)]
    return cells, boxes


def _segment_equal(strip_bgr):
    """V1-compatible single equal-cell segmentation."""
    h, w = strip_bgr.shape[:2]
    if h <= 40:
        return None
    n = int(round((w - 0.2 * h) / (0.8 * h)))
    if n < 2 or n > 11:
        return None
    return _equal_cells(strip_bgr, n)[0]


def _plausible_counts(strip_bgr):
    """Symbol counts to sweep. Wide-margin strip designs (glyphs
    centred in a tall bordered strip) have glyph pitch far below the
    strip height, so count cannot be inferred from aspect alone;
    sweep all issuable counts and let completeness gates decide."""
    return list(range(4, 12))


def _ink_span_cols(band):
    """Column span of the main ink cluster (ignores isolated border
    specks separated by large empty gaps)."""
    w = band.shape[1]
    cols = np.where(band.sum(axis=0) >= max(2, 0.02 * band.shape[0]))[0]
    if len(cols) == 0:
        return cols
    gaps = np.where(np.diff(cols) > max(8, 0.04 * w))[0]
    segments = np.split(cols, gaps + 1)
    return max(segments, key=lambda s: band[:, s].sum())

def _equal_cells_ink(strip_bgr, n):
    """Equal cells over the ink span (middle band), expanded by a
    fraction of a pitch each side. Handles centred glyph rows with
    large empty strip margins."""
    import cv2
    gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    inset_y = max(2, int(0.10 * h))
    inner = gray[inset_y:h - inset_y, :]
    ink = _ink_mask(inner)
    ih = inner.shape[0]
    band = ink[int(0.2 * ih):int(0.8 * ih), :]
    cols = _ink_span_cols(band)
    if len(cols) == 0:
        return _equal_cells(strip_bgr, n)
    x0, x1 = float(cols.min()), float(cols.max() + 1)
    pitch = (x1 - x0) / n
    x0 = max(0.0, x0 - 0.32 * pitch)
    x1 = min(float(w), x1 + 0.32 * pitch)
    cell_w = (x1 - x0) / n
    cells, boxes = [], []
    for i in range(n):
        a, b = int(x0 + i * cell_w), int(x0 + (i + 1) * cell_w)
        cells.append(inner[:, a:b])
        boxes.append((a, b))
    return cells, boxes


def _hypothesis_features(strip_bgr, boxes, _cache={}):
    """Completeness features: ink coverage, span, pitch, edge clipping,
    empty/full cells. Computed on the strip the cells came from."""
    import cv2
    gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    inset_y = max(4, int(0.10 * h))
    key = id(strip_bgr)
    cached = _cache.get(key)
    if cached is None or cached[0] is not strip_bgr:
        if len(_cache) > 64:
            _cache.clear()
        cached = (strip_bgr, _ink_mask(gray[inset_y:h - inset_y, :]))
        _cache[key] = cached
    ink = cached[1]
    total = int(ink.sum())
    if total < 50 or not boxes:
        return {"ink_coverage": 0.0, "span_coverage": 0.0,
                "ink_fill": 0.0, "pitch_ratio": 0.0,
                "spacing_min_over_med": 0.0,
                "edge_clipped": True,
                "empty_cells": len(boxes), "full_cells": 0}
    covered = np.zeros(w, bool)
    for x0, x1 in boxes:
        covered[max(0, x0 - 2):min(w, x1 + 2)] = True
    ink_cov = float(ink[:, covered].sum() / total)
    _ih = ink.shape[0]
    cols = _ink_span_cols(ink[int(0.2 * _ih):int(0.8 * _ih), :])
    ink_span = max(cols.max() - cols.min() + 1, 1) if len(cols) else 1
    all_cols = np.where(ink.any(axis=0))[0]
    full_ink_span = max(all_cols.max() - all_cols.min() + 1, 1)
    cell_span = boxes[-1][1] - boxes[0][0]
    span_cov = float(min(cell_span / ink_span, 1.0))
    if len(boxes) > 1:
        centres = [(a + b) / 2 for a, b in boxes]
        spacings = np.diff(centres)
        pitch = float(np.median(spacings))
        spacing_min_over_med = float(spacings.min() / pitch) if pitch else 0.0
    else:
        pitch = float(boxes[0][1] - boxes[0][0])
        spacing_min_over_med = 1.0
    # ink hard against the left/right strip edge (after border-line
    # removal) suggests a clipped glyph / incomplete strip
    edge = max(2, int(0.01 * w))
    edge_clipped = bool(ink[:, :edge].mean() > 0.08 or
                        ink[:, -edge:].mean() > 0.08)
    empty = full = 0
    ih = ink.shape[0]
    mid = ink[int(0.2 * ih):int(0.8 * ih), :]
    for x0, x1 in boxes:
        frac = float(ink[:, max(0, x0):min(w, x1)].mean())
        mid_frac = float(mid[:, max(0, x0):min(w, x1)].mean())
        empty += mid_frac < 0.002
        full += frac > 0.55
    ink_fill = float(min(full_ink_span / max(cell_span, 1), 1.0))
    return {"ink_coverage": round(ink_cov, 4),
            "span_coverage": round(span_cov, 4),
            "ink_fill": round(ink_fill, 4),
            "pitch_ratio": round(pitch / h, 4),
            "spacing_min_over_med": round(spacing_min_over_med, 4),
            "edge_clipped": edge_clipped,
            "empty_cells": int(empty), "full_cells": int(full)}


def _png_b64(bgr_or_gray):
    import cv2
    ok, enc = cv2.imencode(".png", bgr_or_gray)
    return "data:image/png;base64," + base64.b64encode(enc).decode()


def _gate_failures(hyp):
    """Acceptance-gate failures for one hypothesis (empty = eligible)."""
    fails = []
    if not hyp["val"]["accepted"]:
        fails.append("check_pair" if hyp["val"]["length_ok"]
                     else "invalid_length")
        if hyp["val"].get("ambiguous"):
            fails.append("ambiguous_parity")
    if hyp["mean_conf"] < GATES["mean_conf"]:
        fails.append("low_mean_confidence")
    if hyp["min_conf"] < GATES["min_conf"]:
        fails.append("low_min_confidence")
    f = hyp["features"]
    if f["ink_coverage"] < GATES["ink_coverage"]:
        fails.append("incomplete_strip_coverage")
    if f["span_coverage"] < GATES["span_coverage"]:
        fails.append("incomplete_strip_span")
    if f.get("ink_fill", 1.0) < 0.45:
        fails.append("cells_extend_beyond_ink")
    if not (GATES["pitch_ratio_lo"] <= f["pitch_ratio"]
            <= GATES["pitch_ratio_hi"]):
        fails.append("symbol_count_inconsistent")
    if f["edge_clipped"]:
        fails.append("boundary_clipping")
    if f["empty_cells"]:
        fails.append("empty_cells")
    if f["full_cells"]:
        fails.append("overfull_cells")
    if f.get("spacing_min_over_med", 1.0) < GATES["spacing_min_over_med"]:
        fails.append("irregular_symbol_spacing")
    if hyp["flip"] and (hyp["mean_conf"] < GATES["flip_mean_conf"]
                        or hyp["agreement"] < GATES["flip_agreement"]):
        fails.append("weak_flipped_reading")
    return fails


def predict_image(path, model=None, conf_threshold=None):
    """Read a parcel-label photo. Returns dict matching the demo UI
    contract plus diagnostics/rejection_reasons/quality. Never uses
    barcode/filename/metadata. conf_threshold is accepted for V1
    compatibility and ignored (gates in GATES apply)."""
    import cv2
    t0 = time.time()
    img = cv2.imread(path)
    if img is None:
        return {"error": "Could not read image file.", "accepted": False,
                "failure_category": "detection",
                "rejection_reasons": ["unreadable_image"],
                "rescan_recommended": True}
    H, W = img.shape[:2]
    scale = min(1.0, 1400 / max(H, W))
    if scale < 1.0:
        img = cv2.resize(img, (int(W * scale), int(H * scale)))
    quality = image_quality(img)
    p95 = np.percentile(img, 95)
    if p95 < 200:  # low-light: stretch brightness for detection/classify
        img = cv2.convertScaleAbs(img, alpha=min(2.2, 235 / max(p95, 1)))
    if img.shape[0] > img.shape[1] * 1.2:  # portrait: label likely rotated
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    model = model or load_model()

    hyps = []
    for qi, quad0 in enumerate(_candidates(img)[:6]):
        c = quad0.reshape(4, 2).mean(axis=0)
        quad = (c + (quad0.reshape(4, 2) - c) * 1.045).reshape(4, 1, 2)
        strip = _warp(img, quad)
        if strip is None:
            continue
        for flip in (False, True):
            s = cv2.rotate(strip, cv2.ROTATE_180) if flip else strip
            blur = cv2.GaussianBlur(s, (0, 0), 3)
            sharp = cv2.addWeighted(s, 2.2, blur, -1.2, 0)
            clahe = cv2.createCLAHE(clipLimit=2.0,
                                    tileGridSize=(8, 8)).apply(
                cv2.cvtColor(s, cv2.COLOR_BGR2GRAY))
            enhanced = cv2.cvtColor(
                cv2.addWeighted(clahe, 2.6,
                                cv2.GaussianBlur(clahe, (0, 0), 3),
                                -1.6, 0), cv2.COLOR_GRAY2BGR)
            variants = []
            for name, st, adaptive in [("seg", s, False),
                                       ("seg_adaptive", s, True),
                                       ("sharp_seg", sharp, False),
                                       ("enhanced_seg", enhanced, False)]:
                out = _segment_detailed(st, adaptive=adaptive)
                if out:
                    variants.append((name, st, out))
            for n in _plausible_counts(s):
                variants.append((f"equal{n}", s, _equal_cells_ink(s, n)))
            # full-strip equal cells for aspect-plausible counts
            # (standard designs where glyphs fill the strip width)
            sh, sw = s.shape[:2]
            for n in range(4, 12):
                if 0.60 <= (sw / n) / sh <= 1.20:
                    variants.append((f"equalfull{n}", s,
                                     _equal_cells(s, n)))
            for name, st, (cells, boxes) in variants:
                if cells:
                    hyps.append({"cand": qi, "flip": flip, "variant": name,
                                 "cells": cells, "boxes": boxes,
                                 "strip": s, "quad": quad,
                                 "features": _hypothesis_features(s, boxes)})
    ms = int((time.time() - t0) * 1000)
    if not hyps:
        return {"error": "Gole tracking region not detected; "
                         "please rescan the label.",
                "accepted": False, "processing_ms": ms,
                "failure_category": "detection",
                "rejection_reasons": ["no_gole_strip_detected"],
                "quality": quality, "rescan_recommended": True}

    all_cells = [c for h in hyps for c in h["cells"]]
    X = np.stack([normalise_glyph(c) for c in all_cells])[..., None]
    main_p, mod_p = model.predict(X, batch_size=256, verbose=0)
    pos = 0
    for h in hyps:
        pairs, confs = [], []
        for _ in h["cells"]:
            m = int(np.argmax(main_p[pos])); u = int(np.argmax(mod_p[pos]))
            pairs.append(f"{m}{u}")
            confs.append(float(np.sqrt(main_p[pos][m] * mod_p[pos][u])))
            pos += 1
        h["pairs"] = pairs
        h["confs"] = confs
        h["decoded"] = "".join(pairs)
        h["val"] = validate_tracking(h["decoded"])
        h["digits"] = h["val"]["digits"]
        h["mean_conf"] = float(np.mean(confs))
        h["min_conf"] = float(np.min(confs))
    # multi-hypothesis agreement: distinct (candidate, orientation,
    # variant-family) sources producing the same canonical ID
    support = {}
    for h in hyps:
        fam = h["variant"].split("equal")[0] + (
            "equal" if "equal" in h["variant"] else "")
        support.setdefault(h["digits"], set()).add(
            (h["cand"], h["flip"], fam))
    for h in hyps:
        h["agreement"] = len(support[h["digits"]])
        # No aspect/count term: expected symbol count cannot be inferred
        # from strip aspect (wide-margin designs have glyph pitch far
        # below strip height, and candidate crops vary in tightness).
        # Count plausibility is handled by the completeness gates
        # (coverage, pitch range, spacing uniformity, empty/full cells).
        h["score"] = (
            h["mean_conf"]
            + WEIGHTS["check"] * bool(h["val"]["accepted"])
            + WEIGHTS["coverage"] * h["features"]["ink_coverage"]
            + WEIGHTS["agreement"] * min(h["agreement"], 4)
            - WEIGHTS["flip"] * h["flip"]
            - WEIGHTS["edge_clip"] * h["features"]["edge_clipped"])
        h["gate_failures"] = _gate_failures(h)
    eligible = [h for h in hyps if not h["gate_failures"]]
    pool = eligible if eligible else hyps
    best = max(pool, key=lambda h: h["score"])
    accepted = bool(eligible) and best in eligible
    ms = int((time.time() - t0) * 1000)

    preview = img.copy()
    cv2.drawContours(preview, [best["quad"].astype(int)], -1,
                     (0, 160, 160), 4)
    diagnostics = {
        "candidate_index": best["cand"], "flip180": best["flip"],
        "variant": best["variant"], "n_cells": len(best["cells"]),
        "decoded_pairs": best["decoded"],
        "ink_coverage": best["features"]["ink_coverage"],
        "span_coverage": best["features"]["span_coverage"],
        "ink_fill": best["features"].get("ink_fill"),
        "pitch_ratio": best["features"]["pitch_ratio"],
        "spacing_min_over_med":
            best["features"].get("spacing_min_over_med"),
        "edge_clipped": best["features"]["edge_clipped"],
        "empty_cells": best["features"]["empty_cells"],
        "full_cells": best["features"]["full_cells"],
        "agreement": best["agreement"],
        "n_hypotheses": len(hyps), "n_eligible": len(eligible),
        "score": round(best["score"], 4),
        "parity": best["val"].get("parity"),
    }
    result = {
        "tracking_number": best["digits"],
        "pairs": best["pairs"],
        "confidences": [round(c, 4) for c in best["confs"]],
        "mean_confidence": round(best["mean_conf"], 4),
        "calibrated_confidence": round(calibrate(best["mean_conf"]), 4),
        "validation": {"length_ok": best["val"]["length_ok"],
                       "check_ok": best["val"]["check_ok"],
                       "accepted": accepted,
                       "ambiguous": best["val"].get("ambiguous", False),
                       "parity": best["val"].get("parity")},
        "accepted": accepted,
        "processing_ms": ms,
        "quality": quality,
        "diagnostics": diagnostics,
        "rejection_reasons": [] if accepted else best["gate_failures"],
        "rescan_recommended": bool(not accepted and (
            quality["low_quality"] or best["gate_failures"])),
        "detected_region": _png_b64(best["strip"]),
        "preview": _png_b64(preview),
        "segments": [_png_b64(c) for c in best["cells"]],
    }
    if not accepted:
        reasons = set(best["gate_failures"])
        if reasons & {"incomplete_strip_coverage", "incomplete_strip_span",
                      "symbol_count_inconsistent", "boundary_clipping",
                      "empty_cells", "overfull_cells",
                      "irregular_symbol_spacing"}:
            cat = "segmentation"
        elif "weak_flipped_reading" in reasons:
            cat = "orientation"
        elif reasons & {"low_mean_confidence", "low_min_confidence"}:
            cat = "classification"
        else:
            cat = "validation"
        result["failure_category"] = cat
        result["error"] = ("Reading not accepted ("
                           + ", ".join(best["gate_failures"])
                           + "); please rescan the label.")
    return result
