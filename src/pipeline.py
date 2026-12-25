"""Q1 end-to-end Gole tracking-number reader (OpenCV + CNN).

Pipeline: orientation handling -> Gole-strip detection (contours) ->
perspective warp -> equal-cell segmentation -> two-head CNN classification
-> decimal decoding -> length + mod-97 check validation.
The answer is read only from the visible Gole glyphs: barcode, filename
and metadata are never used.

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in
"""
import base64, io, os, time
import numpy as np

from common import normalise_glyph, validate_tracking

_MODEL = None
MODEL_PATH = os.environ.get(
    "GOLE_MODEL", os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "models",
        "gole_two_head.keras")))


def load_model(path=None):
    global _MODEL
    if _MODEL is None:
        import tensorflow as tf
        _MODEL = tf.keras.models.load_model(path or MODEL_PATH)
    return _MODEL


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


def _candidates(bgr):
    """Candidate Gole-strip quadrilaterals from contours, best first."""
    import cv2
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    H, W = gray.shape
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
    cands.sort(key=lambda t: -t[0])
    # de-duplicate near-identical quads
    uniq = []
    for area, q in cands:
        if all(np.abs(q.reshape(4, 2) - u.reshape(4, 2)).mean() > 8
               for _, u in uniq):
            uniq.append((area, q))
    return [q for _, q in uniq[:8]]


def _segment(strip_bgr):
    """Segment glyphs by ink column projection inside the warped strip;
    fallback to equal cells. Returns list of gray cell images or None."""
    import cv2
    gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    inset_y, inset_x = max(4, int(0.12 * h)), max(8, int(0.035 * w))
    inner = gray[inset_y:h - inset_y, inset_x:w - inset_x]
    ih, iw = inner.shape
    th = min(np.median(inner) - 40, 200)
    ink = inner < th
    # remove horizontal border lines: rows >85% ink
    ink[ink.mean(axis=1) > 0.85, :] = False
    ink[:, ink.mean(axis=0) > 0.85] = False
    col = ink.any(axis=0)
    runs, start = [], None
    for i, v in enumerate(col):
        if v and start is None:
            start = i
        if not v and start is not None:
            runs.append([start, i]); start = None
    if start is not None:
        runs.append([start, len(col)])
    # merge runs separated by <=2 px (split strokes), drop specks
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= 2:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    runs = [r for r in merged if r[1] - r[0] >= 4]
    # drop strip border lines: edge-touching or tall thin full-height runs
    runs = [r for r in runs
            if not (r[0] <= 2 or r[1] >= iw - 2)
            and not ((r[1] - r[0]) < 0.14 * ih
                     and ink[:, r[0]:r[1]].mean() > 0.55)]
    if 2 <= len(runs) <= 11:
        ys = np.where(ink[:, runs[0][0]:runs[-1][1]].any(axis=1))[0]
        if len(ys) == 0:
            return None
        y0, y1 = max(0, ys.min() - 3), min(ih, ys.max() + 4)
        cells = []
        for s, e in runs:
            cells.append(inner[y0:y1, max(0, s - 3):e + 3])
        return cells
    # fallback: equal square cells, count corrected for strip padding
    n = int(round((iw / max(ih, 1)) * 1.12))
    if n < 2 or n > 11:
        return None
    cell_w = iw / n
    return [inner[:, int(i * cell_w):int((i + 1) * cell_w)]
            for i in range(n)]


def _segment_equal(strip_bgr):
    import cv2
    gray = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h <= 40:
        return None
    n = int(round((w - 0.2 * h) / (0.8 * h)))
    if n < 2 or n > 11:
        return None
    inset_y, inset_x = max(2, int(0.10 * h)), max(2, int(0.02 * w))
    inner = gray[inset_y:h - inset_y, inset_x:w - inset_x]
    cell_w = inner.shape[1] / n
    return [inner[:, int(i * cell_w):int((i + 1) * cell_w)]
            for i in range(n)]


def _classify(cells, model):
    X = np.stack([normalise_glyph(c) for c in cells])[..., None]
    main_p, mod_p = model.predict(X, verbose=0)
    pairs, confs = [], []
    for i in range(len(cells)):
        m, u = int(np.argmax(main_p[i])), int(np.argmax(mod_p[i]))
        pairs.append(f"{m}{u}")
        confs.append(float(np.sqrt(main_p[i][m] * mod_p[i][u])))
    return pairs, confs


def _png_b64(bgr_or_gray):
    import cv2
    ok, enc = cv2.imencode(".png", bgr_or_gray)
    return "data:image/png;base64," + base64.b64encode(enc).decode()


def predict_image(path, model=None, conf_threshold=0.45):
    """Read a parcel-label photo. Returns dict matching the demo UI
    contract. Never uses barcode/filename/metadata."""
    import cv2
    t0 = time.time()
    img = cv2.imread(path)
    if img is None:
        return {"error": "Could not read image file.", "accepted": False}
    # limit size for speed, keep aspect
    H, W = img.shape[:2]
    scale = min(1.0, 1400 / max(H, W))
    if scale < 1.0:
        img = cv2.resize(img, (int(W * scale), int(H * scale)))
    p95 = np.percentile(img, 95)
    if p95 < 200:  # low-light: stretch brightness for detection/classify
        img = cv2.convertScaleAbs(img, alpha=min(2.2, 235 / max(p95, 1)))
    if img.shape[0] > img.shape[1] * 1.2:  # portrait: label likely rotated
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    model = model or load_model()
    # collect hypotheses, classify every cell in ONE batched call
    hyps = []
    for quad in _candidates(img)[:6]:
        # expand quad slightly: contour approx can crop strip ends
        c = quad.reshape(4, 2).mean(axis=0)
        quad = (c + (quad.reshape(4, 2) - c) * 1.045).reshape(4, 1, 2)
        strip = _warp(img, quad)
        if strip is None:
            continue
        for flip in (False, True):
            s = cv2.rotate(strip, cv2.ROTATE_180) if flip else strip
            variants = [_segment(s), _segment_equal(s)]
            # unsharp-masked strip: separates glyphs merged by blur
            blur = cv2.GaussianBlur(s, (0, 0), 3)
            sharp = cv2.addWeighted(s, 2.2, blur, -1.2, 0)
            variants += [_segment(sharp), _segment_equal(sharp)]
            for cells in variants:
                if cells:
                    hyps.append((cells, s, quad))
    best = None
    if hyps:
        all_cells = [c for cells, _, _ in hyps for c in cells]
        X = np.stack([normalise_glyph(c) for c in all_cells])[..., None]
        main_p, mod_p = model.predict(X, batch_size=256, verbose=0)
        pos = 0
        for cells, s, quad in hyps:
            pairs, confs = [], []
            for _ in cells:
                m = int(np.argmax(main_p[pos])); u = int(np.argmax(mod_p[pos]))
                pairs.append(f"{m}{u}")
                confs.append(float(np.sqrt(main_p[pos][m] * mod_p[pos][u])))
                pos += 1
            digits = "".join(pairs)
            val = validate_tracking(digits)
            score = float(np.mean(confs)) + (0.6 if val["check_ok"] else 0)
            if best is None or score > best["score"]:
                best = {"score": score, "pairs": pairs, "confs": confs,
                        "digits": digits, "val": val, "strip": s,
                        "cells": cells, "quad": quad}
    ms = int((time.time() - t0) * 1000)
    if best is None:
        return {"error": "Gole tracking region not detected.",
                "accepted": False, "processing_ms": ms,
                "failure_category": "detection"}
    val = best["val"]
    mean_conf = float(np.mean(best["confs"]))
    accepted = bool(val["accepted"] and mean_conf >= conf_threshold
                    and min(best["confs"]) >= 0.25)
    # annotated preview
    import cv2 as _cv
    preview = img.copy()
    _cv.drawContours(preview, [best["quad"].astype(int)], -1, (0, 160, 160), 4)
    result = {
        "tracking_number": best["digits"],
        "pairs": best["pairs"],
        "confidences": [round(c, 4) for c in best["confs"]],
        "mean_confidence": round(mean_conf, 4),
        "validation": {"length_ok": val["length_ok"],
                       "check_ok": val["check_ok"], "accepted": accepted},
        "accepted": accepted,
        "processing_ms": ms,
        "detected_region": _png_b64(best["strip"]),
        "preview": _png_b64(preview),
        "segments": [_png_b64(c) for c in best["cells"]],
    }
    if not accepted:
        result["failure_category"] = (
            "validation" if mean_conf >= conf_threshold else "classification")
        result["error"] = ("Low confidence or check-pair validation failed; "
                           "number not accepted.")
    return result
