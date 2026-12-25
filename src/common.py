"""Shared utilities: seeds, preprocessing, check-pair validation.

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in
"""
import os, random
import numpy as np

SEED = 20261225
IMG = 32  # model input is IMG x IMG grayscale


def set_seeds(seed=SEED):
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        tf.config.threading.set_intra_op_parallelism_threads(4)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except Exception:
        pass


def normalise_glyph(gray):
    """uint8 grayscale glyph crop -> float32 IMGxIMG in [0,1], ink=1.

    Crops to ink bounding box (dark pixels), pads to square, resizes with
    PIL, inverts so ink is high. Deterministic; used identically in
    training and inference.
    """
    from PIL import Image
    g = np.asarray(gray)
    if g.ndim == 3:
        g = g.mean(axis=2)
    g = g.astype(np.uint8)
    ink = g < 160
    if ink.any():
        ys, xs = np.where(ink)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        pad = max(2, int(0.12 * max(y1 - y0, x1 - x0)))
        y0, x0 = max(0, y0 - pad), max(0, x0 - pad)
        y1, x1 = min(g.shape[0], y1 + pad), min(g.shape[1], x1 + pad)
        g = g[y0:y1, x0:x1]
    h, w = g.shape
    side = max(h, w)
    canvas = np.full((side, side), 255, np.uint8)
    canvas[(side - h) // 2:(side - h) // 2 + h,
           (side - w) // 2:(side - w) // 2 + w] = g
    img = Image.fromarray(canvas).resize((IMG, IMG), Image.LANCZOS)
    return (255.0 - np.asarray(img, np.float32)) / 255.0


def check_pair(payload_digits: str) -> str:
    """Mod-97 check pair (IBAN-style): choose cc so int(payload+cc) % 97 == 1.

    payload_digits: decimal string, may have leading zeros, kept as string.
    Returns two-character string '02'..'98'.
    """
    if not payload_digits.isdigit() or not payload_digits:
        raise ValueError("payload must be a non-empty digit string")
    r = int(payload_digits + "00") % 97
    return f"{98 - r:02d}"


def validate_tracking(digits: str) -> dict:
    """Validate a decoded tracking string: even length (whole Gole pairs),
    <= 22 digits incl. check pair (payload <= 20, total ID <= 21 per spec
    when odd payload padded), mod-97 check passes."""
    out = {"digits": digits, "length_ok": False, "check_ok": False,
           "accepted": False}
    if not digits or not digits.isdigit() or len(digits) % 2 != 0 or len(digits) < 4:
        return out
    out["length_ok"] = len(digits) <= 22
    out["check_ok"] = int(digits) % 97 == 1
    out["accepted"] = out["length_ok"] and out["check_ok"]
    return out
