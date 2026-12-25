"""Shared utilities: seeds, preprocessing, check-pair validation.

Tracking-ID format (V2, documented in docs/architecture.md):
- An ID is payload + 2-digit mod-97 check pair. Payload is 6..19 digits
  (leading zeros allowed, kept as a string), so the total ID is 8..21
  digits. 21 digits is the maximum (19-digit payload + check pair).
- Even-length IDs (even payload): legacy check pair, i.e. cc chosen so
  int(payload + cc) % 97 == 1. All V1 synthetic labels use this form.
- Odd-length IDs (odd payload): the Gole glyph encoding left-pads the
  digit string with a single "0" to whole pairs (gole-core semantics:
  "123" -> pairs 01, 23), so the glyphs alone cannot distinguish an
  odd-length ID from an even-length ID that genuinely starts with 0 --
  and neither can the plain mod-97 check, because a leading zero does
  not change the numeric value. Odd-length IDs therefore use a
  length-tagged check pair: cc chosen so
  int(f"{len(payload):02d}" + payload + cc) % 97 == 1.
  The reader tests both interpretations of a decoded pair string.
  Both can never pass at once: the two check equations differ by
  len(payload) * 10**(len(payload)+2), which is never 0 mod 97
  (97 is prime), so the disambiguation is exact, not probabilistic.
  An 'ambiguous' guard is kept anyway and rejects rather than guesses.
- A decoded pair string is 2*n digits for n glyphs (n = 4..11). For
  n = 11 the even interpretation would be 22 digits, which is never
  issued, so a leading-zero 22-digit decoding can only be a padded
  21-digit ID.

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in
"""
import os, random
import numpy as np

SEED = 20261225
IMG = 32  # model input is IMG x IMG grayscale

PAYLOAD_MIN, PAYLOAD_MAX = 6, 19
ID_MIN, ID_MAX = PAYLOAD_MIN + 2, PAYLOAD_MAX + 2  # 8..21 digits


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


def check_pair_length_tagged(payload_digits: str) -> str:
    """Check pair for odd-length IDs: cc so that
    int(f"{len(payload):02d}" + payload + cc) % 97 == 1. The length tag
    is what distinguishes a padded odd-length ID from an even-length ID
    with a genuine leading zero (see module docstring)."""
    if not payload_digits.isdigit() or not payload_digits:
        raise ValueError("payload must be a non-empty digit string")
    tagged = f"{len(payload_digits):02d}" + payload_digits
    r = int(tagged + "00") % 97
    return f"{98 - r:02d}"


def make_tracking_id(payload_digits: str) -> str:
    """payload (6..19 digits) -> full ID with the check pair for its
    parity: legacy mod-97 for even payloads, length-tagged for odd."""
    if not payload_digits.isdigit() or not (
            PAYLOAD_MIN <= len(payload_digits) <= PAYLOAD_MAX):
        raise ValueError(
            f"payload must be {PAYLOAD_MIN}..{PAYLOAD_MAX} digits")
    if len(payload_digits) % 2 == 0:
        return payload_digits + check_pair(payload_digits)
    return payload_digits + check_pair_length_tagged(payload_digits)


def gole_pairs_for_id(digits: str):
    """ID digit string -> list of 2-digit Gole pairs, left-padding a
    single '0' when the ID has odd length (gole-core semantics)."""
    padded = digits if len(digits) % 2 == 0 else "0" + digits
    return [padded[i:i + 2] for i in range(0, len(padded), 2)]


def validate_tracking(decoded: str) -> dict:
    """Validate a decoded Gole pair string (even length, 2 digits per
    glyph) and recover the canonical ID.

    Returns dict with keys:
      digits      canonical ID (odd-length IDs have the pad zero removed;
                  on failure, the decoded string unchanged)
      decoded     the input pair string
      length_ok   decoded length is issuable (8..22 chars = 4..11 pairs,
                  canonical ID 8..21 digits)
      check_ok    exactly one interpretation passes its check pair
      accepted    length_ok and check_ok and not ambiguous
      ambiguous   both even and odd interpretations pass (rejected)
      parity      'even' | 'odd' | None (interpretation that passed)
    """
    out = {"digits": decoded, "decoded": decoded, "length_ok": False,
           "check_ok": False, "accepted": False, "ambiguous": False,
           "parity": None}
    if not decoded or not decoded.isdigit() or len(decoded) % 2 != 0:
        return out
    # 4..11 glyphs; canonical ID 8..21 digits (22-char decoding is only
    # issuable as a padded 21-digit ID, handled by the odd branch).
    if not (ID_MIN <= len(decoded) <= ID_MAX + 1):
        return out
    even_ok = len(decoded) <= ID_MAX and int(decoded) % 97 == 1
    odd_ok = False
    if decoded.startswith("0"):
        cand = decoded[1:]               # strip the pad zero
        payload, cc = cand[:-2], cand[-2:]
        if ID_MIN <= len(cand) <= ID_MAX and len(payload) % 2 == 1:
            odd_ok = check_pair_length_tagged(payload) == cc
    out["length_ok"] = len(decoded) <= ID_MAX or decoded.startswith("0")
    if even_ok and odd_ok:
        out["ambiguous"] = True
        return out
    if even_ok:
        out.update(digits=decoded, check_ok=True, accepted=True,
                   parity="even")
    elif odd_ok:
        out.update(digits=decoded[1:], check_ok=True, accepted=True,
                   parity="odd")
    return out
