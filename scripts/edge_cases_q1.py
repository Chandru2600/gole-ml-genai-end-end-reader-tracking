"""Q1 edge-case suite (V2): generated cases, expected accept/reject.

Covers odd-length IDs (incl. 21-digit), leading zeros, invalid lengths,
invalid checksums, partial symbols, empty/non-Gole/barcode-only/
unreadable images, 180-degree and portrait rotation. Odd-length
convention: see common.py (length-tagged check pair + left pad zero).

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in
"""
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "src")))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from clean_label import render_clean_label  # noqa: E402
from common import check_pair, make_tracking_id  # noqa: E402
from labels import barcode_image, FONT, FONTB  # noqa: E402

ROOT = os.path.normpath(os.path.join(_HERE, ".."))


def build_cases(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(20270505)
    cases = []

    def add(name, img_pil_or_bgr, truth, expect):
        path = os.path.join(out_dir, name + ".png")
        if isinstance(img_pil_or_bgr, Image.Image):
            img_pil_or_bgr.save(path)
        else:
            cv2.imwrite(path, img_pil_or_bgr)
        cases.append({"case": name, "image": path, "truth": truth,
                      "expect": expect})

    def label(tracking, label_id="E-001"):
        img, _ = render_clean_label(tracking, rng, label_id=label_id)
        return img

    # valid IDs: odd/even, leading zeros, 21-digit
    for name, payload in [
            ("odd_payload7", "1234567"),
            ("odd_payload9_leading_zero", "012345678"),
            ("odd_payload19_21digit", "1234567890123456789"),
            ("odd_21digit_leading_zeros", "0001234567890123456"),
            ("even_leading_zero_single", "012345"),
            ("even_leading_zeros_multiple", "00012345"),
            ("even_payload18_20digit", "987654321098765432"),
            ("even_min_payload6", "424242")]:
        tid = make_tracking_id(payload)
        add(name, label(tid), tid, "accept_exact")

    # invalid length: 6-digit total (payload 4) and 24-digit total
    short = "1234" + check_pair("1234")
    add("invalid_length_short6", label(short), short, "reject")
    long_payload = "1234567890123456789012"
    long_id = long_payload + check_pair(long_payload)
    add("invalid_length_long24", label(long_id), long_id, "reject")

    # invalid checksum (tampered check pair, valid length)
    good = make_tracking_id("5551234567")
    bad = good[:-2] + ("00" if good[-2:] != "00" else "11")
    add("invalid_checksum", label(bad), bad, "reject")
    # odd ID with legacy (untagged) check pair: glyphs are identical
    # to an even ID with a leading zero and read as that even ID --
    # the length tag is what makes an odd ID recognisable as odd
    legacy_odd = "7654321" + check_pair("7654321")
    add("odd_legacy_check_reads_as_even", label(legacy_odd),
        "0" + legacy_odd, "accept_exact")

    # partial symbols: occlude right part of the strip
    tid = make_tracking_id("2468135790")
    img = np.asarray(label(tid)).copy()
    img[330:560, 760:1180] = (120, 110, 100)
    add("partial_symbols_occluded",
        cv2.cvtColor(img, cv2.COLOR_RGB2BGR), tid, "reject")
    # cropped label (strip cut off at right edge)
    img2 = np.asarray(label(tid))[:, :820].copy()
    add("partial_label_cropped",
        cv2.cvtColor(img2, cv2.COLOR_RGB2BGR), tid, "reject")

    # empty / non-Gole / barcode-only / unreadable
    add("empty_image", Image.new("RGB", (1000, 700), (255, 255, 255)),
        None, "reject")
    photo = np.random.default_rng(7).integers(90, 200, (700, 1000, 3),
                                              dtype=np.uint8)
    photo = cv2.GaussianBlur(photo, (0, 0), 6)
    cv2.circle(photo, (300, 300), 120, (40, 90, 160), -1)
    cv2.rectangle(photo, (560, 180), (900, 520), (180, 120, 60), -1)
    add("non_gole_image", photo, None, "reject")
    bc_img = Image.new("RGB", (1000, 700), (255, 255, 255))
    bc = barcode_image(make_tracking_id("1357924680"),
                       width=700, height=180)
    bc_img.paste(bc, (150, 260))
    d = ImageDraw.Draw(bc_img)
    d.text((150, 180), "BARCODE ONLY", font=ImageFont.truetype(FONTB, 40),
           fill=(0, 0, 0))
    add("barcode_only", bc_img, None, "reject")
    tid2 = make_tracking_id("1122334455")
    unread = cv2.cvtColor(np.asarray(label(tid2)), cv2.COLOR_RGB2BGR)
    unread = cv2.GaussianBlur(unread, (31, 31), 0)
    noise = np.random.default_rng(3).normal(0, 28, unread.shape)
    unread = np.clip(unread.astype(float) + noise, 0, 255).astype(
        np.uint8)
    add("unreadable_heavy_blur_noise", unread, tid2, "reject")

    # rotations of a valid label
    tid3 = make_tracking_id("9988776655")
    base = label(tid3)
    add("rotated_180", base.rotate(180), tid3, "accept_exact")
    add("rotated_90_portrait", base.rotate(90, expand=True), tid3,
        "accept_exact")
    return cases


def run(out_dir=None, results_path=None):
    from pipeline import predict_image, load_model
    out_dir = out_dir or os.path.join(ROOT, "data/edge_cases_v2")
    cases = build_cases(out_dir)
    model = load_model()
    results = []
    for c in cases:
        res = predict_image(c["image"], model=model)
        pred = res.get("tracking_number")
        if c["expect"] == "accept_exact":
            ok = bool(res.get("accepted")) and pred == c["truth"]
        else:
            ok = not res.get("accepted")
        results.append({**{k: c[k] for k in ("case", "truth", "expect")},
                        "pred": pred, "accepted": bool(res.get("accepted")),
                        "mean_confidence": res.get("mean_confidence"),
                        "rejection_reasons":
                            res.get("rejection_reasons", []),
                        "pass": bool(ok)})
        print(("PASS" if ok else "FAIL"), c["case"], "truth", c["truth"],
              "pred", pred, "accepted", res.get("accepted"),
              res.get("rejection_reasons", []))
    summary = {"n": len(results),
               "passed": sum(r["pass"] for r in results),
               "failed": [r["case"] for r in results if not r["pass"]],
               "cases": results,
               "odd_length_convention":
                   "payload 6..19 digits + check pair; odd payloads use "
                   "a length-tagged mod-97 check pair and the glyph "
                   "encoding left-pads one zero; see common.py"}
    if results_path:
        os.makedirs(os.path.dirname(results_path), exist_ok=True)
        json.dump(summary, open(results_path, "w"), indent=2)
    return summary


if __name__ == "__main__":
    import argparse as _ap
    _ap.ArgumentParser(description=__doc__).parse_args()
    from labels import GOLE_PUA_TTF as _ttf
    from pipeline import MODEL_PATH as _mp
    if not os.path.isfile(_ttf) or not os.path.isfile(
            os.environ.get("GOLE_MODEL", _mp)):
        print("Edge cases need the official font (npm install")
        print("@gole-number-system/gole-core, or GOLE_PUA_TTF) and a")
        print("trained model (models/gole_two_head.keras or GOLE_MODEL).")
        print("See README 'Setup'/'Commands'.")
        sys.exit(2)
    run(results_path=os.path.join(ROOT, "results/q1_edge_cases.json"))
