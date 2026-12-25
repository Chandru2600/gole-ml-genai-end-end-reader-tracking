"""Core tests (no TensorFlow, no model file, no network required).

Run from the repository root:

    python tests/test_core.py
    pytest tests/test_core.py        # optional, if pytest is installed

Covers the mod-97 check pair, tracking-number validation, glyph
normalisation, and a subset of the official gole-core adapter vectors
(tests/test_vectors.json, generated from @gole-number-system/gole-core).

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in
"""
import json
import math
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "src")))

import gole_adapter as g  # noqa: E402
from common import (check_pair, check_pair_length_tagged,  # noqa: E402
                    gole_pairs_for_id, make_tracking_id,
                    normalise_glyph, validate_tracking)

VECTORS_PATH = os.path.join(_HERE, "test_vectors.json")
SKIPPED = []


def test_check_pair_satisfies_mod97():
    for payload in ("1", "42", "00123", "948758", "12345678901234567890"):
        cc = check_pair(payload)
        assert len(cc) == 2 and cc.isdigit(), (payload, cc)
        assert int(payload + cc) % 97 == 1, (payload, cc)


def test_check_pair_rejects_bad_payload():
    for bad in ("", "12a3", " 12", "-5"):
        try:
            check_pair(bad)
        except ValueError:
            continue
        raise AssertionError(f"check_pair({bad!r}) should raise ValueError")


def test_validate_tracking_accepts_valid():
    payload = "948758"
    digits = payload + check_pair(payload)
    out = validate_tracking(digits)
    assert out["digits"] == digits and out["length_ok"] is True
    assert out["check_ok"] is True and out["accepted"] is True
    assert out["parity"] == "even" and out["ambiguous"] is False, out


def test_validate_tracking_rejects_tampered_check():
    payload = "948758"
    good = payload + check_pair(payload)
    bad = payload + ("00" if good[-2:] != "00" else "11")
    out = validate_tracking(bad)
    assert out["check_ok"] is False and out["accepted"] is False, out


def test_validate_tracking_rejects_bad_shapes():
    assert validate_tracking("")["accepted"] is False
    assert validate_tracking("123")["accepted"] is False        # odd length
    assert validate_tracking("12")["accepted"] is False         # too short
    assert validate_tracking("12ab")["accepted"] is False       # non-digit
    long_payload = "1" * 22
    too_long = long_payload + check_pair(long_payload)          # 24 digits
    out = validate_tracking(too_long)
    assert out["length_ok"] is False and out["accepted"] is False, out
    # V2 minimum length: a 4-digit truncation can never be accepted
    assert validate_tracking("1262")["accepted"] is False
    assert validate_tracking("1262")["length_ok"] is False


def test_normalise_glyph_shape_and_range():
    import numpy as np
    gray = np.full((40, 30), 255, np.uint8)
    gray[10:30, 12:18] = 0  # dark stroke on light background
    out = normalise_glyph(gray)
    assert out.shape == (32, 32), out.shape
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    assert float(out.max()) > 0.9  # ink maps near 1
    blank = normalise_glyph(np.full((20, 20), 255, np.uint8))
    assert blank.shape == (32, 32) and float(blank.max()) < 0.1


def _materialise(inp):
    kind = inp["kind"]
    if kind == "number":
        return inp["value"]
    if kind == "string":
        return inp["value"]
    if kind == "bigint":
        return int(inp["value"])
    if kind == "pua_text":
        return "".join(
            "".join(chr(g.GOLE_PUA_BASE + int(p)) for p in part)
            if isinstance(part, list) else part
            for part in inp["parts"])
    raise AssertionError(f"unknown input kind {kind!r}")


def test_adapter_official_vectors_subset():
    """First 3 vectors per function from the official gole-core set."""
    with open(VECTORS_PATH, encoding="utf-8") as fh:
        cases = json.load(fh)["cases"]
    per_fn = {}
    subset = []
    for case in cases:
        if per_fn.get(case["fn"], 0) < 3:
            subset.append(case)
            per_fn[case["fn"]] = per_fn.get(case["fn"], 0) + 1
    assert len(subset) >= 15, per_fn  # every adapter function represented
    for case in subset:
        fn = getattr(g, case["fn"])
        value = _materialise(case["input"])
        options = case["options"] or {}
        result = fn(value, **options) if options else fn(value)
        if case["expected_is_nan"]:
            assert isinstance(result, float) and math.isnan(result), case["id"]
            continue
        expected = case["expected"]
        if isinstance(expected, str):
            assert result == expected, (case["id"], result, expected)
            assert [ord(c) for c in result] == case["expected_codepoints"]
        elif isinstance(expected, list):
            assert result == expected, (case["id"], result, expected)
        else:
            assert float(result) == float(expected), (case["id"], result)


def test_adapter_string_preserving_round_trip():
    parcel_id = "123456789012345678901"  # 21 digits: float would lose digits
    assert g.fromGoleString(g.toGole(parcel_id)) == "0" + parcel_id
    assert g.fromGoleString(g.toGolePUA(parcel_id)) == "0" + parcel_id
    assert g.fromGoleString(g.toGolePUA("00123")) == "000123"
    assert g.GOLE_PUA_BASE == 0xE441
    assert g.toGolePUA(99) == chr(0xE441 + 99)
    assert g.fromGolePUA(chr(0xE441 + 99)) == "99"

def test_pipeline_invalid_image_without_model_load():
    """Bad input is rejected before OpenCV/model loading (no TF needed)."""
    import pipeline
    assert pipeline._MODEL is None
    missing = os.path.join(_HERE, "definitely-not-an-image.png")
    out = pipeline.predict_image(missing)
    assert out["accepted"] is False and "error" in out, out
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fh:
        empty = fh.name
    with tempfile.NamedTemporaryFile(
            suffix=".png", delete=False, mode="wb") as fh:
        fh.write(b"this is not an image")
        text_file = fh.name
    try:
        for path in (empty, text_file):
            out = pipeline.predict_image(path)
            assert out["accepted"] is False and "error" in out, (path, out)
    finally:
        os.unlink(empty)
        os.unlink(text_file)
    assert pipeline._MODEL is None  # model was never loaded


def test_pipeline_default_model_path():
    import pipeline
    if os.environ.get("GOLE_MODEL"):
        assert pipeline.MODEL_PATH == os.environ["GOLE_MODEL"]
    else:
        expected = os.path.normpath(os.path.join(
            _HERE, "..", "models", "gole_two_head.keras"))
        assert pipeline.MODEL_PATH == expected, pipeline.MODEL_PATH



def test_odd_length_id_round_trip():
    # odd payload -> length-tagged check pair, glyph encoding pads one 0
    for payload in ("1234567", "012345678", "1234567890123456789",
                    "0001234567890123456"):
        tid = make_tracking_id(payload)
        assert len(tid) % 2 == 1 and len(tid) <= 21, tid
        decoded = "".join(gole_pairs_for_id(tid))
        assert decoded == "0" + tid
        out = validate_tracking(decoded)
        assert out["accepted"] is True and out["digits"] == tid, out
        assert out["parity"] == "odd", out


def test_odd_id_legacy_check_reads_as_even():
    # Glyphs of an odd ID with a legacy untagged check pair are
    # identical to an even ID with a leading zero, and validate as
    # that even ID -- which is exactly why odd IDs must use the
    # length-tagged check pair to be recognised as odd.
    legacy = "7654321" + check_pair("7654321")
    out = validate_tracking("0" + legacy)
    assert out["accepted"] is True and out["parity"] == "even", out
    assert out["digits"] == "0" + legacy, out
    tagged = "7654321" + check_pair_length_tagged("7654321")
    out = validate_tracking("0" + tagged)
    assert out["accepted"] is True and out["parity"] == "odd", out
    assert out["digits"] == tagged, out


def test_leading_zero_even_id_not_stripped():
    tid = make_tracking_id("00012345")  # even, genuine leading zeros
    out = validate_tracking(tid)
    assert out["accepted"] is True and out["digits"] == tid, out
    assert out["parity"] == "even", out


def test_make_tracking_id_rejects_bad_payload():
    for bad in ("12345", "1" * 20, "12a456", ""):
        try:
            make_tracking_id(bad)
        except ValueError:
            continue
        raise AssertionError(f"make_tracking_id({bad!r}) should raise")


def test_pipeline_gate_failures():
    """Completeness gates reject truncated/flipped/low-conf readings
    without needing a model."""
    import pipeline
    base = {"val": {"accepted": True, "length_ok": True,
                    "ambiguous": False},
            "mean_conf": 0.99, "min_conf": 0.95, "flip": False,
            "agreement": 3,
            "features": {"ink_coverage": 0.99, "span_coverage": 0.98,
                         "pitch_ratio": 0.85, "edge_clipped": False,
                         "empty_cells": 0, "full_cells": 0}}
    assert pipeline._gate_failures(base) == []
    trunc = {**base, "features": {**base["features"],
                                  "ink_coverage": 0.35,
                                  "span_coverage": 0.40}}
    assert "incomplete_strip_coverage" in pipeline._gate_failures(trunc)
    flipped = {**base, "flip": True, "mean_conf": 0.78, "agreement": 1}
    assert "weak_flipped_reading" in pipeline._gate_failures(flipped)
    low = {**base, "mean_conf": 0.70, "min_conf": 0.50}
    fails = pipeline._gate_failures(low)
    assert "low_mean_confidence" in fails
    assert "low_min_confidence" in fails
    clipped = {**base, "features": {**base["features"],
                                    "edge_clipped": True}}
    assert "boundary_clipping" in pipeline._gate_failures(clipped)
    # A dropped leading "00" pair passes mod-97 unchanged, so the
    # ink-coverage completeness gate is the only defence: a reading
    # covering 85% of strip ink (one glyph of ten missing) must fail,
    # while dev accepted-exact winners all covered >= 98.4%.
    assert pipeline.GATES["ink_coverage"] == 0.90
    dropped = {**base, "features": {**base["features"],
                                    "ink_coverage": 0.85}}
    assert "incomplete_strip_coverage" in \
        pipeline._gate_failures(dropped)


def test_calibration_monotonic():
    import pipeline
    vals = [pipeline.calibrate(c) for c in (0.5, 0.8, 0.9, 0.99)]
    assert vals == sorted(vals) and all(0 < v < 1 for v in vals), vals

def test_ink_span_ignores_border_specks():
    import numpy as np
    import pipeline
    band = np.zeros((60, 500), dtype=bool)
    band[10:50, 150:350] = True      # glyph row
    band[20:26, 12] = True           # border speck far left
    band[20:26, 488] = True          # border speck far right
    cols = pipeline._ink_span_cols(band)
    assert cols.min() == 150 and cols.max() == 349, (cols.min(), cols.max())


def test_equal_cells_ink_centred_glyph_row():
    import numpy as np
    import pipeline
    strip = np.full((140, 560, 3), 255, np.uint8)
    # four dark glyph blobs centred with wide empty margins
    for i in range(4):
        x = 180 + i * 55
        strip[45:95, x:x + 5] = 0
        strip[45:95, x + 29:x + 34] = 0
        strip[45:50, x:x + 34] = 0
        strip[90:95, x:x + 34] = 0
    cells, boxes = pipeline._equal_cells_ink(strip, 4)
    assert len(cells) == 4
    assert boxes[0][0] > 100 and boxes[-1][1] < 460, boxes


def _all_tests():
    return [(name, obj) for name, obj in sorted(globals().items())
            if name.startswith("test_") and callable(obj)]


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in _all_tests():
        try:
            fn()
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {name}: {exc}")
        except Exception as exc:  # unexpected error is also a failure
            failed += 1
            print(f"ERROR {name}: {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"PASS {name}")
    for item in SKIPPED:
        print(f"SKIP {item}")
    print(f"RESULT: {passed} passed, {failed} failed, "
          f"{len(SKIPPED)} skipped")
    sys.exit(1 if failed else 0)
