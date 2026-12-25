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
from common import check_pair, normalise_glyph, validate_tracking  # noqa: E402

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
    assert out == {"digits": digits, "length_ok": True,
                   "check_ok": True, "accepted": True}, out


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
