# Q1 demo UI — Gole tracking-number reader

Local, fully offline demo for the end-to-end Gole parcel-label reader.
Vanilla HTML/CSS/JS (no build step, no CDN, no web fonts) plus a small
Flask server. The ML backend is separate: this app only defines and
renders the contract below.

## Run

From the repository root, with the assessment venv active (Flask is in
`requirements.txt`):

```bash
python app/server.py            # http://127.0.0.1:5000
PORT=8000 python app/server.py  # custom port
```

The server binds to `127.0.0.1` only. Opening `index.html` directly as a
file shows the UI, but prediction needs the server (the browser posts to
`/api/predict`).

## What the UI does

- Drag & drop, file picker, camera input (`capture="environment"`), and
  webcam capture via `getUserMedia` with a graceful fallback message.
- Sample buttons fetch `samples/sample1.png` … `sample3.png`. Samples are
  added by the coordinator; until then the buttons report that the sample
  is not available yet. Put sample files in `app/samples/` (preferred) or
  `<repo>/samples/` — the server checks both.
- Shows the original image preview, a loading state, and an error state.
- Renders the backend JSON: tracking number, per-pair confidence bars,
  validation badges, processing time, detected-region crop, segmented
  glyphs, and the raw JSON. Copy-result and download (JSON / .txt)
  buttons are included.
- Missing response fields render as "not reported" — the page never
  guesses or fabricates a value.

## Backend contract (for the coordinator)

Provide `src/pipeline.py` (relative to the repo root) exposing:

```python
def predict_image(path: str) -> dict:
    """Read the Gole tracking number from the label image at `path`."""
```

`app/server.py` imports it dynamically (reloading if the file changes).
If `src/pipeline.py` is missing, fails to import, or has no callable
`predict_image`, the API honestly returns
`503 {"error": "model not yet available"}` and the UI shows that state
with no result.

### Request

```
POST /api/predict
Content-Type: multipart/form-data
field "image": PNG / JPEG / WebP file, <= 10 MB
```

(The field name `file` is also accepted.) The server saves the upload to
a temporary file, passes its path to `predict_image`, and deletes it
afterwards.

### Response (200, JSON)

```json
{
  "tracking_number": "420731",
  "pairs": ["42", "07", "31"],
  "confidences": [0.98, 0.91, 0.87],
  "validation": {"length_ok": true, "check_ok": true, "accepted": true},
  "processing_ms": 123,
  "detected_region": "data:image/png;base64,...",
  "segments": ["data:image/png;base64,...", "...", "..."],
  "error": null
}
```

Field notes:

| Field | Type | Notes |
|---|---|---|
| `tracking_number` | string | Pairs joined in reading order. |
| `pairs` | string[] | One two-digit string per glyph, reading order. |
| `confidences` | number[] | 0..1, aligned index-for-index with `pairs`. The model's own estimate — label it as such, never as measured accuracy. |
| `validation.length_ok` | bool | Expected number of pairs found. |
| `validation.check_ok` | bool | Check pair matched. |
| `validation.accepted` | bool | Overall accept decision (normally `length_ok and check_ok`). |
| `processing_ms` | number | Backend processing time in milliseconds. |
| `detected_region` | string \| null | Base64 PNG **data URL** of the cropped Gole region, or `null`. |
| `segments` | string[] | Base64 PNG data URLs, one per segmented glyph, aligned with `pairs`. May be empty. |
| `error` | string \| null | On a handled failure (e.g. no Gole number found), return `200` with `error` set to a human-readable message and other fields empty/null; the UI shows the message. |

The example values above illustrate the *shape* only — they are not a
measured result.

### Error responses

| Status | Body | When |
|---|---|---|
| 400 | `{"error": "..."}` | No image field, empty file, or unsupported type. |
| 413 | `{"error": "image too large; limit is 10 MB"}` | Upload over 10 MB. |
| 500 | `{"error": "prediction failed in the model backend"}` | `predict_image` raised or returned a non-dict. |
| 503 | `{"error": "model not yet available"}` | `src/pipeline.py` / `predict_image` not present yet. |

`GET /api/health` returns `{"status": "ok", "model_available": true|false}`.

## Attribution & disclosure

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

This demo interface was built with AI assistance as part of the eSetu
Gole ML assessment. Predictions, when shown, come solely from the local
model backend.
