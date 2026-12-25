# Architecture — Q1 end-to-end Gole tracking-number reader

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

This document describes how the reader works. It contains no measured
results; numbers belong in the Results section of the repository README
and in `results/*.json`, filled from actual evaluation runs.

## Pipeline

```mermaid
flowchart TD
    A[Label image<br/>upload / camera / sample] --> B[Input guard<br/>file + image magic bytes]
    B -->|invalid| E[Error result<br/>accepted = false]
    B --> C[Resize, low-light stretch,<br/>portrait rotation]
    C --> D[Gole-strip candidates<br/>OpenCV contours, aspect filter]
    D --> F[Perspective warp<br/>per candidate quad]
    F --> G[Segmentation hypotheses<br/>ink column projection<br/>and equal-cell fallback,<br/>both orientations]
    G --> H[Glyph normalisation<br/>ink bbox crop, square pad,<br/>32x32, ink = 1]
    H --> I[Two-head CNN<br/>main digit + modifier digit<br/>per glyph, one batched call]
    I --> J[Decode pairs<br/>10 x main + modifier]
    J --> K[Hypothesis scoring<br/>mean confidence<br/>+ check-pair bonus]
    K --> L[Validation<br/>even length, max length,<br/>mod-97 check pair]
    L --> M[Result JSON<br/>tracking number, pairs,<br/>confidences, validation,<br/>detected region, segments]
```

The same flow in text: `src/pipeline.py:predict_image(path)` rejects
missing/empty/non-image files before loading OpenCV or the model, then
normalises brightness/orientation, finds candidate Gole-strip
quadrilaterals from contours, perspective-warps each candidate, and
builds segmentation hypotheses two ways (ink column projection inside
the warped strip, and an equal-cell fallback) in both orientations.
Every segmented cell from every hypothesis is classified in a single
batched CNN call. Each hypothesis is scored by mean per-pair
confidence plus a bonus when the mod-97 check pair passes; the best
hypothesis is validated and returned with an annotated preview, the
detected strip crop, and per-glyph segment crops.

The answer is read **only from the visible Gole glyphs**. The barcode,
filename, and image metadata are never used for decoding.

## Model

`src/model.py:build_two_head` builds a compact CNN for one glyph at a
time: input 32x32 grayscale, ink = 1, background = 0 (see
`src/common.py:normalise_glyph`, used identically in training and
inference). A Gole glyph encodes a decimal pair — the main symbol gives
the tens digit and the modifier gives the units digit — so the network
has two 10-way softmax heads (`main`, `modifier`) instead of one
100-way head, and the pair is derived as `10 * main + modifier`.
Depthwise-separable convolutions and global average pooling keep the
model small. Per-pair confidence reported by the pipeline is the
geometric mean of the two head probabilities for the chosen digits; it
is the model's own estimate, not a measured accuracy.

Training data (see `scripts/gen_glyphs.py`, `scripts/train_main.py`):
glyphs rendered with the official GoleStandard PUA font
(`chr(0xE441 + pair)`) with synthetic variation, plus glyphs segmented
from the Kaggle Gole Numerals dataset's photographed printed sequences
(official page splits kept). Model selection uses the Kaggle validation
split; the test split is not used for the decision.

## Check-pair scheme

Tracking numbers generated for this project carry a mod-97 check pair
(IBAN-style), implemented in `src/common.py`:

- `check_pair(payload)` returns the two digits `cc` such that
  `int(payload + cc) % 97 == 1`. Leading zeros in the payload are kept
  (the payload is handled as a string throughout).
- `validate_tracking(digits)` requires an even number of digits (whole
  Gole pairs), at least 4 digits, at most 22 digits including the check
  pair, and `int(digits) % 97 == 1`.

The pipeline accepts a reading only when validation passes and the
confidence thresholds in `predict_image` are met; otherwise it returns
the best reading with `accepted: false` and a failure category
(`detection`, `classification`, or `validation`) instead of silently
guessing. The check pair catches single-glyph misreads and most
transpositions, but it is an error-detection code, not a correction
code: a failed check means "reject and re-scan", not "fix the digit".

Note the scope of this scheme: it validates numbers that were issued
with this check pair (as the synthetic labels in this repo are). A
real-world Gole tracking number without a check pair would need the
length/confidence checks only, or its issuer's own validation rule.

## Synthetic labels and evaluation data

`src/labels.py` + `scripts/gen_labels.py` generate fictional parcel
labels: official-font glyph rendering (majority) with Kaggle glyph
compositing for diversity when a glyph bank is available, a separately
rendered Code128 barcode that is never overlaid on the Gole strip, and
camera-like distortions (clean, perspective, rotation, blur, low
light, shadow, noise/JPEG, occlusion, background). All names,
addresses, and companies on the labels are fictional.

Evaluation (`scripts/eval_q1.py`) has two distinct parts that must not
be conflated:

1. **Simulated camera-view labels** — synthetic labels generated
   independently of the training labels, distorted in software. These
   are simulations, not photographs.
2. **Kaggle photographed sequences** — real phone photographs of
   printed Gole number sheets from the Kaggle dataset (test split,
   per condition). These are genuine photographs, but of number
   sheets, not of parcel labels, and they were not taken by us.

## Limitations

- **Physical print-and-photograph requirement: unmet.** The assessment
  asks for labels printed and photographed in the real world. That was
  not done: no printer/camera work was performed by the author for this
  submission. `docs/printable_labels_120.pdf` (120 fictional labels
  with a ground-truth CSV) is prepared so the physical test can be run,
  but until someone prints, photographs, and evaluates those photos,
  there are **no physical-photo results** and simulated-camera numbers
  must not be presented as if they were.
- Simulated distortions approximate, but do not reproduce, real camera
  optics, print texture, glare, crumpled labels, or motion blur.
- Strip detection assumes the Gole strip is a roughly rectangular,
  high-contrast region with a wide aspect ratio; heavily occluded,
  curved, or very small strips can fail detection.
- Segmentation assumes glyphs do not touch each other; the equal-cell
  fallback assumes even spacing.
- The recogniser is trained on printed glyphs (font renders + Kaggle
  printed photos). Handwritten Gole is a different problem (see the Q3
  repository) and is out of scope here.
- Confidence thresholds and the check-pair bonus are heuristics chosen
  during development, not calibrated probabilities.

## AI assistance disclosure

This code and documentation were prepared with AI assistance as part of
the eSetu Gole ML assessment. Sources: the official
`@gole-number-system/gole-core` package and GoleStandard fonts
(eSetu Solutions), and the Kaggle Gole Numerals dataset. No glyph
shapes were hand-drawn or AI-generated; glyphs come from the official
font or from compositing dataset images.
