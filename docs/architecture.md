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
builds segmentation hypotheses several ways (ink column projection
with border-line/border-fragment removal and run split/merge, an
equal-cell sweep over all issuable symbol counts 4..11 placed over
the main ink-span cluster — which handles wide-margin strip designs
where glyphs are centred in a tall bordered strip and glyph pitch is
far below strip height — and unsharp/CLAHE/adaptive-threshold
variants) in both orientations. If a strong aspect-plausible
eligible reading exists (glyph pitch comparable to strip height),
the selection pool is restricted to aspect-plausible eligible
readings so spurious sweep counts cannot outscore it; wide-margin
designs fall back to the full eligible pool. Every segmented cell from every
hypothesis is classified in a single batched CNN call. Hypotheses
must pass completeness gates — ink coverage of the strip (>= 0.90;
dev accepted-exact winners all >= 0.984 — this gate is the defence
against a dropped leading `00` pair, which mod-97 cannot detect;
see `results/q1_leading_zero_investigation.md`), span
coverage, symbol-count/pitch consistency with strip height, boundary
clipping, empty/overfull cells — plus confidence thresholds (mean
>= 0.88, min >= 0.60; flipped readings need mean >= 0.90 and
multi-hypothesis agreement >= 2) and the check-pair validation
below. Scoring combines mean confidence, a modest check-pair bonus,
coverage and agreement terms, and aspect/orientation penalties.
(V1 scored by mean confidence + 0.6 for a passing check pair with no
completeness gates, which let truncated/flipped segmentations that
accidentally passed mod-97 beat the correct reading; see the failure
investigation in the assessment results.) Rejected readings return
explicit rejection reasons and a rescan recommendation when image
quality (blur/contrast) is the likely cause. Reported confidence
includes a Platt-calibrated estimate of whole-number exactness
(fitted on the dev set only).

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

- Payload is 6..19 digits (leading zeros kept, string throughout), so
  the total ID is 8..21 digits. A reading shorter than 8 digits can
  never be accepted.
- Even-length IDs: `check_pair(payload)` returns `cc` such that
  `int(payload + cc) % 97 == 1` (legacy scheme; all V1 labels).
- Odd-length IDs: the glyph encoding left-pads one `0` to whole pairs
  (gole-core semantics), so glyphs alone cannot distinguish an
  odd-length ID from an even ID with a genuine leading zero — and
  neither can the plain mod-97 check, since a leading zero does not
  change the numeric value. Odd-length IDs therefore use a
  **length-tagged check pair**: `cc` such that
  `int(f"{len(payload):02d}" + payload + cc) % 97 == 1`. The reader
  tests both interpretations; they can never both pass (the equations
  differ by `len(payload) * 10**(len(payload)+2)`, never 0 mod 97),
  so disambiguation is exact. An 11-pair decoding (22 digits) can
  only be a padded 21-digit ID, since 22-digit IDs are never issued.
- `validate_tracking(decoded_pairs)` returns the canonical ID
  (pad zero removed for odd IDs), parity, and accept/reject.

The pipeline accepts a reading only when validation passes and the
confidence thresholds in `predict_image` are met; otherwise it returns
the best reading with `accepted: false` and a failure category
(`detection`, `segmentation`, `orientation`, `classification`, or
`validation`, derived from pipeline diagnostics) instead of silently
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
3. **User-provided test kit (photorealistic simulation)** — 120
   synthetic camera views (`sim/*.jpg`, 1000x1000) of 120 digital
   label originals, provided by the user via Google Drive with
   ground truth and per-image conditions (surface/blur/brightness).
   Per the kit notes: fictional even-length IDs 8..20 digits, all
   mod-97 == 1, four AI-generated backgrounds repeat, generated with
   ChatGPT + AI parcel backgrounds, official gole-core rendering.
   Paired views, not 240 independent tests; simulation, **not**
   physical photography. Reader inputs were the sim images only
   (Gole strip only), scored after inference; kept out of training
   and tuning. The 15 separately uploaded media-library images are
   byte-identical duplicates of kit sim images (md5-verified) and
   are reported as a subset, never double-counted. Only a gallery
   figure and metrics are in this repo, not the full kit.
4. **Procedural parcel simulation** (`data/parcel_sim_v2/`,
   generated by `scripts/gen_parcel_sim.py` +
   `scripts/integrate_user_parcel.py`) — supplementary scenario
   variety: 85 procedural composites (clean-label artwork with
   official-font glyphs and Code128 on independently generated
   cardboard/envelope/plastic/wood/floor/concrete scenes with
   lighting, shadow, wrinkle, fold, occlusion, blur and print-fade
   effects; 41 close-up) plus the 15 user-provided images above.
   Simulation, **not** physical photography, reported separately.
   Thresholds were tuned only on a separate dev set (seed 20270101);
   the fresh test set (seed 20270202), the V1 300-label set
   (previously seen), the kit and the parcel simulation were not
   used for threshold tuning. One generalised segmentation fix
   (ink-span equal-cell sweep for wide-margin strips) was motivated
   by edge-case/clean-design failures and then re-evaluated on all
   sets; first-run parcel/printable numbers are preserved in the
   assessment results.
5. **Printable labels** — `docs/printable_labels_120.pdf` (clean
   design, consistent glyph sizes, odd/even lengths 8..21 digits,
   ground-truth CSV) is ready for a genuine print-and-photograph
   test; rendered-crop decodability is measured, but that is not a
   physical-photo result.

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
- Confidence thresholds/gates were tuned on the dev set only;
  calibrated confidence is a Platt fit on that dev set, not a
  guarantee on other distributions.

## AI assistance disclosure

This code and documentation were prepared with AI assistance as part of
the eSetu Gole ML assessment. Sources: the official
`@gole-number-system/gole-core` package and GoleStandard fonts
(eSetu Solutions), and the Kaggle Gole Numerals dataset. No glyph
shapes were hand-drawn or AI-generated; glyphs come from the official
font or from compositing dataset images.
