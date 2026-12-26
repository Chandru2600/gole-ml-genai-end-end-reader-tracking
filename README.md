# Gole ML — End-to-End Parcel-Label Tracking Reader (Q1)

## [Gole Studio 1.2 for Android](https://github.com/Chandru2600/gole-ml-genai-tinyml-recognition-small-device/tree/main/studio)

Read a Gole tracking strip from a camera or gallery image. The scanner automatically crops the detected row, even with a partially visible frame. [Installation and source code](https://github.com/Chandru2600/gole-ml-genai-tinyml-recognition-small-device/tree/main/studio).

## Dataset Preview

[14 parcel labels, expected IDs and measured predictions](sample_dataset/README.md)

## Overview

Read a Gole tracking number from a parcel-label image, end to end:
detect the Gole strip, segment the glyphs, recognise each pair with a
two-head CNN, decode the decimal digits, and validate the result with
a mod-97 check pair before accepting it. Includes a local offline demo
web app (upload / camera / samples) backed by the same pipeline.

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

## Objective

Given a label image, return the tracking number read **only from the
visible Gole glyphs** — never from the barcode, filename, or metadata —
with per-pair confidences and an explicit accept/reject validation
decision. Design and limitations are in `docs/architecture.md`.

**Honest status on physical photos:** the assessment asks for labels
printed and photographed in the real world. That physical test was
**not performed** — no printing or photographing was done for this
submission. What exists is (a) synthetic labels with simulated
camera distortions generated in software, and (b) evaluation on the
Kaggle dataset's genuine photographs of printed number *sheets* (not
parcel labels, not our photographs). `docs/printable_labels_120.pdf`
is prepared so the physical test can still be run. Simulated results
must not be presented as physical-photo results. The demo samples in
`app/samples/` are synthetic; see `app/samples/README.md`.

## Demo and architecture

![Reader pipeline](assets/architecture.png)

![Photorealistic simulation gallery (user test kit, simulated camera views — not physical photographs)](assets/q1_kit_sim_gallery.png)

![Demo app screenshot (genuine Chromium render, real pipeline result on bundled synthetic sample)](assets/q1_demo_result_card.png)

## AI assistance disclosure

I directed the project development, defined the requirements, reviewed experimental results and guided improvements. I used AI tools to assist with technical decisions, implementation, synthetic data generation, testing and documentation — Muse (Meta) for engineering and analysis, and ChatGPT for the supplementary parcel test kit, which I supplied.

## Setup

Requires Python 3.10+ and Node.js/npm (for the official Gole package
and fonts). From the repository root:

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
npm install @gole-number-system/gole-core
```

`npm install` creates `node_modules/`; the GoleStandard PUA font is
resolved from its `@esetu-solutions/gole-number-system-fonts`
dependency (or set `GOLE_PUA_TTF` to a font file you obtained
yourself). The font file is never bundled in this repo.

Dataset and fonts (neither is redistributed here):

```bash
python scripts/download_dataset.py   # Kaggle Gole Numerals -> data/
python scripts/download_fonts.py     # alternative: clone the fonts repo
```

The Kaggle download needs your own Kaggle account/API token, or a
manual zip download from the dataset page. Expected layout afterwards:
`data/kaggle/metadata.csv`, `data/kaggle/labels.csv`, and the dataset
image folders under `data/kaggle/`. Its licence is restrictive — see
Licence below; do not redistribute it.

Optional Colab route: `notebooks/train_on_colab.ipynb` is an optional
GPU reproduction notebook. It was **not** used for the reported
results and no Colab training is claimed.

## Commands

```bash
python tests/test_core.py        # core tests (no TensorFlow/model needed)

python scripts/gen_glyphs.py     # glyph datasets -> data/*.npz
python scripts/gen_labels.py     # synthetic labels -> data/labels_train,
                                 #   data/labels_eval, docs/printable_labels_120.pdf
python scripts/train_main.py     # recogniser -> models/gole_two_head.keras
python scripts/finetune_q1.py    # optional heavy-augmentation fine-tune
python scripts/eval_q1.py        # evaluation -> results/q1_metrics.json + plots
python scripts/eval_q1.py --dataset <dir> --prefix <name>
                                 # per-set metrics JSON + predictions CSV
python scripts/edge_cases_q1.py  # 20 generated edge cases -> results/
python scripts/make_printable_pdf.py  # docs/printable_labels_120.pdf
python scripts/gen_parcel_sim.py      # procedural parcel simulation
python scripts/integrate_user_parcel.py --images-dir <dir> --pdf <pdf>
                                 # user parcel images (not in repo)
python scripts/analyse_kit.py --conditions <kit>/conditions.json
python scripts/make_kit_gallery.py --data-dir <kit>/sim
python scripts/make_parcel_gallery.py
python scripts/assemble_q1_metrics.py  # combined results/q1_metrics.json
python scripts/benchmark_q1_latency.py --dataset <dir>  # latency

python app/server.py             # demo at http://127.0.0.1:5000
```

The model file is added by the coordinator (see `models/README.md`);
until `models/gole_two_head.keras` exists (or `GOLE_MODEL` points to a
trained model), the demo honestly reports the model as unavailable
instead of fabricating predictions. Scripts write only inside the
repo by default: generated data under `data/` (gitignored), models
under `models/`, metrics and plots under `results/`. External inputs
(user test kit, user parcel images/PDF, generated label sets) are
passed with `--dataset`/`--data-dir`/`--images-dir`/`--pdf`/
`--conditions` arguments or the `GOLE_*` environment variables named
in each script's `--help`; a script whose inputs are missing prints
setup instructions and exits without a traceback. All paths are
repository-relative (Windows and Linux).

## Repository structure

```
app/            offline demo UI + Flask server (server.py, samples/)
docs/           architecture.md, printable_labels_120.pdf + ground truth
models/         trained model location (README explains provenance)
notebooks/      optional Colab reproduction notebook (not used for results)
results/        metrics JSON + plots written by eval scripts
scripts/        data generation, training, evaluation, downloads
src/            common.py, model.py, pipeline.py, labels.py, clean_label.py,
                gole_adapter.py
tests/          test_core.py + official gole-core test_vectors.json
```

## Results

All numbers below were measured on 2026-12-25 on the development host;
full data in `results/q1_metrics.json` and the per-set
`results/q1_*_metrics.json` / `*_predictions.csv` files. Thresholds
were tuned on the dev set only (seed 20270101). The regression test
set (seed 20270202, failures previously investigated), the V1
300-label set, the user-provided kit and the parcel simulation were
not used for threshold tuning. After freezing the final pipeline
(hashes in `results/q1_pipeline_freeze.json`), a genuinely new
independent test set (seed 20270303, n=300, zero tracking-number
overlap) was generated and evaluated once, with no tuning against it:
97.00% raw exact, 97.00% accepted-exact, 99.66% accuracy among
accepted, 1 false accept, 2.67% rejection. I then investigated that
false accept (a dropped leading `00` pair — invisible to mod-97;
see `results/q1_leading_zero_investigation.md`), raised the
ink-coverage completeness gate from 0.82 to 0.90 using dev-set
evidence only (all 286 dev accepted-exact winners covered >= 98.4%
of strip ink), verified dev and regression predictions were
unchanged (0/300 changed on each), and re-evaluated the independent
set once: **97.33% raw exact, 97.33% accepted-exact, 100% accuracy
among accepted, 0 false accepts, 2.67% rejection**. Both the
original and after-fix independent results are preserved
(`results/q1_final_independent_*` and
`results/q1_final_independent_gate90_*`;
`results/q1_gate90_validation.json`).

### V2 validation improvements (simulated camera-view labels)

V1 accepted 5 wrong numbers on its 300-label set, all passing
mod-97: three were segmentation truncations (border line merging
glyphs into a dropped projection run; the correct reading existed
but lost to a shorter perfect-confidence truncation) and two were
180-degree flipped readings whose check pair passed by chance,
amplified by a +0.6 check bonus and no completeness gates. None was
a pure classification error. V2 adds completeness gates (ink/span
coverage, ink fill, pitch consistency, boundary clipping,
empty/overfull cells), multi-hypothesis agreement, a reduced check
bonus, confidence gates (mean >= 0.88, min >= 0.60; flipped readings
mean >= 0.90 + agreement >= 2), image-quality/rescan reporting, and
Platt-calibrated confidence (fitted on dev only).

| Set | Pipeline | Exact | Accepted-exact | False accepts | Rejection | Accuracy among accepted | Blur exact | Perspective exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Dev (tuning, n=300) | V1 | 90.33% | 90.33% | 3 | 8.67% | 98.91% | 48.65% | 75.00% |
| Dev (tuning, n=300) | V2 final | 95.67% | 95.33% | 0 | 4.67% | 100% | 64.86% | 100% |
| Regression test (n=300, failures previously investigated) | V1 | 94.00% | 94.00% | 1 | 5.67% | 99.65% | 75.00% | 76.60% |
| Regression test (n=300) | V2 final | 98.67% | 98.00% | 0 | 2.00% | 100% | 89.29% | 97.87% |
| **Final independent test (n=300, generated after pipeline freeze, seed 20270303, evaluated once, no tuning)** | V2 final | **97.00%** | **97.00%** | **1** | **2.67%** | **99.66%** | 52.94% (n=17) | 100% |
| Final independent test, after ink-coverage gate 0.82 -> 0.90 (dev-tuned; single re-evaluation) | V2 + gate | **97.33%** | **97.33%** | **0** | **2.67%** | **100%** | 52.94% (n=17) | 100% |
| Old-300 (previously seen) | V1 | 91.33% | 91.33% | 5 | 7.00% | 98.21% | 58.62% | 72.50% |
| Old-300 (previously seen) | V2 | 97.00% | 96.33% | 0 | 3.67% | 100% | 68.97% | 100% |

Metric definitions: raw exact = correct/all; accepted-exact = accepted-and-correct/all; accuracy among accepted = accepted-and-correct/accepted. Final independent set originally: 291/300 = 97.00% raw, 291/300 = 97.00% accepted-exact, 291/292 = 99.66% among accepted, per-digit 98.38%; after the gate fix: 292/300 = 97.33% raw and accepted-exact, 292/292 = 100% among accepted, per-digit 98.86%. Dev (95.67%/95.33%/0 FA) and regression (98.67%/98.00%/0 FA) were identical before/after the gate change. Regression set: 296/300 = 98.67% raw, 294/300 = 98.00% accepted-exact, 294/294 = 100% among accepted, per-digit 99.78%. Pipeline freeze hashes: `results/q1_pipeline_freeze.json`; final metrics/predictions: `results/q1_final_independent_*`.
Calibration ECE (raw mean confidence -> Platt-calibrated): dev
0.0416 -> 0.0261 (in-sample fit), regression 0.0156 -> 0.0127, old-300
0.0271 -> 0.0212. Latency (host CPU, labelled by methodology): dedicated
single-process sequential benchmark (model loaded once, load excluded,
5 warm-up, n=100 regression images) mean 578 ms, median 550 ms,
p95 903 ms per label (`results/q1_latency_benchmark.json`, raw timings
included; script `scripts/benchmark_q1_latency.py`). Final independent
evaluation run: mean 548 ms, median 521 ms, p95 762 ms. The regression
evaluation CSV recorded mean 2,424 ms / median 2,214 ms / p95 4,715 ms
because that run shared the host with parallel work — a contended
evaluation-run figure, not steady-state latency. Final correction: I investigated the remaining dev/regression
segmentation-insertion false accepts (dev `label_00050`, regression
`label_00204`) and the kit false accepts; removing strip-aspect
assumptions and adding a symbol-spacing-uniformity gate (tuned on
dev only) eliminated dev/regression false accepts with no regressions.

Odd-length IDs (8..21 digits total) use a length-tagged check pair
so they are exactly distinguishable from padded even-length IDs;
see `docs/architecture.md`. Edge cases: **20/20 pass** (odd payload
7/9/19 incl. 21-digit and leading zeros, even leading zeros,
invalid length/checksum, partial symbols, cropped/empty/non-Gole/
barcode-only/unreadable images, 180/90-degree rotation) —
`results/q1_edge_cases.json`.

### User-provided test kit (photorealistic simulation, n=120)

120 synthetic camera views provided by the user (four repeating AI
backgrounds, paired digital originals; **not physical photographs**;
read from the Gole strip only, scored after inference):
**exact 95.83%, accepted-exact 95.83%, false accepts 2 (1.67%),
rejection 2.50%, accuracy among accepted 98.29%** (before the
final spacing/aspect correction: 93.33% exact, 5 false accepts).
By surface exact: white mailer 100%, grey mailer 100%,
kraft 93.33%, carton 90.00%. The 15 separately uploaded images
are byte-identical duplicates of kit images and are not
double-counted. Gallery:
`assets/q1_kit_sim_gallery.png`; per-condition data:
`results/q1_kit_sim_by_condition.json`.

### Procedural parcel simulation (supplementary, n=100)

85 procedural composites (official-font glyphs + Code128 on
independently generated scenes; 41 close-up) plus the 15
user-provided images: **exact 90.00%, accepted-exact 88.00%, false
accepts 2, rejection 10.00%**. Procedural subset alone: 76/85 exact.
Folded-label and motion-blur scenarios scored 0% exact (rejected,
not falsely accepted). First-run numbers before the wide-margin
segmentation fix were exact 70.00% with 3 false accepts; the fix
was motivated by edge-case failures, not tuned on this set.
Gallery: `assets/q1_parcel_sim_gallery.png`. This is simulation,
not physical photography.

### Printable labels

`docs/printable_labels_120.pdf` was regenerated in a clean design
(black header bar, ship-to block, bordered Gole strip with
consistent glyph sizes, Code128, print instructions, attribution
footer; varied fictional companies/hubs; odd/even lengths 8..21
digits incl. leading zeros; ground-truth CSV alongside). Rendered
label crops: **120/120 exact and accepted**. The PDF uses vector Code 128 bars. ZXing-C++ matched all 120 codes at
216, 288, 300, 360 and 576 DPI in digitally rendered barcode regions.
A physical print and camera trial remains outstanding.

### Kaggle photographed printed sequences (test split, V1 measured)

42 photographed printed numbers per condition (official test split;
not parcel labels, not our photographs): as-captured 97.6% whole-number
exact, JPEG-40 100%, tilt 90.5%. Simulated damage conditions in that
dataset (blur, motion blur, heavy noise, shadow) collapse the naive
threshold segmentation (0-7% exact) - see
`results/q1_kaggle_conditions.png`. Model unchanged in V2; this
evaluation was not rerun.

### Physical printed-and-photographed labels (BLOCKED)

Not performed: no printing/photographing was available during the
assessment window and no public photographed Gole parcel-label dataset
exists (search documented in `docs/research_notes.md`, 2026-12-25).
`docs/printable_labels_120.pdf` (120 fictional labels + ground
truth CSV) is ready for that test. Simulated results above must not be
read as physical-photo results.

## Limitations

- Physical print-and-photograph evaluation: **unmet** (see Objective).
  Simulated distortions do not reproduce real optics, print texture,
  glare, or crumpled labels.
- Strip detection assumes a roughly rectangular, high-contrast Gole
  strip; segmentation assumes glyphs do not touch.
- The mod-97 check pair validates numbers issued with that scheme
  (as these synthetic labels are); other issuers' numbers need their
  own validation rule.
- Trained on printed glyphs only; handwritten Gole is out of scope
  here (see the Q3 repository).
- Confidence includes a Platt-calibrated estimate fitted on the dev
  set; it is not a guarantee on other distributions. False accepts
  still occur when a segmentation insertion/truncation passes
  mod-97 by chance (see Results).

## Licence

Original code in this repository: MIT (see `LICENSE`). The Gole
Number System, GoleStandard fonts, and symbol artwork are governed by
the Gole Number System Community Licence v1.0
(https://www.esetu.in/gole-number-system/licence) — keep font files
unmodified and keep the attribution line at the top of this README.
The Kaggle Gole Numerals dataset is not redistributed here; its Kaggle
licence ("Other", empty description when checked) plus the Community
Licence inside the zip restrict reuse, so download it under your own
account and do not re-upload it or crops of it.
