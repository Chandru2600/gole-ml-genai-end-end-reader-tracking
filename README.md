# Gole ML — End-to-End Parcel-Label Tracking Reader (Q1)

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

## AI assistance disclosure

This repository — code, demo UI, and documentation — was prepared with
AI assistance as part of the eSetu Gole ML assessment. Sources cited:
the official `@gole-number-system/gole-core` package and GoleStandard
fonts (eSetu Solutions, https://www.esetu.in), and the Kaggle Gole
Numerals dataset (https://www.kaggle.com/datasets/revelly/gole-numerals-dataset).
Glyph shapes come from the official font or from compositing dataset
images; none were hand-drawn or AI-generated. All label names,
addresses, and companies are fictional. Measured results, when filled
in below, come from the evaluation scripts in this repo, not from AI
estimation.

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

python app/server.py             # demo at http://127.0.0.1:5000
```

The model file is added by the coordinator (see `models/README.md`);
until `models/gole_two_head.keras` exists (or `GOLE_MODEL` points to a
trained model), the demo honestly reports the model as unavailable
instead of fabricating predictions. Scripts write only inside the
repo: generated data under `data/` (gitignored), models under
`models/`, metrics and plots under `results/`.

## Repository structure

```
app/            offline demo UI + Flask server (server.py, samples/)
docs/           architecture.md, printable_labels_120.pdf + ground truth
models/         trained model location (README explains provenance)
notebooks/      optional Colab reproduction notebook (not used for results)
results/        metrics JSON + plots written by eval scripts
scripts/        data generation, training, evaluation, downloads
src/            common.py, model.py, pipeline.py, labels.py, gole_adapter.py
tests/          test_core.py + official gole-core test_vectors.json
```

## Results

All numbers below were measured on 2026-12-25 on the development host
(4 vCPU, no GPU); full data in `results/q1_metrics.json`.

### Simulated camera-view synthetic labels (measured on synthetic data)

300 independent simulated camera-view labels (never used in training):
**whole-number exact match 91.33%**, per-digit accuracy 93.31%,
strip detection rate 100%, rejection rate 7.00%, mean character error
rate 0.0458. Latency mean 266 ms, median 256 ms, p95 335 ms per label
(host-measured). By distortion (exact match): clean, low-light,
noise/JPEG, background and occlusion 100%; shadow 96.9%; rotation
93.9%; perspective 72.5%; blur 58.6%. By length: 8 digits 96.4%
(n=28) to 18 digits 87.1% (n=31). Failures: 21 validation rejections,
5 classification errors, 0 detection failures. The recogniser itself
scores 99.61% pair accuracy on the Kaggle photographed-glyph test set
(n=256); remaining label-level errors are mostly segmentation under
blur/perspective, not classification. A blur/perspective fine-tune was
tried and rejected (no gain on the blur+perspective subset, 45/69
before and after; Kaggle validation pair accuracy fell to 95.90%).

### Kaggle photographed printed sequences (test split, measured)

42 photographed printed numbers per condition (official test split;
not parcel labels, not our photographs): as-captured 97.6% whole-number
exact, JPEG-40 100%, tilt 90.5%. Simulated damage conditions in that
dataset (blur, motion blur, heavy noise, shadow) collapse the naive
threshold segmentation (0-7% exact) - see
`results/q1_kaggle_conditions.png`. This is a segmentation limitation,
documented rather than hidden.

### Physical printed-and-photographed labels (BLOCKED)

Not performed: no printing/photographing was available during the
assessment window and no public photographed Gole parcel-label dataset
exists. `docs/printable_labels_120.pdf` (120 fictional labels + ground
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
- Confidence values are model estimates, not calibrated probabilities
  or measured accuracy.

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
