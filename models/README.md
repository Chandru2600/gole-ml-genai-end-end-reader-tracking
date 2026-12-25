# Models

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

The trained model file is **added by the coordinator**; it is not
committed by the packaging step and no model metrics are stated here.

## Expected file

- `models/gole_two_head.keras` — the two-head glyph recogniser
  (32x32 grayscale input, ink = 1; `main` and `modifier` 10-way heads)
  loaded by default by `src/pipeline.py`.
- Override the location with the `GOLE_MODEL` environment variable,
  e.g. `GOLE_MODEL=/path/to/model.keras python app/server.py`.

Note: `models/*.keras` is listed in `.gitignore`, so committing the
model requires a deliberate `git add -f models/gole_two_head.keras`
(or removing that ignore rule) — decide explicitly rather than by
accident.

## How to train it yourself

From the repository root, after the setup in the main README
(venv, `pip install -r requirements.txt`,
`npm install @gole-number-system/gole-core`, dataset download):

```bash
python scripts/gen_glyphs.py    # data/font_glyphs.npz + data/kaggle_glyphs.npz
python scripts/train_main.py    # models/gole_two_head.keras (+ font-only variant)
python scripts/eval_q1.py       # end-to-end evaluation -> results/
```

`scripts/finetune_q1.py` optionally fine-tunes the recogniser with
heavier blur/motion/perspective augmentation and writes
`models/gole_q1.keras`; adopt it only if the evaluation supports it,
and record which file the reported results used.

## Download

There is no public download URL for the trained model at packaging
time. If the coordinator publishes one (e.g. a release asset), the URL,
file size, and SHA-256 checksum belong in this file next to the exact
training command and data versions that produced it. Do not substitute
a model from another source without recording its provenance.
