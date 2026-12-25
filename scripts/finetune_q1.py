"""Fine-tune recogniser with heavier blur/motion/perspective glyph
augmentation to improve Q1 simulated-camera exact match. Decision to
adopt is based on Kaggle validation + Q1 eval (reported honestly)."""
import json, os, random, sys
import numpy as np
from PIL import Image, ImageFilter

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)  # sibling scripts in scripts/
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "src")))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from common import normalise_glyph, set_seeds
from gen_glyphs import render_pair, vary
from train_main import pair_acc, targets

ROOT = os.path.normpath(os.path.join(_HERE, ".."))  # repo root

# Expected repo layout (all paths below are repo-relative):
#   data/kaggle/{metadata.csv,labels.csv,images/...}  Kaggle dataset
#       (scripts/download_dataset.py; not redistributed, see README)
#   data/*.npz, data/labels_train/, data/labels_eval/  generated data
#   models/   trained model files (added by the coordinator / training)
#   results/  metrics JSON + plots written by the training/eval scripts
#   node_modules/  from `npm install @gole-number-system/gole-core`
#       (bundles the official GoleStandard fonts; or set $GOLE_PUA_TTF)


def heavy_vary(img, rng):
    import cv2
    a = np.asarray(vary(img, rng))
    r = rng.random()
    if r < 0.35:  # strong gaussian blur
        k = rng.choice([5, 7, 9, 11])
        a = cv2.GaussianBlur(a, (k, k), 0)
    elif r < 0.55:  # motion blur
        k = rng.choice([7, 9, 13])
        ker = np.zeros((k, k), np.float32)
        if rng.random() < 0.5:
            ker[k // 2, :] = 1 / k
        else:
            np.fill_diagonal(ker, 1 / k)
        a = cv2.filter2D(a, -1, ker)
    elif r < 0.8:  # perspective warp
        h, w = a.shape
        m = 28
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[rng.uniform(0, m), rng.uniform(0, m)],
                          [w - rng.uniform(0, m), rng.uniform(0, m)],
                          [w - rng.uniform(0, m), h - rng.uniform(0, m)],
                          [rng.uniform(0, m), h - rng.uniform(0, m)]])
        a = cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, dst),
                                (w, h), borderValue=235)
    return a


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    missing = [p for p in ["models/gole_two_head.keras", "data/kaggle_glyphs.npz"]
               if not os.path.isfile(os.path.join(ROOT, p))]
    if missing:
        print("Missing required input(s):", ", ".join(missing))
        print("Run scripts/gen_glyphs.py and scripts/train_main.py first\n        (see README 'Commands').")
        return 2
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    set_seeds()
    import tensorflow as tf
    from tensorflow import keras
    rng = random.Random(4242)
    base = {p: render_pair(p) for p in range(100)}
    X, y = [], []
    for pair in range(100):
        for _ in range(220):
            X.append(normalise_glyph(heavy_vary(base[pair], rng)))
            y.append(pair)
    X = np.stack(X)[..., None].astype(np.float32); y = np.array(y)
    idx = np.random.default_rng(1).permutation(len(y))
    X, y = X[idx], y[idx]
    model = tf.keras.models.load_model(
        os.path.join(ROOT, "models/gole_two_head.keras"))
    model.compile(optimizer=keras.optimizers.Adam(2.5e-4),
                  loss={"main": "sparse_categorical_crossentropy",
                        "modifier": "sparse_categorical_crossentropy"})
    model.fit(X, targets(y), epochs=6, batch_size=128, verbose=2)
    kag = np.load(os.path.join(ROOT, "data/kaggle_glyphs.npz"))
    ks = kag["split"]
    metrics = {"kaggle_validation": pair_acc(
                   model, kag["X"][ks == "validation"],
                   kag["y"][ks == "validation"]),
               "kaggle_test": pair_acc(model, kag["X"][ks == "test"],
                                       kag["y"][ks == "test"])}
    print(json.dumps(metrics, indent=2))
    model.save(os.path.join(ROOT, "models/gole_q1.keras"))
    json.dump(metrics, open(os.path.join(
        ROOT, "results/q1_finetune_metrics.json"), "w"), indent=2)


if __name__ == "__main__":
    sys.exit(main())
