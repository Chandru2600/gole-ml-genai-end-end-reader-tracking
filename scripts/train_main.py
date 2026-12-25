"""Train shared two-head CNN on font-rendered synthetic glyphs, evaluate
on held-out font test + Kaggle real-photo glyph splits, optionally
fine-tune on Kaggle train split (decision by Kaggle validation)."""
import json, os, sys, time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)  # sibling scripts in scripts/
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "src")))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from common import set_seeds
from model import build_two_head

ROOT = os.path.normpath(os.path.join(_HERE, ".."))  # repo root

# Expected repo layout (all paths below are repo-relative):
#   data/kaggle/{metadata.csv,labels.csv,images/...}  Kaggle dataset
#       (scripts/download_dataset.py; not redistributed, see README)
#   data/*.npz, data/labels_train/, data/labels_eval/  generated data
#   models/   trained model files (added by the coordinator / training)
#   results/  metrics JSON + plots written by the training/eval scripts
#   node_modules/  from `npm install @gole-number-system/gole-core`
#       (bundles the official GoleStandard fonts; or set $GOLE_PUA_TTF)


def targets(y):
    return {"main": y // 10, "modifier": y % 10}


def pair_acc(model, X, y):
    mp, up = model.predict(X, batch_size=256, verbose=0)
    pred = mp.argmax(1) * 10 + up.argmax(1)
    return {"pair_acc": float((pred == y).mean()),
            "main_acc": float((mp.argmax(1) == y // 10).mean()),
            "modifier_acc": float((up.argmax(1) == y % 10).mean()),
            "n": int(len(y))}


def augment_copies(X, y, copies=24, seed=7):
    """Shift/noise/brightness copies of small real dataset for fine-tune."""
    rng = np.random.default_rng(seed)
    Xs, ys = [X], [y]
    for _ in range(copies):
        a = np.roll(X, shift=(rng.integers(-2, 3), rng.integers(-2, 3)),
                    axis=(1, 2))
        a = np.clip(a * rng.uniform(0.8, 1.15) +
                    rng.normal(0, 0.03, a.shape), 0, 1)
        Xs.append(a.astype(np.float32)); ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)


def main():
    import argparse
    argparse.ArgumentParser(description=__doc__).parse_args()
    missing = [p for p in ["data/font_glyphs.npz", "data/kaggle_glyphs.npz"]
               if not os.path.isfile(os.path.join(ROOT, p))]
    if missing:
        print("Missing required input(s):", ", ".join(missing))
        print("Run scripts/gen_glyphs.py first (needs the official font via\n        npm install @gole-number-system/gole-core and the Kaggle\n        dataset via scripts/download_dataset.py; see README).")
        return 2
    set_seeds()
    import tensorflow as tf
    from tensorflow import keras
    font = np.load(os.path.join(ROOT, "data/font_glyphs.npz"))
    kag = np.load(os.path.join(ROOT, "data/kaggle_glyphs.npz"))
    X, y, s = font["X"], font["y"], font["split"]
    Xtr, ytr = X[s == 0], y[s == 0]
    Xv, yv = X[s == 1], y[s == 1]
    Xte, yte = X[s == 2], y[s == 2]
    ks = kag["split"]
    t0 = time.time()
    model = build_two_head()
    hist = model.fit(Xtr, targets(ytr), validation_data=(Xv, targets(yv)),
                     epochs=30, batch_size=128, verbose=2,
                     callbacks=[keras.callbacks.EarlyStopping(
                         monitor="val_loss", patience=6,
                         restore_best_weights=True),
                         keras.callbacks.ReduceLROnPlateau(
                             monitor="val_loss", factor=0.5, patience=3)])
    metrics = {"params": int(model.count_params()),
               "train_seconds": round(time.time() - t0, 1),
               "epochs_run": len(hist.history["loss"]),
               "font_test": pair_acc(model, Xte, yte),
               "kaggle_validation": pair_acc(
                   model, kag["X"][ks == "validation"],
                   kag["y"][ks == "validation"]),
               "kaggle_test": pair_acc(model, kag["X"][ks == "test"],
                                       kag["y"][ks == "test"])}
    print(json.dumps(metrics, indent=2))
    # Fine-tune candidate on Kaggle train split only
    Xk, yk = kag["X"][ks == "train"], kag["y"][ks == "train"]
    Xa, ya = augment_copies(Xk, yk)
    ft = keras.models.clone_model(model)
    ft.set_weights(model.get_weights())
    ft.compile(optimizer=keras.optimizers.Adam(2e-4),
               loss={"main": "sparse_categorical_crossentropy",
                     "modifier": "sparse_categorical_crossentropy"})
    ft.fit(Xa, targets(ya), epochs=8, batch_size=64, verbose=2)
    ft_metrics = {
        "font_test": pair_acc(ft, Xte, yte),
        "kaggle_validation": pair_acc(ft, kag["X"][ks == "validation"],
                                      kag["y"][ks == "validation"]),
        "kaggle_test": pair_acc(ft, kag["X"][ks == "test"],
                                kag["y"][ks == "test"])}
    print("fine-tuned:", json.dumps(ft_metrics, indent=2))
    metrics["finetuned_on_kaggle_train"] = ft_metrics
    # choose by Kaggle validation (test untouched for decision)
    if ft_metrics["kaggle_validation"]["pair_acc"] > \
            metrics["kaggle_validation"]["pair_acc"]:
        chosen, name = ft, "finetuned"
    else:
        chosen, name = model, "font_only"
    metrics["chosen"] = name
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    chosen.save(os.path.join(ROOT, "models/gole_two_head.keras"))
    model.save(os.path.join(ROOT, "models/gole_two_head_fontonly.keras"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist.history["loss"], label="train")
    ax[0].plot(hist.history["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].legend(); ax[0].set_xlabel("epoch")
    for k in ("main_accuracy", "modifier_accuracy",
              "val_main_accuracy", "val_modifier_accuracy"):
        if k in hist.history:
            ax[1].plot(hist.history[k], label=k)
    ax[1].set_title("Accuracy"); ax[1].legend(fontsize=7)
    ax[1].set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results/training_history.png"), dpi=150)
    json.dump(metrics, open(os.path.join(
        ROOT, "results/main_model_metrics.json"), "w"), indent=2)
    print("CHOSEN", name)


if __name__ == "__main__":
    sys.exit(main())
