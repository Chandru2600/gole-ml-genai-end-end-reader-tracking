"""Photorealistic parcel-label simulation (100 images, V2).

Procedural compositing only (PIL/OpenCV): independently generated
backgrounds (cardboard, courier envelope, plastic package, wooden
table, floor tiles, concrete), clean-label artwork with mathematically
correct official-font Gole glyphs + scannable Code128 (clean_label.py),
perspective placement, cast shadow, lighting/shadow gradients, glare,
wrinkle displacement + shading, fold creases, partial occlusion, print
fading, motion blur, low-quality-phone degradation (downscale/JPEG/
noise). Provenance label: "photorealistic simulation" -- these are NOT
physical photographs and must never be reported as such.

Tracking IDs: seed 20270303, disjoint from train/dev/fresh/old sets
(exclusion pool read when available). This set is evaluation-only;
thresholds must not be tuned on it.

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in
"""
import csv, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(_HERE, "..", "src")))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from clean_label import render_clean_label  # noqa: E402
from labels import make_tracking  # noqa: E402

SEED = 20270303
W, H = 1280, 960


def _noise(rng_np, shape, scale=8):
    return rng_np.normal(0, scale, shape[:2])[..., None]


def background(kind, rng):
    r = np.random.default_rng(rng.randint(0, 10 ** 6))
    if kind == "cardboard":
        base = np.array([168, 124, 82], float)
        img = np.ones((H, W, 3)) * base
        img += _noise(r, img.shape, 7)
        # corrugation stripes + tape strip
        img += (6 * np.sin(np.arange(W)[None, :, None] / 3.0))
        x0 = rng.randint(0, W - 180)
        tw = rng.randint(90, 170)
        img[:, x0:x0 + tw] = \
            img[:, x0:x0 + tw] * 0.92 + np.array([190, 170, 140]) * 0.08
        # scuffs
        for _ in range(14):
            cv2.line(img, (rng.randint(0, W), rng.randint(0, H)),
                     (rng.randint(0, W), rng.randint(0, H)),
                     tuple(base * rng.uniform(0.8, 1.12)), rng.randint(1, 3))
    elif kind == "envelope":
        base = np.array([238, 236, 230], float)
        img = np.ones((H, W, 3)) * base + _noise(r, (H, W, 3), 3)
        cv2.line(img, (0, H // 3), (W, H // 3 - 60),
                 tuple(base * 0.9), 3)
        cv2.line(img, (0, 2 * H // 3), (W, 2 * H // 3 + 40),
                 tuple(base * 0.92), 2)
    elif kind == "plastic":
        base = np.array([196, 205, 214], float)
        img = np.ones((H, W, 3)) * base + _noise(r, (H, W, 3), 4)
        # sheen bands + wrinkle highlights
        gx = np.linspace(0, 1, W)[None, :, None]
        img += 26 * np.exp(-((gx - rng.uniform(0.2, 0.8)) ** 2) / 0.01)
        for _ in range(22):
            p1 = (rng.randint(0, W), rng.randint(0, H))
            p2 = (p1[0] + rng.randint(-260, 260),
                  p1[1] + rng.randint(-90, 90))
            cv2.line(img, p1, p2, tuple(base * rng.uniform(0.86, 1.1)),
                     rng.randint(1, 4))
    elif kind == "wood":
        img = np.ones((H, W, 3)) * np.array([150, 108, 70], float)
        plank = H // 5
        for i in range(5):
            tone = rng.uniform(0.88, 1.1)
            img[i * plank:(i + 1) * plank] *= tone
            cv2.line(img, (0, (i + 1) * plank), (W, (i + 1) * plank),
                     (90, 62, 38), 4)
        grain = np.sin((np.arange(H)[:, None] * 0.55 +
                        14 * np.sin(np.arange(W)[None, :] / 90.0)))
        img += (7 * grain)[..., None] + _noise(r, img.shape, 5)
    elif kind == "floor":
        img = np.ones((H, W, 3)) * np.array([176, 174, 168], float)
        img += _noise(r, img.shape, 5)
        for x in range(0, W, 320):
            cv2.line(img, (x, 0), (x - 120, H), (120, 118, 112), 5)
        for y in range(0, H, 240):
            cv2.line(img, (0, y), (W, y), (120, 118, 112), 5)
    else:  # concrete / outdoor
        img = np.ones((H, W, 3)) * np.array([158, 156, 150], float)
        img += _noise(r, img.shape, 11)
        for _ in range(2600):
            cv2.circle(img, (rng.randint(0, W), rng.randint(0, H)),
                       rng.randint(1, 3),
                       tuple(np.array([158, 156, 150]) *
                             rng.uniform(0.72, 1.2)), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


SCENARIOS = [
    # (name, background, closeup, effects)
    ("cardboard_closeup_indoor", "cardboard", True, ["shadow_grad"]),
    ("cardboard_closeup_sunlight", "cardboard", True,
     ["sunlight", "shadow_grad"]),
    ("envelope_closeup_indoor", "envelope", True, ["soft_shadow"]),
    ("plastic_closeup_indoor", "plastic", True, ["glare"]),
    ("wood_table_closeup", "wood", True, ["shadow_grad"]),
    ("cardboard_angle", "cardboard", False, ["perspective_strong"]),
    ("envelope_wrinkled", "envelope", False, ["wrinkle"]),
    ("plastic_wrinkled_glare", "plastic", False, ["wrinkle", "glare"]),
    ("floor_outdoor_sunlight", "floor", False, ["sunlight"]),
    ("concrete_outdoor_shadow", "concrete", False,
     ["sunlight", "uneven_shadow"]),
    ("cardboard_motion_blur", "cardboard", False, ["motion_blur"]),
    ("envelope_low_quality_phone", "envelope", False, ["low_quality"]),
    ("cardboard_folded_label", "cardboard", False, ["fold"]),
    ("plastic_partial_occlusion", "plastic", False, ["occlusion"]),
    ("wood_lowlight", "wood", False, ["lowlight"]),
    ("cardboard_print_faded", "cardboard", False, ["print_fade"]),
    ("envelope_closeup_sunlight", "envelope", True, ["sunlight"]),
    ("plastic_closeup_shadow", "plastic", True, ["uneven_shadow"]),
    ("cardboard_closeup_wrinkle", "cardboard", True, ["wrinkle"]),
    ("floor_closeup_indoor", "floor", True, ["soft_shadow"]),
]


def _apply_label_effects(label_bgr, effects, rng):
    img = label_bgr.copy()
    if "wrinkle" in effects:
        h, w = img.shape[:2]
        xs, ys = np.meshgrid(np.arange(w, dtype=np.float32),
                             np.arange(h, dtype=np.float32))
        amp = rng.uniform(2.5, 5.5)
        map_x = xs + amp * np.sin(ys / rng.uniform(28, 55))
        map_y = ys + amp * 0.6 * np.sin(xs / rng.uniform(35, 70))
        img = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        shade = 1 + 0.10 * np.sin(xs / rng.uniform(30, 60))
        img = np.clip(img * shade[..., None], 0, 255).astype(np.uint8)
    if "fold" in effects:
        h, w = img.shape[:2]
        x = rng.randint(int(w * 0.55), int(w * 0.85))
        cv2.line(img, (x, 0), (x - rng.randint(30, 90), h),
                 (150, 150, 150), 5)
        img[:, x:] = np.clip(img[:, x:] * 0.9, 0, 255).astype(np.uint8)
    if "print_fade" in effects:
        img = cv2.addWeighted(img, rng.uniform(0.55, 0.75),
                              np.full_like(img, 255),
                              rng.uniform(0.25, 0.45), 0)
    return img


def _scene_effects(img, effects, rng):
    out = img.astype(np.float32)
    if "sunlight" in effects:
        gx = np.linspace(rng.uniform(0.82, 0.95), 1.12, W)[None, :, None]
        out *= gx
    if "shadow_grad" in effects or "soft_shadow" in effects:
        gy = np.linspace(1.0, rng.uniform(0.72, 0.88), H)[:, None, None]
        out *= gy
    if "uneven_shadow" in effects:
        mask = np.zeros((H, W), np.float32)
        for _ in range(3):
            cv2.ellipse(mask, (rng.randint(0, W), rng.randint(0, H)),
                        (rng.randint(180, 420), rng.randint(90, 220)),
                        rng.uniform(0, 180), 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), 45)
        out *= (1 - 0.38 * mask[..., None])
    if "glare" in effects:
        gx = np.exp(-((np.linspace(0, 1, W)[None, :, None] -
                        rng.uniform(0.3, 0.7)) ** 2) / 0.008)
        out = out * (1 - 0.35 * gx) + 255 * 0.35 * gx
    if "lowlight" in effects:
        out *= rng.uniform(0.42, 0.6)
    img = np.clip(out, 0, 255).astype(np.uint8)
    if "occlusion" in effects:
        # tape/object over a label corner (not centred on the strip)
        x = rng.choice([rng.randint(30, 220), rng.randint(W - 320, W - 160)])
        y = rng.choice([rng.randint(20, 160), rng.randint(H - 240, H - 120)])
        cv2.rectangle(img, (x, y), (x + rng.randint(130, 220),
                                    y + rng.randint(70, 140)),
                      (96, 88, 78), -1)
    if "motion_blur" in effects:
        k = rng.choice([9, 13, 17])
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0 / k
        img = cv2.filter2D(img, -1, ker)
    if "low_quality" in effects:
        small = cv2.resize(img, (W // 3, H // 3),
                           interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
        ok, enc = cv2.imencode(".jpg", img,
                               [cv2.IMWRITE_JPEG_QUALITY,
                                rng.randint(32, 48)])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    # mild sensor noise + vignette on every scene
    r = np.random.default_rng(rng.randint(0, 10 ** 6))
    img = np.clip(img.astype(np.float32) +
                  r.normal(0, 2.6, img.shape), 0, 255)
    yy, xx = np.mgrid[0:H, 0:W]
    vig = 1 - 0.16 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2)
    return np.clip(img * vig[..., None], 0, 255).astype(np.uint8)


def generate(out_dir, n=100, seed=SEED, exclude=()):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    seen = set(exclude)
    rows = []
    for i in range(n):
        name, bg_kind, closeup, effects = SCENARIOS[i % len(SCENARIOS)]
        if "perspective_strong" in effects:
            effects = [e for e in effects if e != "perspective_strong"]
            persp = rng.uniform(0.10, 0.17)
        else:
            persp = rng.uniform(0.015, 0.07) if closeup else \
                rng.uniform(0.04, 0.11)
        while True:
            tracking = make_tracking(rng)
            if tracking not in seen:
                seen.add(tracking)
                break
        label, meta = render_clean_label(tracking, rng,
                                         label_id=f"P-{i + 1:03d}",
                                         size=(1200, 760))
        label_bgr = cv2.cvtColor(np.asarray(label), cv2.COLOR_RGB2BGR)
        label_bgr = _apply_label_effects(label_bgr, effects, rng)
        bg = cv2.cvtColor(background(bg_kind, rng), cv2.COLOR_RGB2BGR)
        # label quad: close-up fills most of the frame
        frac = rng.uniform(0.80, 0.93) if closeup else \
            rng.uniform(0.58, 0.80)
        lw, lh = W * frac, W * frac * 760 / 1200
        cx, cy = W / 2 + rng.uniform(-40, 40), H / 2 + rng.uniform(-35, 35)
        ang = np.deg2rad(rng.uniform(-7, 7) if closeup
                         else rng.uniform(-16, 16))
        corners = np.array([[-lw / 2, -lh / 2], [lw / 2, -lh / 2],
                            [lw / 2, lh / 2], [-lw / 2, lh / 2]], float)
        rot = np.array([[np.cos(ang), -np.sin(ang)],
                        [np.sin(ang), np.cos(ang)]])
        quad = corners @ rot.T + [cx, cy]
        quad += np.random.default_rng(rng.randint(0, 10 ** 6)).uniform(
            -persp, persp, quad.shape) * [lw, lh]
        quad = quad.astype(np.float32)
        # cast shadow
        shadow = np.zeros((H, W), np.uint8)
        cv2.fillPoly(shadow, [(quad + [16, 20]).astype(int)], 255)
        shadow = cv2.GaussianBlur(shadow, (0, 0), 14).astype(np.float32)
        bg = np.clip(bg.astype(np.float32) *
                     (1 - 0.34 * shadow[..., None] / 255),
                     0, 255).astype(np.uint8)
        src = np.float32([[0, 0], [1199, 0], [1199, 759], [0, 759]])
        M = cv2.getPerspectiveTransform(src, quad)
        warped = cv2.warpPerspective(label_bgr, M, (W, H))
        mask = cv2.warpPerspective(
            np.full((760, 1200), 255, np.uint8), M, (W, H))
        scene = np.where(mask[..., None] > 127, warped, bg)
        scene = _scene_effects(scene, effects, rng)
        fname = f"parcel_{i:03d}.jpg"
        cv2.imwrite(os.path.join(out_dir, fname), scene,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        rows.append({"image_id": fname, "tracking_number": tracking,
                     "n_pairs": len(meta["pairs"]), "distortion": name,
                     "scenario": name, "background": bg_kind,
                     "closeup_realistic": closeup,
                     "effects": ";".join(effects),
                     "label_quad": json.dumps(
                         [[round(float(x), 1), round(float(y), 1)]
                          for x, y in quad]),
                     "split": "parcel_sim_v2",
                     "provenance": "photorealistic simulation "
                                   "(procedural compositing, not a "
                                   "physical photograph)"})
    with open(os.path.join(out_dir, "annotations.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    json.dump(rows, open(os.path.join(out_dir, "annotations.json"), "w"),
              indent=2)
    return rows


if __name__ == "__main__":
    import argparse as _ap
    _ap.ArgumentParser(description=__doc__).parse_args()
    from labels import GOLE_PUA_TTF as _ttf
    if not os.path.isfile(_ttf):
        print("Official Gole PUA font not found:", _ttf)
        print("Run: npm install @gole-number-system/gole-core")
        print("(or set GOLE_PUA_TTF; see README).")
        sys.exit(2)
    ROOT = os.path.normpath(os.path.join(_HERE, ".."))
    exclude = set()
    for rel in ["data/labels_train/annotations.csv",
                "data/labels_eval/annotations.csv",
                "data/labels_dev_v2/annotations.csv",
                "data/labels_fresh_v2/annotations.csv"]:
        p = os.path.join(ROOT, rel)
        if os.path.isfile(p):
            exclude |= {r["tracking_number"]
                        for r in csv.DictReader(open(p))}
    rows = generate(os.path.join(ROOT, "data/parcel_sim_v2"),
                    exclude=exclude)
    print("parcel_sim_v2", len(rows),
          "closeup", sum(r["closeup_realistic"] for r in rows))
