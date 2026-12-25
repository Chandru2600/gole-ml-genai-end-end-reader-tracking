"""Integrate user-provided photorealistic parcel images into
data/parcel_sim_v2 (85 procedural + user-provided = 100 total).

Ground truth is recovered from the user-supplied Gole_Labels_120.pdf
text layer: PUA codepoints U+E441+pair per G-ID (verified: every
decoded ID satisfies int(id) % 97 == 1). Provenance: user-provided
generated images = photorealistic simulation, NOT physical
photographs.

The user images/PDF are not redistributed in this repo. Pass
--images-dir / --pdf (or set GOLE_USER_IMAGES / GOLE_LABELS_PDF).
Requires the `pdftotext` command (poppler) on PATH.
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def uploaded_ground_truth(pdf_path):
    txt = subprocess.run(["pdftotext", str(pdf_path), "-"],
                         capture_output=True, text=True,
                         check=True).stdout
    tokens = re.findall(r"G-(\d{3})|([\ue441-\ue4a4]+)", txt)
    out, pending = {}, collections.deque()
    for gid, pua in tokens:
        if gid:
            pending.append(gid)
        elif pua and pending:
            g = pending.popleft()
            out[f"G-{g}"] = "".join(f"{ord(c) - 0xE441:02d}"
                                    for c in pua)
    assert len(out) == 120, len(out)
    assert all(int(v) % 97 == 1 for v in out.values())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images-dir", type=Path,
                    default=Path(os.environ["GOLE_USER_IMAGES"])
                    if os.environ.get("GOLE_USER_IMAGES") else None,
                    help="directory of user G-*.jpg images "
                         "(or $GOLE_USER_IMAGES)")
    ap.add_argument("--pdf", type=Path,
                    default=Path(os.environ["GOLE_LABELS_PDF"])
                    if os.environ.get("GOLE_LABELS_PDF") else None,
                    help="Gole_Labels_120.pdf with PUA text layer "
                         "(or $GOLE_LABELS_PDF)")
    ap.add_argument("--data-dir", type=Path,
                    default=ROOT / "data" / "parcel_sim_v2",
                    help="procedural parcel-sim dataset to extend")
    ap.add_argument("--results-dir", type=Path,
                    default=ROOT / "results")
    args = ap.parse_args()
    problems = []
    if args.images_dir is None or not args.images_dir.is_dir():
        problems.append(f"--images-dir {args.images_dir}")
    if args.pdf is None or not args.pdf.is_file():
        problems.append(f"--pdf {args.pdf}")
    if not (args.data_dir / "annotations.csv").is_file():
        problems.append(f"--data-dir {args.data_dir} "
                        "(no annotations.csv)")
    if shutil.which("pdftotext") is None:
        problems.append("pdftotext command (install poppler-utils)")
    if problems:
        print("Cannot run; missing:", "; ".join(problems))
        print("User images/PDF are not redistributed in this repo.")
        print("Example:")
        print("  python scripts/integrate_user_parcel.py "
              "--images-dir <dir-of-G-*.jpg> "
              "--pdf <Gole_Labels_120.pdf>")
        print("Generate the procedural set first with "
              "scripts/gen_parcel_sim.py. See README.")
        return 2
    gt = uploaded_ground_truth(args.pdf)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "uploaded_pdf_ground_truth.json").write_text(
        json.dumps(gt, indent=2), encoding="utf-8")
    files = sorted(glob.glob(str(args.images_dir / "G-*.jpg")))
    print("user images found:", [os.path.basename(f) for f in files])
    out_dir = args.data_dir
    rows = list(csv.DictReader(
        (out_dir / "annotations.csv").open(encoding="utf-8")))
    rows = [r for r in rows if not r["image_id"].startswith("user_")]
    keep = 100 - len(files)
    for r in rows[keep:]:
        p = out_dir / r["image_id"]
        if p.is_file():
            p.unlink()
    rows = rows[:keep]
    for r in rows:
        r["source"] = "procedural"
    for f in files:
        gid = Path(f).stem
        dest = f"user_{gid}.jpg"
        shutil.copyfile(f, out_dir / dest)
        tracking = gt[gid]
        rows.append({
            "image_id": dest, "tracking_number": tracking,
            "n_pairs": len(tracking) // 2,
            "distortion": "user_provided_photorealistic",
            "scenario": "user_provided_photorealistic",
            "background": "user_provided", "closeup_realistic": True,
            "effects": "user_provided_generated_image",
            "label_quad": "", "split": "parcel_sim_v2",
            "provenance": "user-provided generated image "
                          "(photorealistic simulation, not a "
                          "physical photograph); ground truth "
                          "from uploaded PDF PUA text layer",
            "source": "user_provided"})
    fields = list(rows[0].keys())
    with (out_dir / "annotations.csv").open("w", newline="",
                                            encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "annotations.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8")
    print("combined", len(rows), "procedural", keep,
          "user", len(files), "closeup",
          sum(str(r["closeup_realistic"]) == "True" for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
