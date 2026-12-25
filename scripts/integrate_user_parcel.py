"""Integrate user-provided photorealistic parcel images into
data/parcel_sim_v2 (85 procedural + user-provided = 100 total).

Ground truth recovered from the uploaded Gole_Labels_120.pdf text
layer: PUA codepoints U+E441+pair per G-ID (verified: every decoded
ID satisfies int(id) % 97 == 1). Provenance: user-provided generated
images = photorealistic simulation, NOT physical photographs.
"""
import csv, glob, json, os, re, shutil, subprocess, collections, sys
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
USER_IMG = os.path.expanduser("~/workspace/user/media_library/image")
USER_PDF = os.path.expanduser("~/workspace/user/files/Gole_Labels_120.pdf")

def uploaded_ground_truth():
    txt = subprocess.run(["pdftotext", USER_PDF, "-"], capture_output=True,
                         text=True, check=True).stdout
    tokens = re.findall(r"G-(\d{3})|([\ue441-\ue4a4]+)", txt)
    out, pending = {}, collections.deque()
    for gid, pua in tokens:
        if gid:
            pending.append(gid)
        elif pua and pending:
            g = pending.popleft()
            out[f"G-{g}"] = "".join(f"{ord(c)-0xE441:02d}" for c in pua)
    assert len(out) == 120, len(out)
    assert all(int(v) % 97 == 1 for v in out.values())
    return out

def main():
    gt = uploaded_ground_truth()
    json.dump(gt, open(os.path.join(ROOT, "results/uploaded_pdf_ground_truth.json"), "w"), indent=2)
    files = sorted(glob.glob(os.path.join(USER_IMG, "G-*.jpg")))
    print("user images found:", [os.path.basename(f) for f in files])
    out_dir = os.path.join(ROOT, "data/parcel_sim_v2")
    rows = list(csv.DictReader(open(os.path.join(out_dir, "annotations.csv"))))
    rows = [r for r in rows if not r["image_id"].startswith("user_")]
    # keep first (100 - n_user) procedural rows/images
    keep = 100 - len(files)
    for r in rows[keep:]:
        p = os.path.join(out_dir, r["image_id"])
        if os.path.isfile(p):
            os.remove(p)
    rows = rows[:keep]
    for r in rows:
        r["source"] = "procedural"
    for f in files:
        gid = os.path.splitext(os.path.basename(f))[0]
        dest = f"user_{gid}.jpg"
        shutil.copyfile(f, os.path.join(out_dir, dest))
        tracking = gt[gid]
        rows.append({"image_id": dest, "tracking_number": tracking,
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
    with open(os.path.join(out_dir, "annotations.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)
    json.dump(rows, open(os.path.join(out_dir, "annotations.json"), "w"), indent=2)
    print("combined", len(rows), "procedural", keep, "user", len(files),
          "closeup", sum(str(r["closeup_realistic"]) == "True" for r in rows))

if __name__ == "__main__":
    main()
