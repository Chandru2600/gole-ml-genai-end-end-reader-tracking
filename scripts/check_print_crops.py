"""Evaluate Gole strips and barcodes independently on regenerated PNGs."""
import csv,sys
from pathlib import Path
from PIL import Image
import zxingcpp
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
import pipeline
with (root/'docs/printable_labels_120_ground_truth.csv').open() as f:
    rows=list(csv.DictReader(f))
with (root/'results/print_crop_check.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['label_id','truth','prediction','accepted','barcode_match'])
    for r in rows:
        fn=root/'results/printable_label_crops'/(r['label_id']+'.png')
        d=pipeline.predict_image(str(fn))
        b=zxingcpp.read_barcode(Image.open(fn),formats=zxingcpp.BarcodeFormat.Code128)
        w.writerow([r['label_id'],r['tracking_number'],d['tracking_number'],d['accepted'],bool(b and b.text==r['tracking_number'])])
        f.flush()
