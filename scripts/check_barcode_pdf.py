"""Run from any directory after pip install pymupdf zxing-cpp pillow."""
import csv
from pathlib import Path
import fitz
from PIL import Image
import zxingcpp
root = Path(__file__).resolve().parents[1]
with (root/'docs/printable_labels_120_ground_truth.csv').open() as f:
    rows = list(csv.DictReader(f))
pdf = fitz.open(root/'docs/printable_labels_120.pdf')
assert len(rows) == len(pdf)*6 == 120
for dpi in [216,288,300,360,576]:
    errors = []
    for j,r in enumerate(rows):
        page=pdf[j//6]
        col,row=j%2,(j%6)//2
        w=page.rect.width/2-48
        x=28+col*(w+28)
        y=44+row*((page.rect.height-92)/3-2)+((page.rect.height-92)/3-12)/2
        clip=fitz.Rect(x,y+35,x+w,y+66)
        a=page.get_pixmap(dpi=dpi,clip=clip,colorspace=fitz.csGRAY)
        b=zxingcpp.read_barcode(Image.frombytes('L',(a.width,a.height),a.samples),formats=zxingcpp.BarcodeFormat.Code128)
        if not b or b.text!=r['tracking_number']:
            errors.append(r['label_id'])
    print(dpi, 'dpi',len(rows)-len(errors),'/',len(rows),errors[:5])
    if errors:
        raise SystemExit(1)
