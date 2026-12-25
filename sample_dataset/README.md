# Parcel samples

The [14 fictional labels](labels/) span 8–21 digits, one per length. [Annotations](annotations.csv) contain the expected IDs. Read them as strings to preserve initial zeros. [Predictions](predictions.csv) record actual model outputs, acceptance and an independent barcode check.

![Example parcel](labels/G-001.png)

After the main setup, run these commands from the repository root.

```sh
python -m pip install pymupdf zxing-cpp
python scripts/make_printable_pdf.py
python scripts/check_barcode_pdf.py
python scripts/check_print_crops.py
```

The first 14 default crops are included. ID exclusions from optional local training data can change generated rows. The [complete print set](../docs/printable_labels_120.pdf) has [120 reference IDs](../docs/printable_labels_120_ground_truth.csv). The model reads glyphs only. The decoder checks the barcode separately. The digital checks do not measure photographed-label performance.

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

Copyright © 2026 eSetu Solutions Private Limited. [Community Licence](Gole_Licence.md) · [Kaggle source](https://www.kaggle.com/datasets/revelly/gole-numerals-dataset)
