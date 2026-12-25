# Demo samples — provenance

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

These three images are **synthetic simulated camera-view labels**, not
photographs. They were generated in software by `scripts/gen_labels.py`
(official GoleStandard font glyphs composited onto fictional parcel
labels, then distorted in software) and copied from the held-out
simulated evaluation set (`data/labels_eval/`), converted from JPEG to
PNG without other changes. All names, addresses, and companies shown
are fictional.

| File | Source image | Distortion | Ground-truth tracking number |
|---|---|---|---|
| `sample1.png` | `label_00016.jpg` | clean | `94875895` |
| `sample2.png` | `label_00013.jpg` | perspective | `9678391505` |
| `sample3.png` | `label_00019.jpg` | blur | `7643187578320962` |

The tracking numbers include the mod-97 check pair described in
`docs/architecture.md`. They are listed here so a reader can verify the
demo output; the reader itself never uses this file, the filename, or
the barcode.

No printed-and-photographed label images exist in this repository:
the physical print-and-photo test was prepared
(`docs/printable_labels_120.pdf`) but not performed. See the
Limitations section of the repository README.
