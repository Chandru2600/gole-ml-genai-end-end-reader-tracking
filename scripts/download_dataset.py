"""Download the Kaggle Gole Numerals dataset (not redistributed in this repo).

Dataset: https://www.kaggle.com/datasets/revelly/gole-numerals-dataset
Licence on Kaggle: "Other (specified in description)"; the description was
empty when checked on 2026-12-25, so use is limited to this assessment and
the data must not be redistributed. Requires a Kaggle account/API token
(~/.kaggle/kaggle.json) OR manual download of the zip from the dataset page.
"""
import argparse, os, subprocess, sys

def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    dest = os.environ.get("GOLE_DATA_DIR", "data")
    os.makedirs(dest, exist_ok=True)
    print("Option A (Kaggle CLI):  kaggle datasets download -d revelly/gole-numerals-dataset -p", dest)
    print("Option B: download the zip manually from")
    print("  https://www.kaggle.com/datasets/revelly/gole-numerals-dataset")
    print("and unzip it into", os.path.join(dest, "kaggle"))
    try:
        subprocess.run(["kaggle", "datasets", "download", "-d",
                        "revelly/gole-numerals-dataset", "-p", dest, "--unzip"],
                       check=True)
    except Exception as e:
        print("Kaggle CLI download failed:", e)
        print("Use Option B above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
