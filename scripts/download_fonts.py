"""Fetch the official GoleStandard fonts (not bundled in this repo).

Fonts: https://github.com/esetu-solutions/gole-number-system-fonts
Licence: Gole Number System Community Licence v1.0
(https://www.esetu.in/gole-number-system/licence) - keep font files
unmodified, load only one build (Ligature or PUA) at a time, and keep the
attribution: Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in
"""
import argparse, subprocess, sys

if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    cmd = ["git", "clone", "https://github.com/esetu-solutions/gole-number-system-fonts",
           "gole-number-system-fonts"]
    print("Running:", " ".join(cmd))
    sys.exit(subprocess.run(cmd).returncode)
