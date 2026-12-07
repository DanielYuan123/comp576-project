"""Fetch the pinned NEU mirror and verify its images against the run manifest."""
import argparse
import csv
import hashlib
import subprocess
from pathlib import Path

from PIL import Image

MIRROR = "https://github.com/siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection.git"
REVISION = "351bee21b56bbf97a1e1d18262bceb202eb7ef41"
RESULTS = Path(__file__).resolve().parent / "results"


def verify(destination):
    expected = {}
    for name in ("manifest.csv", "duplicates_removed.csv"):
        with (RESULTS / name).open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                expected[row["image"]] = row["pixel_sha256"]
    actual = {
        file.relative_to(destination).as_posix()
        for directory in ("IMAGES", "Validation_Images")
        for file in (destination / directory).glob("*.jpg")
    }
    if actual != set(expected):
        raise ValueError(f"Image list differs from the manifest at {destination}")
    for name, digest in expected.items():
        with Image.open(destination / name) as image:
            pixels = image.convert("L").tobytes()
        if hashlib.sha256(pixels).hexdigest() != digest:
            raise ValueError(f"Decoded pixels differ from the manifest for {name}")
    print(f"Verified {len(expected)} NEU images against the training manifest.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    destination = args.destination.resolve()
    if not args.verify_only:
        if destination.exists():
            parser.error("Use a new destination or pass --verify-only for existing data")
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout",
                        MIRROR, str(destination)], check=True)
        git = ["git", "-C", str(destination)]
        subprocess.run([*git, "sparse-checkout", "set", "IMAGES", "Validation_Images"], check=True)
        subprocess.run([*git, "checkout", "--detach", REVISION], check=True)
    verify(destination)


if __name__ == "__main__":
    main()
