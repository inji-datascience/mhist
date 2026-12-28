"""Verify the MHIST download, unpack the images, and put everything in data/mhist/.

Usage:
    python prepare_data.py --zip ~/Downloads/images.zip \
        --annotations ~/Downloads/annotation.csv \
        --md5 ~/Downloads/MD5SUMs.txt
"""
import argparse
import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path

from data import describe, load_annotations


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_md5(md5_file, target="images.zip"):
    for line in Path(md5_file).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[-1].endswith(target):
            return parts[0].lower()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--md5", default=None, help="MD5SUMs.txt from the download")
    ap.add_argument("--out", default="data/mhist")
    args = ap.parse_args()

    out = Path(args.out)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)

    if args.md5:
        want = expected_md5(args.md5)
        got = md5sum(args.zip)
        if want is None:
            print("Could not find images.zip in the md5 file; skipping check.")
        elif want != got:
            raise SystemExit(f"MD5 mismatch for zip: expected {want}, got {got}. Re-download.")
        else:
            print("MD5 OK.")

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        with zipfile.ZipFile(args.zip) as zf:
            zf.extractall(tmp)
        n = 0
        for f in Path(tmp).rglob("*.png"):
            if f.name.startswith("."):  # skip macOS resource forks
                continue
            shutil.move(str(f), images / f.name)
            n += 1
    print(f"Extracted {n} images to {images}")

    ann_out = out / "annotations.csv"
    shutil.copy(args.annotations, ann_out)
    df = load_annotations(ann_out)
    describe(df)

    missing = [name for name in df["image"] if not (images / name).exists()]
    if missing:
        print(f"WARNING: {len(missing)} annotated images are missing, e.g. {missing[:5]}")
    else:
        print("All annotated images found.")


if __name__ == "__main__":
    main()
