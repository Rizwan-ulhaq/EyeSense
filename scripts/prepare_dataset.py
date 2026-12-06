"""Assemble the EyeSense dataset from the public sources in eyesense_data/raw.

Sources (see the private data note outside this project for full details):
  - Hugging Face dataset chaudharyusman/Pink-Eye-z, file Multi-dataset.zip
    (public, no login). Folders: Allergic, Normal, Viral-bacterial, Irritant-chemical.

Only folders whose label matches a single EyeSense class are used for training:
  Allergic -> allergic, Normal -> healthy.
The Viral-bacterial folder merges two of the target classes into one label and
is therefore excluded (its images cannot be assigned to viral or bacterial
honestly). No public source with a separate viral, bacterial or
giant-papillary class could be downloaded without account credentials.

Deduplication: Roboflow-exported files contain augmented variants of the same
source image (``.rf.<hash>`` suffixes). Images are deduplicated by a 16x16
average perceptual hash (Hamming distance <= 4 counts as a duplicate), exact
MD5 first. Corrupt files are dropped. Output: stratified 70/15/15 splits and
a manifest CSV with per-file provenance.
"""
import csv
import hashlib
import io
import random
import sys
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]          # ~/workspace/projects
RAW_ZIP = ROOT / "eyesense_data" / "raw" / "multi.zip"
OUT = ROOT / "eyesense_data" / "dataset"
SEED = 42
MAX_PER_CLASS = 600
FOLDER_TO_CLASS = {"Allergic": "allergic", "Normal": "healthy"}
EXCLUDED_FOLDERS = {"Viral-bacterial": "viral and bacterial merged into one label",
                    "Irritant-chemical": "not one of the five target classes"}


def ahash(data: bytes) -> int:
    img = Image.open(io.BytesIO(data)).convert("L").resize((16, 16))
    px = list(img.getdata())
    avg = sum(px) / len(px)
    h = 0
    for i, p in enumerate(px):
        if p > avg:
            h |= 1 << i
    return h


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def main() -> int:
    rng = random.Random(SEED)
    z = zipfile.ZipFile(RAW_ZIP)
    summary = {"excluded": {}, "classes": {}}
    for folder, reason in EXCLUDED_FOLDERS.items():
        n = sum(1 for n in z.namelist() if f"/{folder}/" in n and not n.endswith("/"))
        summary["excluded"][folder] = {"files": n, "reason": reason}

    kept_hashes: list[int] = []
    rows = []
    for folder, cls in FOLDER_TO_CLASS.items():
        all_names = [n for n in z.namelist() if f"/{folder}/" in n and not n.endswith("/")]
        # One file per source image: Roboflow exports add ".rf.<hash>" variants
        # (flips/crops of the same photo). Group by the base name before that
        # suffix so augmented copies of one photo cannot leak across splits.
        import re
        by_base = {}
        for n in sorted(all_names):
            base = re.split(r"_jpg\.rf\.|\.rf\.", n.split("/")[-1])[0]
            by_base.setdefault(base, n)
        names = sorted(by_base.values())
        variant_files = len(all_names) - len(names)
        seen_md5 = set()
        kept = []
        corrupt = dup = 0
        for n in names:
            data = z.read(n)
            md5 = hashlib.md5(data).hexdigest()
            if md5 in seen_md5:
                dup += 1
                continue
            seen_md5.add(md5)
            try:
                h = ahash(data)
                Image.open(io.BytesIO(data)).verify()
            except Exception:
                corrupt += 1
                continue
            if any(hamming(h, k) <= 4 for k in kept_hashes):
                dup += 1
                continue
            kept_hashes.append(h)
            kept.append((n, data))
            if len(kept) >= MAX_PER_CLASS:
                break
        rng.shuffle(kept)
        n = len(kept)
        n_test = max(1, round(n * 0.15))
        n_val = max(1, round(n * 0.15))
        splits = (["train"] * (n - n_val - n_test) + ["val"] * n_val + ["test"] * n_test)
        for (src, data), split in zip(kept, splits):
            dest_dir = OUT / split / cls
            dest_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{cls}_{hashlib.md5(data).hexdigest()[:12]}.jpg"
            dest = dest_dir / fname
            img = Image.open(io.BytesIO(data)).convert("RGB")
            img.save(dest, quality=92)
            rows.append({"file": str(dest.relative_to(OUT)), "class": cls, "split": split,
                         "source": "hf:chaudharyusman/Pink-Eye-z Multi-dataset.zip",
                         "source_file": src})
        summary["classes"][cls] = {"source_files": len(all_names),
                                   "augmented_variant_files": variant_files,
                                   "unique_source_images": len(names), "kept_unique": n,
                                   "duplicates_removed": dup, "corrupt_removed": corrupt,
                                   "train": splits.count("train"), "val": splits.count("val"),
                                   "test": splits.count("test")}
        print(cls, summary["classes"][cls])

    with open(OUT / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "class", "split", "source", "source_file"])
        w.writeheader()
        w.writerows(rows)
    import json
    (OUT / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["excluded"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
