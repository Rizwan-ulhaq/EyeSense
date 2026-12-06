import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eyesense import config
from eyesense.data import load_manifest, split_rows


def test_manifest_exists_and_classes_match_taxonomy():
    rows, classes = load_manifest()
    assert rows, "manifest is empty"
    assert set(classes) <= set(config.CLASSES)
    assert "healthy" in classes and "allergic" in classes


def test_splits_are_stratified_and_nonempty():
    rows, classes = load_manifest()
    for cls in classes:
        for split in ("train", "val", "test"):
            n = len([r for r in split_rows(rows, split) if r["class"] == cls])
            assert n > 0, f"no {split} rows for {cls}"


def test_all_manifest_files_exist():
    rows, _ = load_manifest()
    for r in rows:
        assert (config.DATA_ROOT / r["file"]).exists(), r["file"]


def test_no_file_in_two_splits():
    rows, _ = load_manifest()
    files = [r["file"] for r in rows]
    assert len(files) == len(set(files))
