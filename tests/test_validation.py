from __future__ import annotations

import pytest

from brain_tumor_detection.data.validation import (
    compute_dhash,
    hamming,
    save_report,
    scan_dataset,
    validate_dataset,
)


def test_scan_flags_corrupt_and_unsupported_files(dataset_dir, cfg):
    frame = scan_dataset(dataset_dir, cfg)
    bad = frame[~frame["valid"]].set_index("path")["issue"]
    assert bad["yes/broken.jpg"].startswith("corrupt")
    assert bad["no/notes.txt"].startswith("unsupported_extension")
    assert frame["valid"].sum() == 41  # 40 images + 1 duplicate copy


def test_small_images_are_invalid(tmp_path, cfg):
    import cv2
    import numpy as np

    for cls in ("no", "yes"):
        (tmp_path / cls).mkdir()
        cv2.imwrite(str(tmp_path / cls / "tiny.png"), np.full((8, 8, 3), 100, np.uint8))
    frame = scan_dataset(tmp_path, cfg)
    assert not frame["valid"].any()
    assert frame["issue"].str.startswith("too_small").all()


def test_missing_class_folder_raises(tmp_path, cfg):
    (tmp_path / "no").mkdir()
    with pytest.raises(FileNotFoundError):
        scan_dataset(tmp_path, cfg)


def test_duplicates_are_grouped_and_reported(dataset_dir, cfg):
    report = validate_dataset(dataset_dir, cfg)
    summary, manifest = report.summary, report.manifest
    assert summary["exact_duplicate_files"] == 1
    assert summary["invalid_images"] == 2
    assert summary["class_counts"] == {"no": 20, "yes": 21}
    original = manifest[manifest["path"] == "yes/yes_000.jpg"]["group_id"].item()
    copy = manifest[manifest["path"] == "yes/yes_000_copy.jpg"]["group_id"].item()
    assert original == copy
    assert summary["patient_level_split_possible"] is False


def test_cross_class_duplicates_are_detected(dataset_dir, cfg):
    source = dataset_dir / "yes" / "yes_001.jpg"
    (dataset_dir / "no" / "conflict.jpg").write_bytes(source.read_bytes())
    report = validate_dataset(dataset_dir, cfg)
    assert report.summary["cross_class_duplicate_groups"] >= 1


def test_fingerprint_is_stable_and_content_sensitive(dataset_dir, cfg):
    first = validate_dataset(dataset_dir, cfg).summary["dataset_fingerprint"]
    assert validate_dataset(dataset_dir, cfg).summary["dataset_fingerprint"] == first
    (dataset_dir / "no" / "no_000.jpg").write_bytes(
        (dataset_dir / "no" / "no_001.jpg").read_bytes()
    )
    assert validate_dataset(dataset_dir, cfg).summary["dataset_fingerprint"] != first


def test_report_is_saved(dataset_dir, cfg):
    manifest_path, metadata_path = save_report(validate_dataset(dataset_dir, cfg), cfg)
    assert manifest_path.is_file() and metadata_path.is_file()


def test_dhash_hamming():
    import numpy as np

    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (32, 32)).astype("uint8")
    assert hamming(compute_dhash(img), compute_dhash(img)) == 0
    assert hamming(compute_dhash(img), compute_dhash(255 - img)) > 20


def test_near_duplicates_need_pixel_confirmation(tmp_path, cfg):
    import cv2
    import numpy as np
    import pandas as pd
    from helpers import synthetic_image

    from brain_tumor_detection.data.validation import assign_duplicate_groups

    rng = np.random.default_rng(0)
    base = synthetic_image(1, rng, size=128)
    other = synthetic_image(0, rng, size=128)
    cv2.imwrite(str(tmp_path / "a.png"), base)
    cv2.imwrite(str(tmp_path / "a_small.png"), cv2.resize(base, (96, 96)))  # same scan, resized
    cv2.imwrite(str(tmp_path / "b.png"), other)
    same_hash = "00000000000000ff"  # force a dHash collision for the different image
    frame = pd.DataFrame(
        {
            "path": ["a.png", "a_small.png", "b.png"],
            "sha256": ["1", "2", "3"],
            "dhash": [same_hash] * 3,
        }
    )
    grouped = assign_duplicate_groups(frame, near_hamming=4, root=tmp_path, min_correlation=0.95)
    ids = grouped["group_id"].tolist()
    assert ids[0] == ids[1] != ids[2]
    unconfirmed = assign_duplicate_groups(frame, near_hamming=4)  # hash-only: over-merges
    assert len(set(unconfirmed["group_id"])) == 1
