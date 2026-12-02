from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "dataset" / "capture_level"

CHUNK_SIZE = 50_000

SPLITS = {
    "train": {
        "Monday-WorkingHours.pcap_ISCX.csv",
        "Tuesday-WorkingHours.pcap_ISCX.csv",
        "Wednesday-workingHours.pcap_ISCX.csv",
    },
    "validation": {
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    },
    "test": {
        "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    },
}

# ============================================================
# LOAD SCHEMA AND VERIFY PARTITIONS
# ============================================================

print("=" * 75)
print("CAPTURE-LEVEL INTEGRITY AND FEATURE-OVERLAP AUDIT")
print("=" * 75)

feature_columns = None
feature_hashes = {}
partition_stats = {}

for split, expected_files in SPLITS.items():

    path = DATA_DIR / f"{split}.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    print(f"\nAuditing {split.upper()}...")

    hashes = set()
    capture_counts = Counter()
    label_counts = Counter()
    total = 0

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):

        if feature_columns is None:
            if "SourceCaptureFile" not in chunk.columns:
                raise ValueError("Missing provenance column.")

            if "Label" not in chunk.columns:
                raise ValueError("Missing Label column.")

            feature_columns = [
                col for col in chunk.columns
                if col not in ["Label", "SourceCaptureFile"]
            ]

        current_features = [
            col for col in chunk.columns
            if col not in ["Label", "SourceCaptureFile"]
        ]

        if current_features != feature_columns:
            raise ValueError(f"Feature schema mismatch in {split}.")

        if chunk.isna().any().any():
            raise ValueError(f"Missing values found in {split}.")

        if not chunk["Label"].isin([0, 1]).all():
            raise ValueError(f"Invalid labels found in {split}.")

        if not set(chunk["SourceCaptureFile"]).issubset(expected_files):
            raise ValueError(f"Unexpected capture file in {split}.")

        values = chunk[feature_columns].to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite feature values in {split}.")

        # Hash features WITHOUT Label to detect conflicting labels
        # and identical feature vectors across partitions.
        chunk_hashes = pd.util.hash_pandas_object(
            chunk[feature_columns],
            index=False,
        ).to_numpy(dtype=np.uint64)

        hashes.update(int(value) for value in chunk_hashes)

        total += len(chunk)
        capture_counts.update(chunk["SourceCaptureFile"].value_counts().to_dict())
        label_counts.update(chunk["Label"].value_counts().to_dict())

    actual_files = set(capture_counts)

    if actual_files != expected_files:
        raise ValueError(
            f"Capture assignment mismatch in {split}. "
            f"Missing: {expected_files - actual_files}; "
            f"Unexpected: {actual_files - expected_files}"
        )

    feature_hashes[split] = hashes

    partition_stats[split] = {
        "records": total,
        "normal": label_counts.get(0, 0),
        "suspicious": label_counts.get(1, 0),
        "unique_feature_hashes": len(hashes),
        "capture_counts": capture_counts,
    }

    print(f"Records: {total:,}")
    print(f"Unique feature hashes: {len(hashes):,}")
    print(f"Normal: {label_counts.get(0, 0):,}")
    print(f"Suspicious: {label_counts.get(1, 0):,}")

    print("\nCapture file distribution:")

    for filename, count in sorted(capture_counts.items()):
        print(f"  {filename}: {count:,}")

# ============================================================
# CROSS-PARTITION FEATURE OVERLAP
# ============================================================

print("\n" + "=" * 75)
print("CROSS-PARTITION FEATURE OVERLAP")
print("=" * 75)

train_hashes = feature_hashes["train"]
validation_hashes = feature_hashes["validation"]
test_hashes = feature_hashes["test"]

train_validation = train_hashes & validation_hashes
train_test = train_hashes & test_hashes
validation_test = validation_hashes & test_hashes

print(f"Train vs Validation: {len(train_validation):,}")
print(f"Train vs Test:       {len(train_test):,}")
print(f"Validation vs Test:  {len(validation_test):,}")

overlap_total = (
    len(train_validation)
    + len(train_test)
    + len(validation_test)
)

if overlap_total:
    print("\nWARNING: Identical feature hashes exist across partitions.")
else:
    print("\nCross-partition feature overlap: NONE")

# ============================================================
# FINAL SUMMARY
# ============================================================

total_records = sum(
    item["records"] for item in partition_stats.values()
)

print("\n" + "=" * 75)
print("FINAL INTEGRITY AUDIT")
print("=" * 75)

print(f"Total records: {total_records:,}")
print(f"Feature count: {len(feature_columns)}")
print(f"Cross-partition feature overlaps: {overlap_total:,}")

if total_records != 2_520_798:
    raise RuntimeError("Unexpected total record count.")

if overlap_total:
    raise RuntimeError("Cross-partition feature overlap detected.")

print("\nCAPTURE-LEVEL INTEGRITY AUDIT PASSED.")
