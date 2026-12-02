from pathlib import Path
import json
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "dataset" / "capture_level_cleaned"
SOURCE_DIR = PROJECT_ROOT / "dataset" / "capture_level"

CHUNK_SIZE = 50_000
SPLITS = ["train", "validation", "test"]

print("=" * 75)
print("CLEANED CAPTURE-LEVEL DATASET VALIDATION")
print("=" * 75)

with open(DATA_DIR / "conflict_removal_audit.json", encoding="utf-8") as f:
    removal_audit = json.load(f)

overlap_report = pd.read_csv(
    SOURCE_DIR / "feature_overlap_verification.csv",
    dtype={"FeatureHash": "string"}
)

conflicting_hashes = set(
    overlap_report["FeatureHash"].dropna().astype(str)
)

if len(conflicting_hashes) != 632:
    raise RuntimeError("Expected exactly 632 conflicting hashes.")

feature_hash_sets = {}
schemas = {}
total_errors = 0

for split in SPLITS:
    print(f"\nValidating {split.upper()}...")

    path = DATA_DIR / f"{split}.csv"
    expected_rows = removal_audit["splits"][split]["retained_rows"]

    if not path.exists():
        raise FileNotFoundError(path)

    feature_hashes = set()
    row_count = 0
    label_counts = {0: 0, 1: 0}
    invalid_numeric_rows = 0
    missing_value_count = 0
    conflicting_hash_count = 0

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):
        row_count += len(chunk)

        if "Label" not in chunk.columns:
            raise RuntimeError(f"{split}: Label column missing")

        if "SourceCaptureFile" not in chunk.columns:
            raise RuntimeError(
                f"{split}: SourceCaptureFile column missing"
            )

        current_schema = tuple(chunk.columns)

        if split not in schemas:
            schemas[split] = current_schema
        elif schemas[split] != current_schema:
            raise RuntimeError(f"{split}: inconsistent CSV schema")

        feature_columns = [
            col for col in chunk.columns
            if col not in ["Label", "SourceCaptureFile"]
        ]

        if chunk[feature_columns].isna().any().any():
            missing_value_count += int(
                chunk[feature_columns].isna().sum().sum()
            )

        numeric = chunk[feature_columns].apply(
            pd.to_numeric, errors="coerce"
        )

        values = numeric.to_numpy(dtype=np.float64)

        invalid_numeric_rows += int(
            (~np.isfinite(values)).any(axis=1).sum()
        )

        labels = chunk["Label"]

        invalid_labels = ~labels.isin([0, 1])
        if invalid_labels.any():
            raise RuntimeError(f"{split}: non-binary labels found")

        counts = labels.value_counts().to_dict()
        label_counts[0] += int(counts.get(0, 0))
        label_counts[1] += int(counts.get(1, 0))

        hashes = pd.util.hash_pandas_object(
            chunk[feature_columns],
            index=False
        ).to_numpy(dtype="uint64")

        hash_strings = [str(int(value)) for value in hashes]

        conflicting_hash_count += sum(
            value in conflicting_hashes for value in hash_strings
        )

        feature_hashes.update(int(value) for value in hashes)

    if row_count != expected_rows:
        raise RuntimeError(
            f"{split}: expected {expected_rows:,}, got {row_count:,}"
        )

    if missing_value_count:
        raise RuntimeError(
            f"{split}: found {missing_value_count:,} missing feature values"
        )

    if invalid_numeric_rows:
        raise RuntimeError(
            f"{split}: found {invalid_numeric_rows:,} rows "
            "with non-finite or non-numeric features"
        )

    if conflicting_hash_count:
        raise RuntimeError(
            f"{split}: {conflicting_hash_count:,} conflicting "
            "feature hash occurrences remain"
        )

    feature_hash_sets[split] = feature_hashes

    print(f"Rows:                 {row_count:,}")
    print(f"Unique feature hashes: {len(feature_hashes):,}")
    print(f"Benign:               {label_counts[0]:,}")
    print(f"Suspicious:           {label_counts[1]:,}")
    print(f"Missing values:       {missing_value_count:,}")
    print(f"Invalid numeric rows: {invalid_numeric_rows:,}")
    print(f"Conflicting hashes:   {conflicting_hash_count:,}")

# ---------------------------------------------------------------------
# Schema consistency
# ---------------------------------------------------------------------

print("\n" + "=" * 75)
print("SCHEMA VALIDATION")
print("=" * 75)

if not (
    schemas["train"] == schemas["validation"] == schemas["test"]
):
    raise RuntimeError("Dataset schemas do not match.")

print(f"Columns in each split: {len(schemas['train'])}")
print("All three schemas match.")

# ---------------------------------------------------------------------
# Cross-partition overlap
# ---------------------------------------------------------------------

print("\n" + "=" * 75)
print("CROSS-PARTITION FEATURE OVERLAP")
print("=" * 75)

pairs = [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test"),
]

for first, second in pairs:
    shared = feature_hash_sets[first] & feature_hash_sets[second]

    print(f"{first.upper()} vs {second.upper()}: {len(shared):,}")

    if shared:
        raise RuntimeError(
            f"Cross-partition feature overlap remains: {first} vs {second}"
        )

# ---------------------------------------------------------------------
# Final result
# ---------------------------------------------------------------------

total_rows = sum(
    removal_audit["splits"][split]["retained_rows"]
    for split in SPLITS
)

print("\n" + "=" * 75)
print("FINAL VALIDATION RESULT")
print("=" * 75)
print(f"Total retained rows: {total_rows:,}")
print("Binary labels: PASS")
print("Numeric feature integrity: PASS")
print("Missing values: PASS")
print("Schema consistency: PASS")
print("Conflicting hashes removed: PASS")
print("Cross-partition overlap: PASS")
print("\nALL CLEANED DATASET VALIDATION CHECKS PASSED.")
