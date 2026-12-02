import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter

BASE_DIR = Path("dataset/multiclass_capture_level_normalized")
CHUNK_SIZE = 50000

EXPECTED_ROWS = {
    "train.csv": 1502864,
    "validation.csv": 401822,
    "test.csv": 614848
}

for filename, expected_rows in EXPECTED_ROWS.items():

    path = BASE_DIR / filename

    print("\n" + "=" * 75)
    print(f"FULL INTEGRITY VALIDATION: {filename}")
    print("=" * 75)

    total_rows = 0
    missing_values = 0
    missing_labels = 0
    replacement_chars = 0
    infinite_values = 0
    label_counts = Counter()
    capture_counts = Counter()

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE, low_memory=False):

        total_rows += len(chunk)

        missing_values += int(chunk.isna().sum().sum())

        missing_labels += int(chunk["Label"].isna().sum())

        replacement_chars += int(
            chunk["Label"].astype("string")
            .str.contains("\uFFFD", regex=False, na=False)
            .sum()
        )

        numeric_columns = [
            col for col in chunk.columns
            if col not in ["Label", "SourceCaptureFile"]
        ]

        numeric_data = chunk[numeric_columns].select_dtypes(
            include=[np.number]
        )

        infinite_values += int(
            np.isinf(numeric_data.to_numpy()).sum()
        )

        label_counts.update(
            chunk["Label"].value_counts(dropna=False).to_dict()
        )

        capture_counts.update(
            chunk["SourceCaptureFile"].value_counts(dropna=False).to_dict()
        )

    print(f"Actual rows: {total_rows:,}")
    print(f"Expected rows: {expected_rows:,}")
    print(f"Row count match: {total_rows == expected_rows}")
    print(f"Missing values: {missing_values:,}")
    print(f"Missing labels: {missing_labels:,}")
    print(f"Replacement characters: {replacement_chars:,}")
    print(f"Infinite numeric values: {infinite_values:,}")

    print("\nLABEL DISTRIBUTION")
    for label, count in sorted(label_counts.items()):
        print(f"{str(label):35} {count:>12,}")

    print("\nCAPTURE DISTRIBUTION")
    for capture, count in sorted(capture_counts.items()):
        print(f"{str(capture):65} {count:>12,}")

    passed = (
        total_rows == expected_rows
        and missing_values == 0
        and missing_labels == 0
        and replacement_chars == 0
        and infinite_values == 0
    )

    print("\nRESULT:", "PASS" if passed else "FAIL")

print("\n" + "=" * 75)
print("FULL DATASET INTEGRITY SCAN FINISHED")
print("=" * 75)
