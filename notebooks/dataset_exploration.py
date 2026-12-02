import os
import pandas as pd
import numpy as np

# Project dataset directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "raw")

print("=" * 60)
print("AWS CYBERSECURITY THREAT DETECTION")
print("CIC-IDS2017 DATASET EXPLORATION")
print("=" * 60)

# Locate CSV files
csv_files = [
    file for file in os.listdir(DATASET_DIR)
    if file.lower().endswith(".csv")
]

print(f"\nCSV files detected: {len(csv_files)}")

for file in sorted(csv_files):
    file_path = os.path.join(DATASET_DIR, file)
    file_size = os.path.getsize(file_path) / (1024 * 1024)

    print(f"{file} - {file_size:.2f} MB")

print("\nDataset file verification completed.")

# ============================================================
# STEP 2.3 - INSPECT DATASET COLUMNS AND DATA TYPES
# ============================================================

print("\n" + "=" * 60)
print("DATASET COLUMN INSPECTION")
print("=" * 60)

for file in sorted(csv_files):

    file_path = os.path.join(DATASET_DIR, file)

    print(f"\n\nFILE: {file}")
    print("-" * 60)

    # Read only the first 5 records
    df = pd.read_csv(
        file_path,
        nrows=5,
        encoding="utf-8-sig"
    )

    print(f"Number of columns: {len(df.columns)}")

    print("\nColumn names:")

    for column in df.columns:
        print(f"- {column}")

    print("\nData types:")
    print(df.dtypes.value_counts())

    if " Label" in df.columns:
        print("\nSample classification labels:")
        print(df[" Label"].value_counts().to_string())

    elif "Label" in df.columns:
        print("\nSample classification labels:")
        print(df["Label"].value_counts().to_string())

print("\nColumn inspection completed.")

# ============================================================
# STEP 2.4 - ANALYZE NETWORK TRAFFIC CLASSIFICATIONS
# ============================================================

from collections import Counter

print("\n" + "=" * 60)
print("NETWORK TRAFFIC CLASSIFICATION ANALYSIS")
print("=" * 60)

overall_labels = Counter()
overall_rows = 0

CHUNK_SIZE = 100000

for file in sorted(csv_files):

    file_path = os.path.join(DATASET_DIR, file)

    print(f"\nProcessing: {file}")

    file_labels = Counter()
    file_rows = 0

    # Read only the classification column in chunks
    for chunk in pd.read_csv(
        file_path,
        usecols=lambda column: column.strip() == "Label",
        chunksize=CHUNK_SIZE,
        encoding="utf-8-sig"
    ):

        label_column = chunk.columns[0]

        labels = (
            chunk[label_column]
            .astype("string")
            .str.strip()
        )

        counts = labels.value_counts(dropna=False)

        for label, count in counts.items():
            label_name = (
                "MISSING" if pd.isna(label) else str(label)
            )
            file_labels[label_name] += int(count)
            overall_labels[label_name] += int(count)

        file_rows += len(chunk)

    overall_rows += file_rows

    print(f"Total records: {file_rows:,}")
    print("Classification distribution:")

    for label, count in sorted(file_labels.items()):
        print(f"  {label}: {count:,}")

print("\n" + "=" * 60)
print("OVERALL CLASSIFICATION DISTRIBUTION")
print("=" * 60)

print(f"Total network records: {overall_rows:,}")

for label, count in sorted(overall_labels.items()):
    percentage = (count / overall_rows) * 100 if overall_rows else 0

    print(
        f"{label:<25} {count:>15,} "
        f"({percentage:.2f}%)"
    )

print("\nBinary classification summary:")

benign_count = overall_labels.get("BENIGN", 0)
suspicious_count = overall_rows - benign_count

print(f"Normal traffic:     {benign_count:,}")
print(f"Suspicious traffic: {suspicious_count:,}")

print("\nTraffic classification analysis completed.")

# ============================================================
# STEP 2.5 - MISSING AND INFINITE VALUE ANALYSIS
# ============================================================

from collections import Counter
import numpy as np

missing_counts = Counter()
infinite_counts = Counter()

total_rows_checked = 0
rows_with_missing = 0
rows_with_infinite = 0

CHUNK_SIZE = 100000

print("\n" + "=" * 60)
print("MISSING AND INFINITE VALUE ANALYSIS")
print("=" * 60)

for file in sorted(csv_files):
    file_path = os.path.join(DATASET_DIR, file)

    print(f"\nChecking: {file}")

    for chunk in pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        encoding="utf-8-sig"
    ):
        # Normalize column names for consistent reporting
        chunk.columns = chunk.columns.str.strip()

        # Count missing values
        missing = chunk.isna()
        missing_counts.update(missing.sum().to_dict())

        rows_with_missing += int(missing.any(axis=1).sum())

        # Count infinite values in numeric columns
        numeric_chunk = chunk.select_dtypes(include=[np.number])
        infinite = pd.DataFrame(
            np.isinf(numeric_chunk),
            columns=numeric_chunk.columns
        )

        infinite_counts.update(infinite.sum().to_dict())

        rows_with_infinite += int(infinite.any(axis=1).sum())

        total_rows_checked += len(chunk)

print("\n" + "=" * 60)
print("DATA QUALITY SUMMARY")
print("=" * 60)

print(f"Total rows checked: {total_rows_checked:,}")
print(f"Rows containing missing values: {rows_with_missing:,}")
print(f"Rows containing infinite values: {rows_with_infinite:,}")

print("\nColumns with missing values:")
found_missing = False

for column, count in missing_counts.most_common():
    if count > 0:
        print(f"{column:<35} {count:>12,}")
        found_missing = True

if not found_missing:
    print("No missing values found.")

print("\nColumns with infinite values:")
found_infinite = False

for column, count in infinite_counts.most_common():
    if count > 0:
        print(f"{column:<35} {count:>12,}")
        found_infinite = True

if not found_infinite:
    print("No infinite values found.")

print("\nMissing and infinite value analysis completed.")

import numpy as np

print("\n" + "=" * 60)
print("DUPLICATE RECORD ANALYSIS")
print("=" * 60)

CHUNK_SIZE = 50000
row_hashes = []
total_checked = 0

for file in sorted(csv_files):
    file_path = os.path.join(DATASET_DIR, file)
    file_rows = 0

    for chunk in pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        encoding="utf-8-sig"
    ):
        # Normalize column names for consistent hashing
        chunk.columns = chunk.columns.str.strip()

        hashes = pd.util.hash_pandas_object(
            chunk,
            index=False
        ).to_numpy(dtype=np.uint64)

        row_hashes.append(hashes)
        file_rows += len(chunk)

    total_checked += file_rows
    print(f"{file}: {file_rows:,} rows checked")

all_hashes = np.concatenate(row_hashes)

unique_hashes, counts = np.unique(
    all_hashes,
    return_counts=True
)

duplicate_rows = int(np.sum(counts - 1))
unique_rows = len(unique_hashes)

print("\n" + "=" * 60)
print("DUPLICATE ANALYSIS SUMMARY")
print("=" * 60)

print(f"Total rows checked: {total_checked:,}")
print(f"Unique records:     {unique_rows:,}")
print(f"Duplicate records:  {duplicate_rows:,}")

if duplicate_rows == 0:
    print("\nNo duplicate records detected.")
else:
    print("\nDuplicate records detected.")

print("\nDuplicate record analysis completed.")

print("\n" + "=" * 60)
print("CLASS IMBALANCE ASSESSMENT")
print("=" * 60)

benign_count = overall_labels.get("BENIGN", 0)

attack_count = sum(
    count for label, count in overall_labels.items()
    if label not in ("BENIGN", "MISSING")
)

total_labeled = benign_count + attack_count

print(f"Normal records:     {benign_count:,}")
print(f"Suspicious records: {attack_count:,}")

if attack_count > 0:
    imbalance_ratio = benign_count / attack_count
    print(f"Imbalance ratio:    {imbalance_ratio:.2f}:1")

print("\nBinary class percentages:")

print(
    f"Normal:     {benign_count / total_labeled * 100:.2f}%"
)

print(
    f"Suspicious: {attack_count / total_labeled * 100:.2f}%"
)

print("\nAttack category ranking:")

for label, count in sorted(
    overall_labels.items(),
    key=lambda item: item[1],
    reverse=True
):
    if label not in ("BENIGN", "MISSING"):
        percentage = count / total_labeled * 100
        print(f"{label:<35} {count:>10,} ({percentage:.2f}%)")

print("\nClass imbalance assessment completed.")
