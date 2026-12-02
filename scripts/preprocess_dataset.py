import os
import glob

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DIR = os.path.join(BASE_DIR, "dataset", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "dataset", "processed")

CLEANED_FILE = os.path.join(
    PROCESSED_DIR,
    "cic_ids2017_cleaned.csv"
)

TRAIN_FILE = os.path.join(PROCESSED_DIR, "train.csv")
VALIDATION_FILE = os.path.join(PROCESSED_DIR, "validation.csv")
TEST_FILE = os.path.join(PROCESSED_DIR, "test.csv")

RANDOM_STATE = 42
CHUNK_SIZE = 50000

os.makedirs(PROCESSED_DIR, exist_ok=True)

csv_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")))

# ============================================================
# STEP 1: CLEAN RAW DATA
# ============================================================

print("=" * 60)
print("CIC-IDS2017 DATA PREPROCESSING")
print("=" * 60)

seen_hashes = set()

total_input = 0
missing_removed = 0
duplicate_removed = 0
total_output = 0

if os.path.exists(CLEANED_FILE):
    os.remove(CLEANED_FILE)

first_output_chunk = True

for file_path in csv_files:

    print(f"\nProcessing: {os.path.basename(file_path)}")

    for chunk in pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        encoding="utf-8-sig",
        low_memory=False
    ):

        chunk.columns = chunk.columns.str.strip()
        total_input += len(chunk)

        chunk["Label"] = (
            chunk["Label"].astype("string").str.strip()
        )

        valid_labels = (
            chunk["Label"].notna()
            & chunk["Label"].ne("")
        )

        chunk = chunk.loc[valid_labels].copy()

        feature_columns = [
            col for col in chunk.columns if col != "Label"
        ]

        for column in feature_columns:
            chunk[column] = pd.to_numeric(
                chunk[column], errors="coerce"
            )

        chunk[feature_columns] = chunk[
            feature_columns
        ].replace([np.inf, -np.inf], np.nan)

        before_missing = len(chunk)

        chunk = chunk.dropna(subset=feature_columns)

        missing_removed += before_missing - len(chunk)

        chunk["Label"] = (
            chunk["Label"].ne("BENIGN").astype("int8")
        )

        hashes = pd.util.hash_pandas_object(
            chunk, index=False
        ).to_numpy(dtype=np.uint64)

        keep_mask = []

        for value in hashes:
            hash_value = int(value)

            if hash_value in seen_hashes:
                keep_mask.append(False)
                duplicate_removed += 1
            else:
                keep_mask.append(True)
                seen_hashes.add(hash_value)

        chunk = chunk.loc[keep_mask]

        if chunk.empty:
            continue

        chunk.to_csv(
            CLEANED_FILE,
            mode="w" if first_output_chunk else "a",
            header=first_output_chunk,
            index=False
        )

        first_output_chunk = False
        total_output += len(chunk)

    print("Completed.")

print("\nCleaning summary:")
print(f"Input records:       {total_input:,}")
print(f"Missing removed:     {missing_removed:,}")
print(f"Duplicates removed:  {duplicate_removed:,}")
print(f"Cleaned records:     {total_output:,}")

if total_input != (
    missing_removed + duplicate_removed + total_output
):
    raise RuntimeError("Cleaning record accounting failed.")

# ============================================================
# STEP 2: LOAD AND VALIDATE CLEANED DATASET
# ============================================================

print("\n" + "=" * 60)
print("VALIDATING CLEANED DATASET")
print("=" * 60)

df = pd.read_csv(CLEANED_FILE, low_memory=False)

if len(df.columns) != 79:
    raise ValueError("Unexpected number of columns.")

if not df["Label"].isin([0, 1]).all():
    raise ValueError("Invalid labels found.")

if df.isna().any().any():
    raise ValueError("Missing values detected.")

if np.isinf(
    df.drop(columns=["Label"]).to_numpy(dtype=np.float64)
).any():
    raise ValueError("Infinite values detected.")

if len(df) != total_output:
    raise ValueError("Cleaned row count mismatch.")

print(f"Validated records: {len(df):,}")
print("Schema: PASS")
print("Labels: PASS")
print("Missing values: PASS")
print("Infinite values: PASS")

# ============================================================
# STEP 3: STRATIFIED TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("\n" + "=" * 60)
print("STRATIFIED DATASET SPLITTING")
print("=" * 60)

X = df.drop(columns=["Label"])
y = df["Label"]

# First split: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

# Second split: 15% validation, 15% testing
X_validation, X_test, y_validation, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

# ============================================================
# STEP 4: SAVE SPLITS
# ============================================================

train_df = X_train.copy()
train_df["Label"] = y_train

validation_df = X_validation.copy()
validation_df["Label"] = y_validation

test_df = X_test.copy()
test_df["Label"] = y_test

train_df.to_csv(TRAIN_FILE, index=False)
validation_df.to_csv(VALIDATION_FILE, index=False)
test_df.to_csv(TEST_FILE, index=False)

# ============================================================
# STEP 5: SPLIT SUMMARY
# ============================================================

datasets = {
    "Training": train_df,
    "Validation": validation_df,
    "Testing": test_df
}

print("\n" + "=" * 60)
print("DATASET SPLIT SUMMARY")
print("=" * 60)

for name, dataset in datasets.items():

    normal = int((dataset["Label"] == 0).sum())
    suspicious = int((dataset["Label"] == 1).sum())

    print(f"\n{name}:")
    print(f"Total records: {len(dataset):,}")
    print(f"Normal:        {normal:,} ({normal / len(dataset) * 100:.2f}%)")
    print(f"Suspicious:    {suspicious:,} ({suspicious / len(dataset) * 100:.2f}%)")

# ============================================================
# STEP 6: FINAL ACCOUNTING
# ============================================================

total_split = (
    len(train_df)
    + len(validation_df)
    + len(test_df)
)

print("\n" + "=" * 60)
print("FINAL SPLIT VALIDATION")
print("=" * 60)

print(f"Cleaned records: {len(df):,}")
print(f"Split records:   {total_split:,}")

if total_split != len(df):
    raise RuntimeError("Split accounting failed.")

if (
    len(set(train_df.index) & set(validation_df.index)) > 0
    or len(set(train_df.index) & set(test_df.index)) > 0
    or len(set(validation_df.index) & set(test_df.index)) > 0
):
    raise RuntimeError("Dataset overlap detected.")

print("Record accounting: PASS")
print("Dataset separation: PASS")
print("\nTrain/validation/test splitting completed.")
