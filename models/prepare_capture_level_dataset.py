from pathlib import Path
from collections import Counter
import json

import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "capture_level"

CHUNK_SIZE = 50_000

CAPTURE_SPLITS = {
    "Monday-WorkingHours.pcap_ISCX.csv": "train",
    "Tuesday-WorkingHours.pcap_ISCX.csv": "train",
    "Wednesday-workingHours.pcap_ISCX.csv": "train",

    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": "validation",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": "validation",

    "Friday-WorkingHours-Morning.pcap_ISCX.csv": "test",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": "test",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": "test",
}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# Remove previous outputs before rebuilding datasets.
for split in ["train", "validation", "test"]:
    output_file = OUTPUT_DIR / f"{split}.csv"

    if output_file.exists():
        output_file.unlink()

audit_file = OUTPUT_DIR / "capture_level_audit.json"

if audit_file.exists():
    audit_file.unlink()

print("Previous capture-level outputs cleared.")

# ============================================================
# FILE ASSIGNMENT VALIDATION
# ============================================================

csv_files = sorted(RAW_DIR.glob("*.csv"))

actual_files = {file.name for file in csv_files}
expected_files = set(CAPTURE_SPLITS)

if actual_files != expected_files:
    raise RuntimeError(
        f"Capture file mismatch.\n"
        f"Missing: {expected_files - actual_files}\n"
        f"Unexpected: {actual_files - expected_files}"
    )

# ============================================================
# INITIALIZE GLOBAL DEDUPLICATION
# ============================================================

seen_hashes = set()

stats = {
    split: {
        "input": 0,
        "invalid_removed": 0,
        "duplicates_removed": 0,
        "output": 0,
        "files": {},
    }
    for split in ["train", "validation", "test"]
}

feature_columns = None
schema_reference = None

print("=" * 75)
print("CAPTURE-LEVEL DATASET PREPARATION")
print("Original alphabetical deduplication order")
print("=" * 75)

# ============================================================
# PROCESS ALL FILES ALPHABETICALLY
# ============================================================

for file_path in csv_files:

    filename = file_path.name
    split = CAPTURE_SPLITS[filename]

    output_file = OUTPUT_DIR / f"{split}.csv"

    file_stats = Counter()

    print(f"\nProcessing: {filename}")
    print(f"Assigned partition: {split.upper()}")

    for chunk in pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        encoding="utf-8-sig",
        low_memory=False,
    ):

        chunk.columns = chunk.columns.str.strip()

        if "Label" not in chunk.columns:
            raise ValueError(f"Missing Label column: {filename}")

        if len(chunk.columns) != 79:
            raise ValueError(f"Unexpected schema: {filename}")

        current_features = [
            column for column in chunk.columns
            if column != "Label"
        ]

        if feature_columns is None:
            feature_columns = current_features
            schema_reference = chunk.columns.tolist()

        elif chunk.columns.tolist() != schema_reference:
            raise ValueError(f"Schema mismatch: {filename}")

        stats[split]["input"] += len(chunk)
        file_stats["input"] += len(chunk)

        labels = chunk["Label"].astype("string").str.strip()

        valid_labels = labels.notna() & labels.ne("")

        chunk = chunk.loc[valid_labels].copy()
        labels = labels.loc[valid_labels]

        for column in feature_columns:
            chunk[column] = pd.to_numeric(
                chunk[column], errors="coerce"
            )

        chunk[feature_columns] = chunk[
            feature_columns
        ].replace([np.inf, -np.inf], np.nan)

        before_cleaning = len(chunk)

        chunk = chunk.dropna(subset=feature_columns)

        invalid_count = before_cleaning - len(chunk)

        stats[split]["invalid_removed"] += invalid_count
        file_stats["invalid_removed"] += invalid_count

        labels = labels.loc[chunk.index]

        chunk["Label"] = labels.ne("BENIGN").astype("int8")

        hashes = pd.util.hash_pandas_object(
            chunk[feature_columns + ["Label"]],
            index=False,
        ).to_numpy(dtype=np.uint64)

        keep_positions = []

        for position, hash_value in enumerate(hashes):

            key = int(hash_value)

            if key in seen_hashes:
                stats[split]["duplicates_removed"] += 1
                file_stats["duplicates_removed"] += 1
                continue

            seen_hashes.add(key)
            keep_positions.append(position)

        if not keep_positions:
            continue

        chunk = chunk.iloc[keep_positions].copy()

        chunk["SourceCaptureFile"] = filename

        chunk.to_csv(
            output_file,
            mode="a",
            header=not output_file.exists(),
            index=False,
        )

        stats[split]["output"] += len(chunk)
        file_stats["output"] += len(chunk)

    stats[split]["files"][filename] = dict(file_stats)

    print(
        f"Input: {file_stats['input']:,} | "
        f"Invalid: {file_stats['invalid_removed']:,} | "
        f"Duplicates: {file_stats['duplicates_removed']:,} | "
        f"Retained: {file_stats['output']:,}"
    )

# ============================================================
# VALIDATE PARTITIONS
# ============================================================

print("\n" + "=" * 75)
print("CAPTURE-LEVEL DATASET VALIDATION")
print("=" * 75)

audit = {
    "deduplication_order": "alphabetical_original_capture_order",
    "split_files": {
        split: sorted(
            filename
            for filename, assigned_split in CAPTURE_SPLITS.items()
            if assigned_split == split
        )
        for split in ["train", "validation", "test"]
    },
    "split_statistics": stats,
    "validation": {},
}

total_input = sum(item["input"] for item in stats.values())
total_invalid = sum(item["invalid_removed"] for item in stats.values())
total_duplicates = sum(item["duplicates_removed"] for item in stats.values())
total_output = sum(item["output"] for item in stats.values())

if total_input != total_invalid + total_duplicates + total_output:
    raise RuntimeError("Global record accounting failed.")

for split in ["train", "validation", "test"]:

    output_file = OUTPUT_DIR / f"{split}.csv"

    if not output_file.exists():
        raise RuntimeError(f"Missing output: {output_file}")

    df = pd.read_csv(output_file, low_memory=False)

    if df.empty:
        raise RuntimeError(f"{split} dataset is empty.")

    if len(df.columns) != 80:
        raise RuntimeError(f"Unexpected schema in {split}.")

    if df.isna().any().any():
        raise RuntimeError(f"Missing values in {split}.")

    if not df["Label"].isin([0, 1]).all():
        raise RuntimeError(f"Invalid labels in {split}.")

    expected_sources = set(audit["split_files"][split])

    actual_sources = set(df["SourceCaptureFile"].unique())

    if not actual_sources.issubset(expected_sources):
        raise RuntimeError(f"Unexpected source file in {split}.")

    normal = int((df["Label"] == 0).sum())
    suspicious = int((df["Label"] == 1).sum())

    audit["validation"][split] = {
        "records": len(df),
        "normal": normal,
        "suspicious": suspicious,
        "normal_percentage": round(normal / len(df) * 100, 4),
        "suspicious_percentage": round(
            suspicious / len(df) * 100, 4
        ),
        "capture_files": sorted(actual_sources),
    }

    print(
        f"{split.upper():<12} "
        f"Records: {len(df):>10,} | "
        f"Normal: {normal:>10,} | "
        f"Suspicious: {suspicious:>10,}"
    )

# ============================================================
# GLOBAL ACCOUNTING
# ============================================================

audit["global_accounting"] = {
    "input": total_input,
    "invalid_removed": total_invalid,
    "duplicates_removed": total_duplicates,
    "output": total_output,
    "passed": True,
}

audit_file = OUTPUT_DIR / "capture_level_audit.json"

with open(audit_file, "w", encoding="utf-8") as file:
    json.dump(audit, file, indent=4)

print("\nGLOBAL ACCOUNTING")
print(f"Input:       {total_input:,}")
print(f"Invalid:     {total_invalid:,}")
print(f"Duplicates:  {total_duplicates:,}")
print(f"Output:      {total_output:,}")

print("\nCAPTURE-LEVEL DATASET PREPARATION COMPLETED.")
print(f"Audit report: {audit_file}")
