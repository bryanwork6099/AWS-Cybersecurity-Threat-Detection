
from pathlib import Path
import json
from collections import Counter

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SOURCE_DIR = PROJECT_ROOT / "dataset" / "capture_level"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "capture_level_cleaned"

OVERLAP_REPORT = SOURCE_DIR / "feature_overlap_verification.csv"
AUDIT_OUTPUT = OUTPUT_DIR / "conflict_removal_audit.json"

SPLITS = ["train", "validation", "test"]
CHUNK_SIZE = 50_000

print("=" * 75)
print("CAPTURE-LEVEL CONFLICTING FEATURE VECTOR REMOVAL")
print("=" * 75)

# ---------------------------------------------------------------------
# 1. Validate inputs and output destination
# ---------------------------------------------------------------------

if not OVERLAP_REPORT.exists():
    raise FileNotFoundError(f"Missing overlap report: {OVERLAP_REPORT}")

for split in SPLITS:
    source_file = SOURCE_DIR / f"{split}.csv"
    if not source_file.exists():
        raise FileNotFoundError(f"Missing source dataset: {source_file}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

existing_outputs = [
    OUTPUT_DIR / f"{split}.csv" for split in SPLITS
]
existing_outputs.append(AUDIT_OUTPUT)

if any(path.exists() for path in existing_outputs):
    raise FileExistsError(
        "Cleaned output files already exist. "
        "Move or rename the existing capture_level_cleaned folder "
        "before running this script again."
    )

# ---------------------------------------------------------------------
# 2. Load and validate conflicting hashes
# ---------------------------------------------------------------------

print("\nLoading verified overlap report...")

report = pd.read_csv(
    OVERLAP_REPORT,
    dtype={"FeatureHash": "string"}
)

required_columns = {
    "FeatureHash",
    "ExactFeatureEquality",
    "FirstLabels",
    "SecondLabels",
    "FirstCaptureFiles",
    "SecondCaptureFiles",
}

missing_columns = required_columns - set(report.columns)

if missing_columns:
    raise ValueError(f"Missing report columns: {sorted(missing_columns)}")

if not report["ExactFeatureEquality"].astype(str).str.lower().eq("true").all():
    raise ValueError("Report contains non-exact feature matches.")

conflicting_hashes = set(
    report["FeatureHash"].dropna().astype(str)
)

if len(conflicting_hashes) != 632:
    raise ValueError(
        f"Expected 632 unique conflicting hashes, "
        f"found {len(conflicting_hashes)}. Stopping."
    )

if report["FeatureHash"].isna().any():
    raise ValueError("Overlap report contains missing feature hashes.")

print(f"Verified conflicting hashes: {len(conflicting_hashes):,}")
print("All reported matches are exact.")

# ---------------------------------------------------------------------
# 3. Remove every occurrence from each partition
# ---------------------------------------------------------------------

audit = {
    "policy": (
        "Remove every occurrence of all verified conflicting feature "
        "vectors from train, validation, and test."
    ),
    "source_directory": str(SOURCE_DIR),
    "output_directory": str(OUTPUT_DIR),
    "overlap_report": str(OVERLAP_REPORT),
    "verified_conflicting_unique_hashes": len(conflicting_hashes),
    "chunk_size": CHUNK_SIZE,
    "splits": {},
}

for split in SPLITS:
    print(f"\nProcessing {split.upper()}...")

    source_file = SOURCE_DIR / f"{split}.csv"
    output_file = OUTPUT_DIR / f"{split}.csv"

    total_rows = 0
    removed_rows = 0
    kept_rows = 0

    removed_labels = Counter()
    removed_by_capture = Counter()
    kept_labels = Counter()

    first_chunk = True

    for chunk in pd.read_csv(source_file, chunksize=CHUNK_SIZE):
        if "Label" not in chunk.columns:
            raise ValueError(f"{split}: missing Label column")

        if "SourceCaptureFile" not in chunk.columns:
            raise ValueError(
                f"{split}: missing SourceCaptureFile column"
            )

        feature_columns = [
            col for col in chunk.columns
            if col not in ["Label", "SourceCaptureFile"]
        ]

        hashes = pd.util.hash_pandas_object(
            chunk[feature_columns],
            index=False
        ).to_numpy(dtype="uint64")

        hash_strings = pd.Series(
            [str(int(value)) for value in hashes],
            index=chunk.index
        )

        remove_mask = hash_strings.isin(conflicting_hashes)

        removed = chunk.loc[remove_mask]
        kept = chunk.loc[~remove_mask]

        total_rows += len(chunk)
        removed_rows += len(removed)
        kept_rows += len(kept)

        removed_labels.update(
            removed["Label"].value_counts().to_dict()
        )

        removed_by_capture.update(
            removed["SourceCaptureFile"].value_counts().to_dict()
        )

        kept_labels.update(
            kept["Label"].value_counts().to_dict()
        )

        kept.to_csv(
            output_file,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        first_chunk = False

    if total_rows != removed_rows + kept_rows:
        raise RuntimeError(f"{split}: row accounting failed")

    if first_chunk:
        raise RuntimeError(f"{split}: source dataset was empty")

    audit["splits"][split] = {
        "source_rows": total_rows,
        "removed_rows": removed_rows,
        "retained_rows": kept_rows,
        "removed_labels": {
            str(k): int(v) for k, v in removed_labels.items()
        },
        "retained_labels": {
            str(k): int(v) for k, v in kept_labels.items()
        },
        "removed_by_capture": {
            str(k): int(v) for k, v in removed_by_capture.items()
        },
        "output_file": str(output_file),
    }

    print(f"Source rows:   {total_rows:,}")
    print(f"Removed rows:  {removed_rows:,}")
    print(f"Retained rows: {kept_rows:,}")
    print(f"Removed labels: {dict(removed_labels)}")

# ---------------------------------------------------------------------
# 4. Save audit report
# ---------------------------------------------------------------------

audit["total_source_rows"] = sum(
    item["source_rows"] for item in audit["splits"].values()
)

audit["total_removed_rows"] = sum(
    item["removed_rows"] for item in audit["splits"].values()
)

audit["total_retained_rows"] = sum(
    item["retained_rows"] for item in audit["splits"].values()
)

if (
    audit["total_source_rows"]
    != audit["total_removed_rows"] + audit["total_retained_rows"]
):
    raise RuntimeError("Overall row accounting failed")

with open(AUDIT_OUTPUT, "w", encoding="utf-8") as file:
    json.dump(audit, file, indent=4)

print("\n" + "=" * 75)
print("CONFLICT REMOVAL SUMMARY")
print("=" * 75)

print(f"Source rows:   {audit['total_source_rows']:,}")
print(f"Removed rows:  {audit['total_removed_rows']:,}")
print(f"Retained rows: {audit['total_retained_rows']:,}")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nAudit report:")
print(AUDIT_OUTPUT)

print("\nOriginal capture-level datasets were not modified.")
print("CONFLICT REMOVAL COMPLETED.")
