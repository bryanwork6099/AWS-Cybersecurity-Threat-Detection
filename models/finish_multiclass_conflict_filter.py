from pathlib import Path
from collections import Counter
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

SOURCE_DIR = ROOT / "dataset" / "capture_level"
WORK_DIR = ROOT / "dataset" / "multiclass_capture_level_work"
STAGING_DIR = ROOT / "dataset" / "multiclass_capture_level_staging"
OUTPUT_DIR = ROOT / "dataset" / "multiclass_capture_level"

OVERLAP_REPORT = SOURCE_DIR / "feature_overlap_verification.csv"

CHUNK_SIZE = 50_000

EXPECTED_PRE_CONFLICT = {
    "train": 1_502_930,
    "validation": 402_435,
    "test": 615_433,
}

EXPECTED_FINAL = {
    "train": 1_502_864,
    "validation": 401_822,
    "test": 614_848,
}

def count_rows(path):
    return sum(
        len(chunk)
        for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE)
    )

def main():
    print("=" * 75)
    print("MULTICLASS DATASET - PHASE 2 RECOVERY")
    print("=" * 75)

    if not WORK_DIR.exists():
        raise FileNotFoundError(f"Missing intermediate directory: {WORK_DIR}")

    if OUTPUT_DIR.exists() or STAGING_DIR.exists():
        raise FileExistsError(
            "Final or staging directory already exists. "
            "Inspect it before proceeding."
        )

    if not OVERLAP_REPORT.exists():
        raise FileNotFoundError(OVERLAP_REPORT)

    for split in ["train", "validation", "test"]:
        path = WORK_DIR / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing intermediate file: {path}")

    report = pd.read_csv(
        OVERLAP_REPORT,
        dtype={"FeatureHash": "string"},
    )

    if not report["ExactFeatureEquality"].astype(str).str.lower().eq("true").all():
        raise RuntimeError("Overlap report contains non-exact matches.")

    if report["FeatureHash"].isna().any():
        raise RuntimeError("Overlap report contains missing hashes.")

    conflicting_hashes = set(
        report["FeatureHash"].astype(str)
    )

    if len(conflicting_hashes) != 632:
        raise RuntimeError(
            f"Expected 632 unique conflict hashes, "
            f"found {len(conflicting_hashes)}."
        )

    print(f"\nVerified conflict hashes: {len(conflicting_hashes):,}")

    STAGING_DIR.mkdir()

    audit = {
        "method": "Remove all occurrences of verified cross-partition conflicting feature vectors",
        "conflicting_unique_feature_hashes": len(conflicting_hashes),
        "splits": {},
    }

    for split in ["train", "validation", "test"]:
        print(f"\nPROCESSING {split.upper()}")

        source_file = WORK_DIR / f"{split}.csv"
        output_file = STAGING_DIR / f"{split}.csv"

        source_rows = 0
        removed_rows = 0
        retained_rows = 0
        label_counts = Counter()
        first_chunk = True

        for chunk in pd.read_csv(
            source_file,
            chunksize=CHUNK_SIZE,
        ):
            required = {
                "Label",
                "OriginalLabel",
                "SourceCaptureFile",
            }

            missing = required - set(chunk.columns)
            if missing:
                raise RuntimeError(
                    f"{split}: missing required columns: {sorted(missing)}"
                )

            feature_columns = [
                col for col in chunk.columns
                if col not in [
                    "Label",
                    "OriginalLabel",
                    "SourceCaptureFile",
                ]
            ]

            hashes = pd.util.hash_pandas_object(
                chunk[feature_columns],
                index=False,
            ).to_numpy(dtype=np.uint64)

            hash_strings = pd.Series(
                [str(int(value)) for value in hashes],
                index=chunk.index,
            )

            remove_mask = hash_strings.isin(conflicting_hashes)

            removed = chunk.loc[remove_mask]
            kept = chunk.loc[~remove_mask].copy()

            source_rows += len(chunk)
            removed_rows += len(removed)

            label_counts.update(
                kept["OriginalLabel"].value_counts().to_dict()
            )

            # Discard the intermediate binary label.
            # Keep the original multiclass label.
            kept = kept.drop(columns=["Label"])

            kept = kept.rename(
                columns={"OriginalLabel": "Label"}
            )

            retained_rows += len(kept)

            kept.to_csv(
                output_file,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False,
            )

            first_chunk = False

        if source_rows != EXPECTED_PRE_CONFLICT[split]:
            raise RuntimeError(
                f"{split}: expected {EXPECTED_PRE_CONFLICT[split]:,} "
                f"source rows, got {source_rows:,}."
            )

        if source_rows != removed_rows + retained_rows:
            raise RuntimeError(f"{split}: row accounting failed.")

        if retained_rows != EXPECTED_FINAL[split]:
            raise RuntimeError(
                f"{split}: expected {EXPECTED_FINAL[split]:,} final rows, "
                f"got {retained_rows:,}. Staging output preserved for inspection."
            )

        audit["splits"][split] = {
            "source_rows": source_rows,
            "removed_conflict_rows": removed_rows,
            "retained_rows": retained_rows,
            "original_label_distribution": {
                str(k): int(v)
                for k, v in label_counts.items()
            },
        }

        print(f"Source rows:       {source_rows:,}")
        print(f"Removed conflicts: {removed_rows:,}")
        print(f"Retained rows:     {retained_rows:,}")
        print("Original labels:")
        for label, count in sorted(label_counts.items()):
            print(f"  {label}: {count:,}")

    audit_path = STAGING_DIR / "multiclass_dataset_audit.json"

    with audit_path.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    # Publish only after all three partitions pass validation.
    STAGING_DIR.rename(OUTPUT_DIR)

    print("\n" + "=" * 75)
    print("MULTICLASS DATASET RECONSTRUCTION COMPLETED")
    print("=" * 75)
    print(f"Final directory: {OUTPUT_DIR}")

    for split in ["train", "validation", "test"]:
        print(
            f"{split.upper():<12} "
            f"{audit['splits'][split]['retained_rows']:,}"
        )

if __name__ == "__main__":
    main()
