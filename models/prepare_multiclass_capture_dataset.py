from pathlib import Path
from collections import Counter
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "dataset" / "raw"
SOURCE_DIR = ROOT / "dataset" / "capture_level"
OVERLAP_REPORT = SOURCE_DIR / "feature_overlap_verification.csv"

WORK_DIR = ROOT / "dataset" / "multiclass_capture_level_work"
OUTPUT_DIR = ROOT / "dataset" / "multiclass_capture_level"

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


def main():
    print("=" * 75)
    print("MULTICLASS CAPTURE-LEVEL DATASET RECONSTRUCTION")
    print("=" * 75)

    if WORK_DIR.exists() or OUTPUT_DIR.exists():
        raise FileExistsError(
            "Multiclass output directory already exists. "
            "Inspect or rename it before running this script."
        )

    if not OVERLAP_REPORT.exists():
        raise FileNotFoundError(OVERLAP_REPORT)

    WORK_DIR.mkdir(parents=True)
    OUTPUT_DIR.mkdir(parents=True)

    raw_files = sorted(RAW_DIR.glob("*.csv"))

    if {f.name for f in raw_files} != set(CAPTURE_SPLITS):
        raise RuntimeError("Raw capture file assignment mismatch.")

    seen_hashes = set()
    feature_columns = None
    schema_reference = None

    stats = {
        split: Counter()
        for split in ["train", "validation", "test"]
    }

    # ---------------------------------------------------------
    # PHASE 1: Reproduce original global deduplication exactly
    # while preserving the original attack-family label.
    # ---------------------------------------------------------

    print("\nPHASE 1: RECONSTRUCTING ORIGINAL LABELS")

    for file_path in raw_files:
        filename = file_path.name
        split = CAPTURE_SPLITS[filename]

        output_file = WORK_DIR / f"{split}.csv"

        print(f"\nProcessing: {filename}")
        print(f"Partition: {split.upper()}")

        file_stats = Counter()

        for chunk in pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE,
            encoding="utf-8-sig",
            low_memory=False,
        ):
            chunk.columns = chunk.columns.str.strip()

            if "Label" not in chunk.columns:
                raise RuntimeError(f"Missing Label in {filename}")

            current_features = [
                col for col in chunk.columns
                if col != "Label"
            ]

            if feature_columns is None:
                feature_columns = current_features
                schema_reference = chunk.columns.tolist()
            elif chunk.columns.tolist() != schema_reference:
                raise RuntimeError(f"Schema mismatch: {filename}")

            original_labels = (
                chunk["Label"].astype("string").str.strip()
            )

            valid_labels = (
                original_labels.notna()
                & original_labels.ne("")
            )

            chunk = chunk.loc[valid_labels].copy()
            original_labels = original_labels.loc[valid_labels]

            for column in feature_columns:
                chunk[column] = pd.to_numeric(
                    chunk[column],
                    errors="coerce",
                )

            chunk[feature_columns] = chunk[
                feature_columns
            ].replace([np.inf, -np.inf], np.nan)

            valid_rows = chunk[feature_columns].notna().all(axis=1)

            chunk = chunk.loc[valid_rows].copy()
            original_labels = original_labels.loc[valid_rows]

            # Reproduce the original binary label used for deduplication.
            binary_labels = (
                original_labels.ne("BENIGN").astype("int8")
            )

            hash_frame = chunk[feature_columns].copy()
            hash_frame["Label"] = binary_labels

            hashes = pd.util.hash_pandas_object(
                hash_frame,
                index=False,
            ).to_numpy(dtype=np.uint64)

            keep_positions = []

            for position, hash_value in enumerate(hashes):
                key = int(hash_value)

                if key in seen_hashes:
                    file_stats["duplicates_removed"] += 1
                    continue

                seen_hashes.add(key)
                keep_positions.append(position)

            if not keep_positions:
                continue

            retained = chunk.iloc[keep_positions].copy()

            retained["OriginalLabel"] = (
                original_labels.iloc[keep_positions].to_numpy()
            )

            retained["SourceCaptureFile"] = filename

            retained.to_csv(
                output_file,
                mode="a",
                header=not output_file.exists(),
                index=False,
            )

            file_stats["retained"] += len(retained)

        stats[split].update(file_stats)

        print(
            f"Retained: {file_stats['retained']:,} | "
            f"Duplicates removed: "
            f"{file_stats['duplicates_removed']:,}"
        )

    print("\nPRE-CONFLICT PARTITION COUNTS")

    for split in ["train", "validation", "test"]:
        file_path = WORK_DIR / f"{split}.csv"

        if not file_path.exists():
            raise RuntimeError(f"Missing intermediate file: {file_path}")

        count = sum(
            len(chunk)
            for chunk in pd.read_csv(
                file_path,
                usecols=["OriginalLabel"],
                chunksize=CHUNK_SIZE,
            )
        )

        print(f"{split.upper():<12} {count:,}")

        if count != EXPECTED_PRE_CONFLICT[split]:
            raise RuntimeError(
                f"{split}: expected "
                f"{EXPECTED_PRE_CONFLICT[split]:,}, got {count:,}. "
                "Stopping before conflict removal."
            )

    # ---------------------------------------------------------
    # PHASE 2: Remove the same verified conflicting feature
    # vectors, hashing CSV-loaded features as in the old script.
    # ---------------------------------------------------------

    print("\nPHASE 2: REMOVING VERIFIED CONFLICTING VECTORS")

    report = pd.read_csv(
        OVERLAP_REPORT,
        dtype={"FeatureHash": "string"},
    )

    if not report["ExactFeatureEquality"].astype(str).str.lower().eq("true").all():
        raise RuntimeError("Overlap report contains non-exact matches.")

    conflicting_hashes = set(
        report["FeatureHash"].dropna().astype(str)
    )

    if len(conflicting_hashes) != 632:
        raise RuntimeError(
            f"Expected 632 conflicting hashes, "
            f"found {len(conflicting_hashes)}."
        )

    final_stats = {}

    for split in ["train", "validation", "test"]:
        print(f"\nFiltering {split.upper()}...")

        source_file = WORK_DIR / f"{split}.csv"
        output_file = OUTPUT_DIR / f"{split}.csv"

        total = 0
        removed = 0
        retained_count = 0
        label_counts = Counter()

        first_chunk = True

        for chunk in pd.read_csv(
            source_file,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ):
            features = [
                col for col in chunk.columns
                if col not in [
		    "Label",
                    "OriginalLabel",
                    "SourceCaptureFile",
                ]
            ]

            # Use only the original numeric features for overlap hashing.
            hashes = pd.util.hash_pandas_object(
                chunk[features],
                index=False,
            ).to_numpy(dtype=np.uint64)

            hash_strings = pd.Series(
                [str(int(value)) for value in hashes],
                index=chunk.index,
            )

            remove_mask = hash_strings.isin(conflicting_hashes)

            removed_chunk = chunk.loc[remove_mask]
            kept_chunk = chunk.loc[~remove_mask].copy()

            total += len(chunk)
            removed += len(removed_chunk)
            retained_count += len(kept_chunk)

            label_counts.update(
                kept_chunk["OriginalLabel"].value_counts().to_dict()
            )

	    kept_chunk = kept_chunk.drop(columns=["Label"])

            kept_chunk = kept_chunk.rename(
                columns={"OriginalLabel": "Label"}
            )

            kept_chunk.to_csv(
                output_file,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False,
            )

            first_chunk = False

        if total != removed + retained_count:
            raise RuntimeError(f"{split}: row accounting failed.")

        if retained_count != EXPECTED_FINAL[split]:
            raise RuntimeError(
                f"{split}: expected final "
                f"{EXPECTED_FINAL[split]:,}, got {retained_count:,}. "
                "Inspect hash consistency before proceeding."
            )

        final_stats[split] = {
            "source_rows": total,
            "removed_conflicts": removed,
            "retained_rows": retained_count,
            "original_label_distribution": {
                str(k): int(v)
                for k, v in label_counts.items()
            },
        }

        print(f"Source rows: {total:,}")
        print(f"Conflicting rows removed: {removed:,}")
        print(f"Final rows: {retained_count:,}")

    # ---------------------------------------------------------
    # PHASE 3: Save audit
    # ---------------------------------------------------------

    audit = {
        "method": "Reconstructed original CIC-IDS2017 labels",
        "deduplication": "Original alphabetical order, features plus binary label",
        "conflicting_hashes_removed": len(conflicting_hashes),
        "splits": final_stats,
        "test_used_for_training": False,
        "test_used_for_model_selection": False,
    }

    audit_file = OUTPUT_DIR / "multiclass_dataset_audit.json"

    with open(audit_file, "w", encoding="utf-8") as file:
        json.dump(audit, file, indent=4)

    print("\n" + "=" * 75)
    print("MULTICLASS DATASET RECONSTRUCTION COMPLETED")
    print("=" * 75)

    for split in ["train", "validation", "test"]:
        print(
            f"{split.upper():<12} "
            f"{final_stats[split]['retained_rows']:,}"
        )

    print("\nOriginal binary datasets were not modified.")
    print("Original attack-family labels have been preserved.")
    print("Test data used for training: NO")
    print("Test data used for model selection: NO")
    print("Audit:", audit_file)


if __name__ == "__main__":
    main()
