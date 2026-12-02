from pathlib import Path
from collections import Counter
import json
import pandas as pd

ROOT = Path.cwd()
SOURCE_DIR = ROOT / "dataset" / "multiclass_capture_level"
OUTPUT_DIR = ROOT / "dataset" / "multiclass_capture_level_normalized"

CHUNK_SIZE = 100_000

LABEL_MAP = {
    "Web Attack \uFFFD Brute Force": "Web Attack Brute Force",
    "Web Attack \uFFFD Sql Injection": "Web Attack SQL Injection",
    "Web Attack \uFFFD XSS": "Web Attack XSS",
}

EXPECTED_ROWS = {
    "train": 1_502_864,
    "validation": 401_822,
    "test": 614_848,
}

def main():
    print("=" * 75)
    print("MULTICLASS LABEL NORMALIZATION")
    print("=" * 75)

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(SOURCE_DIR)

    if OUTPUT_DIR.exists():
        raise FileExistsError(OUTPUT_DIR)

    OUTPUT_DIR.mkdir()

    audit = {
        "label_mapping": LABEL_MAP,
        "splits": {},
    }

    for split in ["train", "validation", "test"]:
        print(f"\nPROCESSING {split.upper()}")

        source = SOURCE_DIR / f"{split}.csv"
        output = OUTPUT_DIR / f"{split}.csv"

        original_counts = Counter()
        normalized_counts = Counter()
        total = 0
        replacements = 0
        first_chunk = True

        for chunk in pd.read_csv(
            source,
            chunksize=CHUNK_SIZE,
            encoding="utf-8",
            low_memory=False,
        ):
            original_counts.update(
                chunk["Label"].value_counts().to_dict()
            )

            replacements += int(
                chunk["Label"].isin(LABEL_MAP).sum()
            )

            chunk["Label"] = chunk["Label"].replace(LABEL_MAP)

            if chunk["Label"].str.contains(
                "\uFFFD",
                regex=False,
                na=False,
            ).any():
                raise RuntimeError(
                    f"Replacement character remains in {split}"
                )

            normalized_counts.update(
                chunk["Label"].value_counts().to_dict()
            )

            chunk.to_csv(
                output,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False,
                encoding="utf-8",
            )

            total += len(chunk)
            first_chunk = False

        if total != EXPECTED_ROWS[split]:
            raise RuntimeError(
                f"{split}: expected {EXPECTED_ROWS[split]:,}, got {total:,}"
            )

        if sum(original_counts.values()) != sum(normalized_counts.values()):
            raise RuntimeError(f"{split}: label counts changed")

        audit["splits"][split] = {
            "rows": total,
            "replacements": replacements,
            "normalized_label_counts": dict(normalized_counts),
        }

        print(f"Rows: {total:,}")
        print(f"Normalized labels: {replacements:,}")

        for label, count in sorted(normalized_counts.items()):
            print(f"  {label}: {count:,}")

    with (OUTPUT_DIR / "label_normalization_audit.json").open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("LABEL NORMALIZATION COMPLETED")
    print("=" * 75)
    print(f"Output: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
