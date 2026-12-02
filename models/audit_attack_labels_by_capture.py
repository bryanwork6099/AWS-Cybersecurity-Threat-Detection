from pathlib import Path
from collections import Counter

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"

CHUNK_SIZE = 100_000

print("=" * 85)
print("ATTACK LABEL DISTRIBUTION BY ORIGINAL CAPTURE FILE")
print("=" * 85)

for csv_file in sorted(RAW_DIR.glob("*.csv")):
    counts = Counter()

    for chunk in pd.read_csv(csv_file, chunksize=CHUNK_SIZE):
        chunk.columns = chunk.columns.str.strip()

        labels = chunk["Label"].astype(str).str.strip()
        counts.update(labels.value_counts().to_dict())

    print(f"\nFILE: {csv_file.name}")
    print("-" * 85)

    for label, count in sorted(
        counts.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{label:<40} {count:>12,}")

print("\nATTACK LABEL AUDIT COMPLETED.")
