from pathlib import Path
from collections import Counter

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"

CHUNK_SIZE = 100_000
results = []

print("=" * 75)
print("CIC-IDS2017 CAPTURE FILE DISTRIBUTION AUDIT")
print("=" * 75)

for csv_file in sorted(RAW_DIR.glob("*.csv")):
    counts = Counter()
    total = 0

    print(f"\nInspecting: {csv_file.name}")

    for chunk in pd.read_csv(csv_file, chunksize=CHUNK_SIZE):
        chunk.columns = chunk.columns.str.strip()

        if "Label" not in chunk.columns:
            raise ValueError(f"Label column missing: {csv_file.name}")

        labels = chunk["Label"].astype(str).str.strip()
        counts.update(labels.value_counts().to_dict())
        total += len(chunk)

    benign = counts.get("BENIGN", 0)
    suspicious = total - benign

    results.append({
        "CaptureFile": csv_file.name,
        "Total": total,
        "Normal": benign,
        "Suspicious": suspicious,
        "NormalPct": round(benign / total * 100, 2),
        "SuspiciousPct": round(suspicious / total * 100, 2),
        "AttackTypes": sum(1 for label in counts if label != "BENIGN"),
    })

report = pd.DataFrame(results)

print("\n" + "=" * 75)
print("CAPTURE FILE SUMMARY")
print("=" * 75)

print(report.to_string(index=False))

print("\nTOTAL RECORDS:", f"{report['Total'].sum():,}")
print("TOTAL NORMAL:", f"{report['Normal'].sum():,}")
print("TOTAL SUSPICIOUS:", f"{report['Suspicious'].sum():,}")

print("\nCAPTURE DISTRIBUTION AUDIT COMPLETED.")
