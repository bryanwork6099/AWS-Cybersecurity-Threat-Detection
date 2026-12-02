import pandas as pd
from pathlib import Path

path = Path("dataset/multiclass_capture_level_normalized/train.csv")
chunk_size = 50000

class_counts = {}

for chunk in pd.read_csv(
    path,
    usecols=["Label"],
    chunksize=chunk_size
):
    counts = chunk["Label"].value_counts()
    for label, count in counts.items():
        class_counts[label] = class_counts.get(label, 0) + int(count)

total = sum(class_counts.values())

print("=" * 80)
print("TRAINING CLASS IMBALANCE AUDIT")
print("=" * 80)

print(f"\nTotal training records: {total:,}")
print(f"Number of classes: {len(class_counts)}")

print("\nCLASS DISTRIBUTION")
print("-" * 80)
print(f"{'Class':30} {'Records':>12} {'Percentage':>14} {'Imbalance Ratio':>18}")

majority = max(class_counts.values())

for label, count in sorted(
    class_counts.items(),
    key=lambda item: item[1],
    reverse=True
):
    percentage = count / total * 100
    ratio = majority / count

    print(
        f"{label:30} "
        f"{count:>12,} "
        f"{percentage:>13.4f}% "
        f"{ratio:>17.1f}:1"
    )

print("\n" + "=" * 80)
print("CLASS IMBALANCE AUDIT COMPLETED")
print("=" * 80)
