import pandas as pd
from pathlib import Path

path = Path("dataset/multiclass_capture_level_normalized/train.csv")

counts = {}

for chunk in pd.read_csv(
    path,
    usecols=["Label", "SourceCaptureFile"],
    chunksize=50000
):
    grouped = chunk.groupby(
        ["SourceCaptureFile", "Label"]
    ).size()

    for (capture, label), count in grouped.items():
        counts[(capture, label)] = (
            counts.get((capture, label), 0) + int(count)
        )

result = pd.Series(counts).unstack(fill_value=0)

print("=" * 100)
print("ATTACK FAMILY DISTRIBUTION BY TRAINING CAPTURE")
print("=" * 100)

print(result.to_string())

print("\n" + "=" * 100)
print("CAPTURE TOTALS")
print("=" * 100)

print(result.sum(axis=1).to_string())

print("\n" + "=" * 100)
print("CLASS TOTALS")
print("=" * 100)

print(result.sum(axis=0).to_string())
