from pathlib import Path
from collections import defaultdict

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "dataset" / "capture_level"

CHUNK_SIZE = 50_000

SPLITS = ["train", "validation", "test"]

# Map feature hash to label counts for each partition.
feature_maps = {}

print("=" * 75)
print("CROSS-PARTITION FEATURE OVERLAP INVESTIGATION")
print("=" * 75)

for split in SPLITS:

    print(f"\nLoading {split.upper()} feature hashes...")

    path = DATA_DIR / f"{split}.csv"
    feature_map = defaultdict(lambda: {0: 0, 1: 0})

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):

        feature_columns = [
            col for col in chunk.columns
            if col not in ["Label", "SourceCaptureFile"]
        ]

        hashes = pd.util.hash_pandas_object(
            chunk[feature_columns],
            index=False,
        ).to_numpy(dtype="uint64")

        labels = chunk["Label"].to_numpy()

        for hash_value, label in zip(hashes, labels):
            feature_map[int(hash_value)][int(label)] += 1

    feature_maps[split] = feature_map

    print(f"Unique feature hashes: {len(feature_map):,}")

# ============================================================
# PAIRWISE OVERLAP ANALYSIS
# ============================================================

pairs = [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test"),
]

print("\n" + "=" * 75)
print("PAIRWISE OVERLAP DETAILS")
print("=" * 75)

for first, second in pairs:

    first_map = feature_maps[first]
    second_map = feature_maps[second]

    shared = set(first_map) & set(second_map)

    same_label = 0
    conflicting_label = 0
    normal_normal = 0
    suspicious_suspicious = 0
    normal_suspicious = 0
    suspicious_normal = 0

    for key in shared:

        first_labels = first_map[key]
        second_labels = second_map[key]

        first_label_set = {
            label for label, count in first_labels.items()
            if count > 0
        }

        second_label_set = {
            label for label, count in second_labels.items()
            if count > 0
        }

        if first_label_set == second_label_set:
            same_label += 1
        else:
            conflicting_label += 1

        if first_labels[0] and second_labels[0]:
            normal_normal += 1

        if first_labels[1] and second_labels[1]:
            suspicious_suspicious += 1

        if first_labels[0] and second_labels[1]:
            normal_suspicious += 1

        if first_labels[1] and second_labels[0]:
            suspicious_normal += 1

    print(f"\n{first.upper()} vs {second.upper()}")
    print("-" * 60)
    print(f"Shared feature hashes:       {len(shared):,}")
    print(f"Same label sets:             {same_label:,}")
    print(f"Conflicting label sets:      {conflicting_label:,}")
    print(f"Normal in both:              {normal_normal:,}")
    print(f"Suspicious in both:          {suspicious_suspicious:,}")
    print(f"Normal -> Suspicious:        {normal_suspicious:,}")
    print(f"Suspicious -> Normal:        {suspicious_normal:,}")

print("\nOVERLAP INVESTIGATION COMPLETED.")
