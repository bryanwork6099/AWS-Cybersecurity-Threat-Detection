from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "dataset" / "capture_level"

CHUNK_SIZE = 50_000
SPLITS = ["train", "validation", "test"]

print("=" * 75)
print("EXACT FEATURE VECTOR VERIFICATION")
print("=" * 75)

# ============================================================
# PASS 1: COLLECT HASHES AND FEATURE SCHEMA
# ============================================================

hash_sets = {}
feature_columns = None

for split in SPLITS:

    print(f"\nCollecting {split.upper()} hashes...")

    hashes_for_split = set()
    path = DATA_DIR / f"{split}.csv"

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):

        current_features = [
            col for col in chunk.columns
            if col not in ["Label", "SourceCaptureFile"]
        ]

        if feature_columns is None:
            feature_columns = current_features
        elif current_features != feature_columns:
            raise ValueError("Feature schema mismatch.")

        hashes = pd.util.hash_pandas_object(
            chunk[feature_columns],
            index=False,
        ).to_numpy(dtype=np.uint64)

        hashes_for_split.update(int(value) for value in hashes)

    hash_sets[split] = hashes_for_split

# ============================================================
# PASS 2: IDENTIFY SHARED HASHES
# ============================================================

pairs = [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test"),
]

shared_by_pair = {}

for first, second in pairs:
    shared_by_pair[(first, second)] = (
        hash_sets[first] & hash_sets[second]
    )

all_shared_hashes = set().union(*shared_by_pair.values())

print(f"\nTotal unique overlapping hashes: {len(all_shared_hashes):,}")

# ============================================================
# PASS 3: RETRIEVE EXACT FEATURE VECTORS
# ============================================================

records = {
    split: defaultdict(list)
    for split in SPLITS
}

for split in SPLITS:

    print(f"\nVerifying exact vectors in {split.upper()}...")

    path = DATA_DIR / f"{split}.csv"

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):

        hashes = pd.util.hash_pandas_object(
            chunk[feature_columns],
            index=False,
        ).to_numpy(dtype=np.uint64)

        labels = chunk["Label"].to_numpy()
        sources = chunk["SourceCaptureFile"].to_numpy()
        features = chunk[feature_columns].to_numpy(dtype=np.float64)

        for position, hash_value in enumerate(hashes):

            key = int(hash_value)

            if key not in all_shared_hashes:
                continue

            records[split][key].append({
                "label": int(labels[position]),
                "source": str(sources[position]),
                "features": features[position].copy(),
            })

# ============================================================
# PASS 4: VERIFY EXACT EQUALITY AND LABEL CONFLICTS
# ============================================================

report = []

exact_matches = 0
hash_collision_candidates = 0
conflicting_label_hashes = 0

for (first, second), shared_keys in shared_by_pair.items():

    for key in shared_keys:

        first_records = records[first][key]
        second_records = records[second][key]

        if not first_records or not second_records:
            raise RuntimeError(f"Could not retrieve hash {key}.")

        first_vector = first_records[0]["features"]
        second_vector = second_records[0]["features"]

        exact_equal = np.array_equal(first_vector, second_vector)

        if exact_equal:
            exact_matches += 1
        else:
            hash_collision_candidates += 1

        first_labels = sorted({
            item["label"] for item in first_records
        })

        second_labels = sorted({
            item["label"] for item in second_records
        })

        if set(first_labels).isdisjoint(second_labels):
            conflicting_label_hashes += 1

        report.append({
            "FirstSplit": first,
            "SecondSplit": second,
            "FeatureHash": str(key),
            "ExactFeatureEquality": exact_equal,
            "FirstLabels": ",".join(map(str, first_labels)),
            "SecondLabels": ",".join(map(str, second_labels)),
            "FirstCaptureFiles": ";".join(sorted({
                item["source"] for item in first_records
            })),
            "SecondCaptureFiles": ";".join(sorted({
                item["source"] for item in second_records
            })),
        })

# ============================================================
# PASS 5: REPORT
# ============================================================

report_df = pd.DataFrame(report)

report_file = DATA_DIR / "feature_overlap_verification.csv"
report_df.to_csv(report_file, index=False)

print("\n" + "=" * 75)
print("VERIFICATION RESULTS")
print("=" * 75)

print(f"Overlapping hash comparisons: {len(report_df):,}")
print(f"Exact matching feature vectors: {exact_matches:,}")
print(f"Hash collision candidates:     {hash_collision_candidates:,}")
print(f"Conflicting label hashes:      {conflicting_label_hashes:,}")

print("\nPAIRWISE RESULTS")

for (first, second), shared_keys in shared_by_pair.items():

    pair_df = report_df[
        (report_df["FirstSplit"] == first)
        & (report_df["SecondSplit"] == second)
    ]

    print(
        f"{first.upper()} vs {second.upper()}: "
        f"{len(pair_df):,} shared hashes, "
        f"{int(pair_df['ExactFeatureEquality'].sum()):,} exact matches"
    )

print(f"\nDetailed report: {report_file}")

if hash_collision_candidates:
    print("\nWARNING: Hash collision candidates require investigation.")
elif conflicting_label_hashes:
    print("\nWARNING: Exact feature vectors have conflicting labels.")
else:
    print("\nNo conflicting labels detected.")

print("\nEXACT FEATURE VERIFICATION COMPLETED.")
