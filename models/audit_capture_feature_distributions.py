import pandas as pd
from pathlib import Path

PATH = Path("dataset/multiclass_capture_level_normalized/train.csv")
OUTPUT = Path("dataset/multiclass_capture_level_normalized")

FEATURES = [
    "Bwd Packet Length Std",
    "Average Packet Size",
    "Bwd Header Length",
    "Avg Bwd Segment Size",
    "Max Packet Length",
    "Packet Length Std"
]

CHUNK_SIZE = 50000
SAMPLES_PER_GROUP_PER_CHUNK = 500

samples = []

print("=" * 85)
print("CAPTURE AND ATTACK FEATURE DISTRIBUTION AUDIT")
print("=" * 85)

for chunk_number, chunk in enumerate(
    pd.read_csv(
        PATH,
        usecols=["Label", "SourceCaptureFile"] + FEATURES,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )
):

    sampled_groups = []

    for _, group in chunk.groupby(
        ["SourceCaptureFile", "Label"],
        sort=False
    ):
        sampled_groups.append(
            group.sample(
                n=min(len(group), SAMPLES_PER_GROUP_PER_CHUNK),
                random_state=42 + chunk_number
            )
        )

    if sampled_groups:
        sampled = pd.concat(sampled_groups, ignore_index=True)
        samples.append(sampled)

    print(
        f"Processed chunk {chunk_number + 1}: "
        f"{len(chunk):,} rows; "
        f"{sum(len(g) for g in sampled_groups):,} sampled rows"
    )

sample_df = pd.concat(samples, ignore_index=True)

print("\nTotal sampled records:", f"{len(sample_df):,}")
print("Grouping columns present:",
      {"Label", "SourceCaptureFile"}.issubset(sample_df.columns))

summary_frames = []

for feature in FEATURES:

    print("\n" + "=" * 85)
    print("FEATURE:", feature)
    print("=" * 85)

    summary = sample_df.groupby(
        ["SourceCaptureFile", "Label"]
    )[feature].agg(
        ["count", "mean", "std", "min", "median", "max"]
    )

    print(summary.to_string())

    temp = summary.reset_index()
    temp.insert(2, "Feature", feature)
    summary_frames.append(temp)

final_summary = pd.concat(summary_frames, ignore_index=True)

output_path = OUTPUT / "capture_feature_distribution_audit.csv"
final_summary.to_csv(output_path, index=False)

print("\n" + "=" * 85)
print("FEATURE DISTRIBUTION AUDIT COMPLETED")
print("Summary saved to:", output_path)
print("=" * 85)
