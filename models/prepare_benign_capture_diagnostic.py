import pandas as pd
from pathlib import Path

SOURCE = Path("dataset/multiclass_capture_level_normalized/train.csv")
OUTPUT = Path("dataset/multiclass_capture_level_normalized/benign_capture_diagnostic.csv")

FEATURES = [
    "Bwd Packet Length Std",
    "Average Packet Size",
    "Bwd Header Length",
    "Avg Bwd Segment Size",
    "Max Packet Length",
    "Packet Length Std"
]

CHUNK_SIZE = 50000
SAMPLES_PER_CAPTURE = 30000
RANDOM_STATE = 42

samples = []

print("=" * 80)
print("BENIGN CAPTURE IDENTIFICATION DATASET")
print("=" * 80)

for chunk_number, chunk in enumerate(
    pd.read_csv(
        SOURCE,
        usecols=["Label", "SourceCaptureFile"] + FEATURES,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )
):

    benign = chunk[chunk["Label"] == "BENIGN"]

    for capture, group in benign.groupby("SourceCaptureFile"):

        samples.append(
            group.sample(
                n=min(len(group), SAMPLES_PER_CAPTURE),
                random_state=RANDOM_STATE + chunk_number
            )
        )

    print(f"Processed chunk {chunk_number + 1}")

sample_df = pd.concat(samples, ignore_index=True)

sample_df.to_csv(OUTPUT, index=False)

print("\nDataset created:", OUTPUT)
print("Total records:", f"{len(sample_df):,}")

print("\nCapture distribution:")
print(sample_df["SourceCaptureFile"].value_counts().to_string())

print("\nSaved successfully.")
