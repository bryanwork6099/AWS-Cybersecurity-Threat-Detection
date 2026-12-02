import pandas as pd
from pathlib import Path

SOURCE = Path(
    "dataset/multiclass_capture_level_normalized/train.csv"
)

OUTPUT = Path(
    "dataset/multiclass_capture_level_normalized/"
    "benign_capture_diagnostic_full.csv"
)

SAMPLES_PER_CAPTURE = 30000
CHUNK_SIZE = 50000
RANDOM_STATE = 42

print("=" * 85)
print("PREPARING FULL-FEATURE BENIGN CAPTURE DATASET")
print("=" * 85)

samples = {}
feature_columns = None
processed = 0

for chunk_number, chunk in enumerate(
    pd.read_csv(SOURCE, chunksize=CHUNK_SIZE, low_memory=False),
    start=1
):
    chunk.columns = chunk.columns.str.strip()

    if feature_columns is None:
        feature_columns = [
            c for c in chunk.columns
            if c not in ["Label", "SourceCaptureFile"]
        ]

        if len(feature_columns) != 78:
            raise ValueError(
                f"Expected 78 features, found {len(feature_columns)}"
            )

        print("Verified feature count:", len(feature_columns))

    benign = chunk[chunk["Label"].astype(str).str.strip() == "BENIGN"]

    for capture, group in benign.groupby("SourceCaptureFile"):
        selected_columns = feature_columns + ["SourceCaptureFile"]

        group = group[selected_columns]

        if capture not in samples:
            samples[capture] = group.copy()
        else:
            samples[capture] = pd.concat(
                [samples[capture], group],
                ignore_index=True
            )

        if len(samples[capture]) > SAMPLES_PER_CAPTURE:
            samples[capture] = samples[capture].sample(
                n=SAMPLES_PER_CAPTURE,
                random_state=RANDOM_STATE + chunk_number
            )

    processed += len(chunk)
    print(f"Processed chunk {chunk_number} | rows read: {processed:,}")

result = pd.concat(
    list(samples.values()),
    ignore_index=True
)

result = result.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

if len(result.columns) != 79:
    raise ValueError(
        f"Expected 79 output columns, got {len(result.columns)}"
    )

if result.isna().any().any():
    raise ValueError("Missing values detected in diagnostic dataset")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT, index=False)

print("\n" + "=" * 85)
print("FULL-FEATURE DATASET CREATED")
print("=" * 85)

print("Output:", OUTPUT)
print("Total records:", f"{len(result):,}")
print("Feature count:", len(feature_columns))
print("Total columns:", len(result.columns))

print("\nCapture distribution:")
print(result["SourceCaptureFile"].value_counts().to_string())

print("\nSaved successfully.")
