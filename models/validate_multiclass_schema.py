import pandas as pd
import numpy as np
from pathlib import Path

base = Path("dataset/multiclass_capture_level_normalized")
expected = {
    "train.csv": 1502864,
    "validation.csv": 401822,
    "test.csv": 614848
}

for filename, expected_rows in expected.items():
    path = base / filename
    print("\n" + "=" * 75)
    print(f"VALIDATING: {filename}")
    print("=" * 75)

    df = pd.read_csv(path, nrows=1000, low_memory=False)
    print("Columns:", len(df.columns))
    print("Feature columns:", len([c for c in df.columns if c not in ["Label", "SourceCaptureFile"]]))
    print("Label column:", "Label" in df.columns)
    print("SourceCaptureFile column:", "SourceCaptureFile" in df.columns)
    print("Sample missing values:", int(df.isna().sum().sum()))
    print("Sample replacement characters:", int(df["Label"].str.contains("\uFFFD", regex=False, na=False).sum()))

    print("Expected full row count:", f"{expected_rows:,}")

print("\nSchema sample validation completed.")
