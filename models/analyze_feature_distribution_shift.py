from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "dataset" / "capture_level_cleaned"
OUTPUT_DIR = PROJECT_ROOT / "models"

TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"

OUTPUT_FILE = OUTPUT_DIR / "feature_distribution_shift.csv"

TARGET = "Label"
METADATA = ["SourceCaptureFile"]

CHUNK_SIZE = 50_000
SAMPLE_SIZE = 100_000
RANDOM_STATE = 42


def load_sample(path, capture_filter=None):
    chunks = []

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):
        if capture_filter is not None:
            chunk = chunk[
                chunk["SourceCaptureFile"] == capture_filter
            ]

        if not chunk.empty:
            chunks.append(chunk)

    if not chunks:
        raise ValueError(f"No records found in {path}")

    data = pd.concat(chunks, ignore_index=True)

    if len(data) > SAMPLE_SIZE:
        data = data.sample(
            n=SAMPLE_SIZE,
            random_state=RANDOM_STATE,
        )

    return data


def calculate_psi(reference, comparison, bins=10):
    reference = np.asarray(reference, dtype=float)
    comparison = np.asarray(comparison, dtype=float)

    quantiles = np.linspace(0, 1, bins + 1)
    breakpoints = np.unique(np.quantile(reference, quantiles))

    if len(breakpoints) < 3:
        return np.nan

    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    ref_counts = np.histogram(reference, bins=breakpoints)[0]
    comp_counts = np.histogram(comparison, bins=breakpoints)[0]

    ref_pct = np.maximum(ref_counts / len(reference), 0.0001)
    comp_pct = np.maximum(comp_counts / len(comparison), 0.0001)

    return float(
        np.sum(
            (comp_pct - ref_pct)
            * np.log(comp_pct / ref_pct)
        )
    )


def main():
    print("=" * 75)
    print("FEATURE DISTRIBUTION SHIFT INVESTIGATION")
    print("=" * 75)

    print("\nLoading training sample...")
    train = load_sample(TRAIN_FILE)

    validation_captures = pd.read_csv(
        VALIDATION_FILE,
        usecols=["SourceCaptureFile"],
    )["SourceCaptureFile"].unique()

    feature_columns = [
        col for col in train.columns
        if col not in [TARGET, *METADATA]
    ]

    print(f"Training sample: {len(train):,}")
    print(f"Numeric features: {len(feature_columns)}")

    results = []

    for capture in validation_captures:
        print(f"\nAnalyzing validation capture: {capture}")

        validation = load_sample(
            VALIDATION_FILE,
            capture_filter=capture,
        )

        for feature in feature_columns:
            reference = train[feature].to_numpy(dtype=float)
            comparison = validation[feature].to_numpy(dtype=float)

            ks = ks_2samp(reference, comparison)

            psi = calculate_psi(reference, comparison)

            results.append({
                "ValidationCapture": capture,
                "Feature": feature,
                "TrainMean": float(np.mean(reference)),
                "ValidationMean": float(np.mean(comparison)),
                "TrainMedian": float(np.median(reference)),
                "ValidationMedian": float(np.median(comparison)),
                "KSStatistic": float(ks.statistic),
                "KSPValue": float(ks.pvalue),
                "PSI": psi,
            })

    result_df = pd.DataFrame(results)

    result_df["PSISeverity"] = pd.cut(
        result_df["PSI"],
        bins=[-np.inf, 0.1, 0.25, np.inf],
        labels=["Low", "Moderate", "High"],
    )

    result_df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 75)
    print("TOP 20 FEATURES BY DISTRIBUTION SHIFT")
    print("=" * 75)

    for capture in validation_captures:
        subset = result_df[
            result_df["ValidationCapture"] == capture
        ].sort_values("PSI", ascending=False)

        print(f"\n{capture}")

        print(
            subset[
                [
                    "Feature",
                    "KSStatistic",
                    "PSI",
                    "PSISeverity",
                ]
            ].head(20).to_string(index=False)
        )

    print("\nSaved report:")
    print(OUTPUT_FILE)

    print("\nTest dataset used: NO")
    print("\nFEATURE DISTRIBUTION INVESTIGATION COMPLETED.")


if __name__ == "__main__":
    main()