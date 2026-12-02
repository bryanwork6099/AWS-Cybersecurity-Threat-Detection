from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "dataset" / "capture_level_cleaned"
REPORT_FILE = PROJECT_ROOT / "models" / "feature_distribution_shift.csv"
OUTPUT_FILE = PROJECT_ROOT / "models" / "class_conditional_feature_analysis.csv"

TARGET = "Label"
METADATA = ["SourceCaptureFile"]

CHUNK_SIZE = 50_000
MAX_PER_CLASS = 50_000
RANDOM_STATE = 42

VALIDATION_CAPTURES = [
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
]


def load_class_samples(path, capture_filter=None):
    """Load bounded, reproducible samples while retaining rare positives."""

    samples = {0: [], 1: []}
    counts = {0: 0, 1: 0}

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):
        if capture_filter is not None:
            chunk = chunk[
                chunk["SourceCaptureFile"] == capture_filter
            ]

        if chunk.empty:
            continue

        for label in (0, 1):
            subset = chunk[chunk[TARGET] == label]

            if subset.empty:
                continue

            counts[label] += len(subset)
            samples[label].append(subset)

    result = {}

    for label in (0, 1):
        if not samples[label]:
            result[label] = pd.DataFrame()
            continue

        combined = pd.concat(samples[label], ignore_index=True)

        if len(combined) > MAX_PER_CLASS:
            combined = combined.sample(
                n=MAX_PER_CLASS,
                random_state=RANDOM_STATE,
            )

        result[label] = combined

    return result, counts


def main():
    print("=" * 75)
    print("CLASS-CONDITIONAL FEATURE ANALYSIS")
    print("=" * 75)

    if not REPORT_FILE.exists():
        raise FileNotFoundError(REPORT_FILE)

    shift_report = pd.read_csv(REPORT_FILE)

    # Use the union of the previously identified top 20 shifted features.
    selected_features = set()

    for capture in VALIDATION_CAPTURES:
        subset = shift_report[
            shift_report["ValidationCapture"] == capture
        ].nlargest(20, "PSI")

        selected_features.update(subset["Feature"].tolist())

    selected_features = sorted(selected_features)

    print(f"\nSelected features: {len(selected_features)}")

    results = []

    datasets = [
        ("TRAIN", DATA_DIR / "train.csv", None),
        ("VALIDATION", DATA_DIR / "validation.csv",
         VALIDATION_CAPTURES[0]),
        ("VALIDATION", DATA_DIR / "validation.csv",
         VALIDATION_CAPTURES[1]),
    ]

    for split, path, capture in datasets:
        name = capture if capture else "ALL_TRAINING_CAPTURES"

        print(f"\nProcessing: {name}")

        samples, total_counts = load_class_samples(path, capture)

        benign = samples[0]
        suspicious = samples[1]

        print(
            f"Records available: benign={total_counts[0]:,}, "
            f"suspicious={total_counts[1]:,}"
        )

        print(
            f"Records sampled: benign={len(benign):,}, "
            f"suspicious={len(suspicious):,}"
        )

        if benign.empty or suspicious.empty:
            print("WARNING: Both classes are required. Skipping.")
            continue

        for feature in selected_features:
            benign_values = benign[feature].to_numpy(dtype=float)
            suspicious_values = suspicious[feature].to_numpy(dtype=float)

            ks = ks_2samp(
                benign_values,
                suspicious_values,
            )

            benign_median = float(np.median(benign_values))
            suspicious_median = float(np.median(suspicious_values))

            results.append({
                "Split": split,
                "Capture": name,
                "Feature": feature,
                "BenignCount": len(benign_values),
                "SuspiciousCount": len(suspicious_values),
                "BenignMean": float(np.mean(benign_values)),
                "SuspiciousMean": float(np.mean(suspicious_values)),
                "BenignMedian": benign_median,
                "SuspiciousMedian": suspicious_median,
                "BenignP95": float(np.percentile(benign_values, 95)),
                "SuspiciousP95": float(np.percentile(suspicious_values, 95)),
                "KSStatistic": float(ks.statistic),
                "KSPValue": float(ks.pvalue),
            })

    result_df = pd.DataFrame(results)

    result_df["KSInterpretation"] = pd.cut(
        result_df["KSStatistic"],
        bins=[-np.inf, 0.1, 0.3, np.inf],
        labels=["Low", "Moderate", "High"],
    )

    result_df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 75)
    print("TOP 15 FEATURES BY CLASS SEPARATION")
    print("=" * 75)

    for capture in result_df["Capture"].unique():
        subset = result_df[
            result_df["Capture"] == capture
        ].sort_values("KSStatistic", ascending=False)

        print(f"\n{capture}")

        print(
            subset[
                [
                    "Feature",
                    "BenignMedian",
                    "SuspiciousMedian",
                    "KSStatistic",
                    "KSInterpretation",
                ]
            ].head(15).to_string(
                index=False,
                float_format=lambda value: f"{value:.6f}",
            )
        )

    print("\nSaved report:")
    print(OUTPUT_FILE)

    print("\nTest dataset used: NO")
    print("\nCLASS-CONDITIONAL ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()
