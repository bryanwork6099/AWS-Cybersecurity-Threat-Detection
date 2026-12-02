from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "dataset" / "capture_level_cleaned"
REPORT_FILE = PROJECT_ROOT / "models" / "feature_distribution_shift.csv"
OUTPUT_FILE = PROJECT_ROOT / "models" / "class_conditional_shift.csv"

TARGET = "Label"
METADATA = ["SourceCaptureFile"]

CHUNK_SIZE = 50_000
MAX_SAMPLE = 50_000
RANDOM_STATE = 42

CAPTURES = [
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
]


def load_class_sample(path, label, capture=None, features=None):
    chunks = []

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):
        if capture is not None:
            chunk = chunk[
                chunk["SourceCaptureFile"] == capture
            ]

        chunk = chunk[chunk[TARGET] == label]

        if not chunk.empty:
            chunks.append(chunk[features])

    if not chunks:
        return pd.DataFrame(columns=features)

    data = pd.concat(chunks, ignore_index=True)

    if len(data) > MAX_SAMPLE:
        data = data.sample(
            n=MAX_SAMPLE,
            random_state=RANDOM_STATE,
        )

    return data


def calculate_psi(reference, comparison, bins=10):
    reference = np.asarray(reference, dtype=float)
    comparison = np.asarray(comparison, dtype=float)

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))

    if len(edges) < 3:
        return np.nan

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = np.histogram(reference, bins=edges)[0]
    comp_counts = np.histogram(comparison, bins=edges)[0]

    ref_pct = np.maximum(ref_counts / len(reference), 0.0001)
    comp_pct = np.maximum(comp_counts / len(comparison), 0.0001)

    return float(
        np.sum((comp_pct - ref_pct) * np.log(comp_pct / ref_pct))
    )


def main():
    print("=" * 75)
    print("CLASS-CONDITIONAL DISTRIBUTION SHIFT")
    print("=" * 75)

    shift_report = pd.read_csv(REPORT_FILE)

    features = set()

    for capture in CAPTURES:
        selected = shift_report[
            shift_report["ValidationCapture"] == capture
        ].nlargest(20, "PSI")

        features.update(selected["Feature"].tolist())

    features = sorted(features)

    train_path = DATA_DIR / "train.csv"
    validation_path = DATA_DIR / "validation.csv"

    results = []

    for capture in CAPTURES:
        print(f"\nCapture: {capture}")

        for label, class_name in [(0, "BENIGN"), (1, "SUSPICIOUS")]:
            print(f"\nComparing {class_name} records...")

            train = load_class_sample(
                train_path,
                label,
                features=features,
            )

            validation = load_class_sample(
                validation_path,
                label,
                capture=capture,
                features=features,
            )

            print(
                f"Training sample: {len(train):,} | "
                f"Validation sample: {len(validation):,}"
            )

            if train.empty or validation.empty:
                print("WARNING: Insufficient records. Skipping.")
                continue

            for feature in features:
                reference = train[feature].to_numpy(dtype=float)
                comparison = validation[feature].to_numpy(dtype=float)

                ks = ks_2samp(reference, comparison)

                psi = calculate_psi(reference, comparison)

                results.append({
                    "Capture": capture,
                    "Class": class_name,
                    "Feature": feature,
                    "TrainCount": len(reference),
                    "ValidationCount": len(comparison),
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
    print("TOP 15 FEATURES BY CLASS-CONDITIONAL SHIFT")
    print("=" * 75)

    for capture in CAPTURES:
        for class_name in ["BENIGN", "SUSPICIOUS"]:
            subset = result_df[
                (result_df["Capture"] == capture)
                & (result_df["Class"] == class_name)
            ].sort_values("PSI", ascending=False)

            print(f"\n{capture} | {class_name}")

            print(
                subset[
                    [
                        "Feature",
                        "TrainMedian",
                        "ValidationMedian",
                        "KSStatistic",
                        "PSI",
                        "PSISeverity",
                    ]
                ].head(15).to_string(
                    index=False,
                    float_format=lambda value: f"{value:.6f}",
                )
            )

    print("\nSaved report:")
    print(OUTPUT_FILE)

    print("\nTest dataset used: NO")
    print("\nCLASS-CONDITIONAL SHIFT ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()
