from pathlib import Path

import pandas as pd
import numpy as np
import xgboost as xgb

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "capture_level_cleaned"
    / "validation.csv"
)

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "xgboost_capture_level_model.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "models"
    / "capture_level_per_capture_analysis.csv"
)

TARGET = "Label"
METADATA = ["SourceCaptureFile"]

# Candidate threshold from the validation-only analysis.
THRESHOLD = 0.10427508503198624


def main():
    print("=" * 75)
    print("CAPTURE-LEVEL VALIDATION PERFORMANCE BY SOURCE CAPTURE")
    print("=" * 75)

    df = pd.read_csv(DATA_FILE)

    if "SourceCaptureFile" not in df.columns:
        raise ValueError("SourceCaptureFile column is missing.")

    feature_columns = [
        col for col in df.columns
        if col not in [TARGET, *METADATA]
    ]

    model = xgb.XGBClassifier()
    model.load_model(str(MODEL_FILE))

    X = df[feature_columns]
    y = df[TARGET].to_numpy()

    print("\nGenerating predictions...")
    probabilities = model.predict_proba(X)[:, 1]

    df["Probability"] = probabilities
    df["Prediction"] = (probabilities >= THRESHOLD).astype(int)

    print(f"Candidate threshold: {THRESHOLD:.8f}")

    results = []

    for capture, group in df.groupby("SourceCaptureFile"):
        actual = group[TARGET].to_numpy()
        predicted = group["Prediction"].to_numpy()
        scores = group["Probability"].to_numpy()

        tn, fp, fn, tp = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1],
        ).ravel()

        result = {
            "CaptureFile": capture,
            "Records": len(group),
            "Benign": int((actual == 0).sum()),
            "Suspicious": int((actual == 1).sum()),
            "SuspiciousPct": float(actual.mean() * 100),
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
            "Precision": float(
                precision_score(actual, predicted, zero_division=0)
            ),
            "Recall": float(
                recall_score(actual, predicted, zero_division=0)
            ),
            "F1": float(
                f1_score(actual, predicted, zero_division=0)
            ),
            "AveragePrecision": (
                float(average_precision_score(actual, scores))
                if len(np.unique(actual)) == 2
                else None
            ),
            "MeanBenignScore": (
                float(scores[actual == 0].mean())
                if (actual == 0).any()
                else None
            ),
            "MeanSuspiciousScore": (
                float(scores[actual == 1].mean())
                if (actual == 1).any()
                else None
            ),
            "P95BenignScore": (
                float(np.percentile(scores[actual == 0], 95))
                if (actual == 0).any()
                else None
            ),
            "P95SuspiciousScore": (
                float(np.percentile(scores[actual == 1], 95))
                if (actual == 1).any()
                else None
            ),
        }

        results.append(result)

    result_df = pd.DataFrame(results)
    result_df.to_csv(OUTPUT_FILE, index=False)

    print("\nPER-CAPTURE RESULTS")
    print("=" * 75)

    display_columns = [
        "CaptureFile",
        "Records",
        "Benign",
        "Suspicious",
        "SuspiciousPct",
        "TP",
        "FP",
        "FN",
        "TN",
        "Precision",
        "Recall",
        "F1",
        "AveragePrecision",
    ]

    print(
        result_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nPROBABILITY SCORE COMPARISON")
    print("=" * 75)

    score_columns = [
        "CaptureFile",
        "MeanBenignScore",
        "MeanSuspiciousScore",
        "P95BenignScore",
        "P95SuspiciousScore",
    ]

    print(
        result_df[score_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.8f}",
        )
    )

    print("\nSaved report:")
    print(OUTPUT_FILE)

    print("\nTest dataset used: NO")
    print("\nPER-CAPTURE ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()
