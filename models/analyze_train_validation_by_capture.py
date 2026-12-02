from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "dataset" / "capture_level_cleaned"
MODEL_FILE = PROJECT_ROOT / "models" / "xgboost_capture_level_model.json"
OUTPUT_FILE = PROJECT_ROOT / "models" / "train_validation_capture_comparison.csv"

SPLITS = ["train", "validation"]
TARGET = "Label"
METADATA = ["SourceCaptureFile"]
THRESHOLD = 0.10427508503198624
CHUNK_SIZE = 50_000


def main():
    print("=" * 75)
    print("TRAINING VS VALIDATION PERFORMANCE BY CAPTURE")
    print("=" * 75)

    model = xgb.XGBClassifier()
    model.load_model(str(MODEL_FILE))

    results = []

    for split in SPLITS:
        path = DATA_DIR / f"{split}.csv"

        if not path.exists():
            raise FileNotFoundError(path)

        print(f"\nProcessing {split.upper()}...")

        capture_data = {}

        for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE):
            feature_columns = [
                col for col in chunk.columns
                if col not in [TARGET, *METADATA]
            ]

            X = chunk[feature_columns]
            y = chunk[TARGET].to_numpy()
            captures = chunk["SourceCaptureFile"].to_numpy()

            probabilities = model.predict_proba(X)[:, 1]

            for capture in np.unique(captures):
                mask = captures == capture

                if capture not in capture_data:
                    capture_data[capture] = {
                        "y": [],
                        "probabilities": [],
                    }

                capture_data[capture]["y"].append(y[mask])
                capture_data[capture]["probabilities"].append(
                    probabilities[mask]
                )

        for capture, data in capture_data.items():
            actual = np.concatenate(data["y"])
            scores = np.concatenate(data["probabilities"])
            predictions = (scores >= THRESHOLD).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                actual,
                predictions,
                labels=[0, 1],
            ).ravel()

            result = {
                "Split": split,
                "CaptureFile": capture,
                "Records": len(actual),
                "Benign": int((actual == 0).sum()),
                "Suspicious": int((actual == 1).sum()),
                "SuspiciousPct": float(actual.mean() * 100),
                "ROC_AUC": (
                    float(roc_auc_score(actual, scores))
                    if len(np.unique(actual)) == 2 else None
                ),
                "AveragePrecision": (
                    float(average_precision_score(actual, scores))
                    if len(np.unique(actual)) == 2 else None
                ),
                "Precision": float(
                    precision_score(actual, predictions, zero_division=0)
                ),
                "Recall": float(
                    recall_score(actual, predictions, zero_division=0)
                ),
                "F1": float(
                    f1_score(actual, predictions, zero_division=0)
                ),
                "TP": int(tp),
                "FP": int(fp),
                "FN": int(fn),
                "TN": int(tn),
                "MeanBenignScore": (
                    float(scores[actual == 0].mean())
                    if (actual == 0).any() else None
                ),
                "MeanSuspiciousScore": (
                    float(scores[actual == 1].mean())
                    if (actual == 1).any() else None
                ),
            }

            results.append(result)

            print(
                f"{capture}: "
                f"records={len(actual):,}, "
                f"suspicious={int(actual.sum()):,}, "
                f"AP={result['AveragePrecision']}, "
                f"ROC-AUC={result['ROC_AUC']}"
            )

    result_df = pd.DataFrame(results)
    result_df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 75)
    print("FULL TRAINING / VALIDATION COMPARISON")
    print("=" * 75)

    columns = [
        "Split",
        "CaptureFile",
        "Records",
        "Suspicious",
        "AveragePrecision",
        "ROC_AUC",
        "Precision",
        "Recall",
        "F1",
    ]

    print(
        result_df[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nSaved report:")
    print(OUTPUT_FILE)

    print("\nTest dataset used: NO")
    print("\nCOMPARISON COMPLETED.")


if __name__ == "__main__":
    main()
