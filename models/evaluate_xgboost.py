from pathlib import Path
import json

import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

TEST_FILE = DATA_DIR / "test.csv"
MODEL_FILE = MODEL_DIR / "xgboost_cybersecurity_model.json"
METRICS_FILE = MODEL_DIR / "test_metrics.json"

TARGET = "Label"


def main():
    print("=" * 65)
    print("XGBOOST - INDEPENDENT TEST DATASET EVALUATION")
    print("=" * 65)

    print("\nLoading test dataset...")
    test_df = pd.read_csv(TEST_FILE)

    if TARGET not in test_df.columns:
        raise ValueError("Test dataset is missing Label.")

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    if set(y_test.unique()) != {0, 1}:
        raise ValueError("Test labels must contain both 0 and 1.")

    print(f"Test records: {len(X_test):,}")
    print(f"Features: {X_test.shape[1]}")

    print("\nLoading trained model...")
    model = xgb.XGBClassifier()
    model.load_model(str(MODEL_FILE))

    if list(X_test.columns) != list(model.feature_names_in_):
        raise ValueError("Test feature schema does not match model.")

    print("\nGenerating predictions...")
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "test_records": int(len(X_test)),
        "feature_count": int(X_test.shape[1]),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),
    }

    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nTest metrics:")
    print(json.dumps(metrics, indent=4))

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print(f"\nTest metrics saved: {METRICS_FILE}")
    print("\nTEST EVALUATION COMPLETED.")


if __name__ == "__main__":
    main()
