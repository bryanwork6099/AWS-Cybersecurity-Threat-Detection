import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset" / "capture_level_cleaned"
OUTPUT_DIR = ROOT / "models"

THRESHOLD = 0.11282156
RANDOM_STATE = 42

REMOVED_FEATURES = [
    "Bwd Packet Length Std",
    "Packet Length Std",
    "Destination Port",
]


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    f2 = (
        5 * precision * recall / (4 * precision + recall)
        if 4 * precision + recall else 0.0
    )

    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "f2": float(f2),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def main():
    print("=" * 85)
    print("FINAL LOCKED TEST EVALUATION")
    print("=" * 85)

    print("\nLoading training and validation datasets...")

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    validation_df = pd.read_csv(DATA_DIR / "validation.csv")

    excluded = ["Label", "SourceCaptureFile"]

    features = [
        column for column in train_df.columns
        if column not in excluded and column not in REMOVED_FEATURES
    ]

    y_train = train_df["Label"].astype(int).to_numpy()
    y_validation = validation_df["Label"].astype(int).to_numpy()

    print(f"Training records:   {len(train_df):,}")
    print(f"Validation records: {len(validation_df):,}")
    print(f"Selected features:  {len(features)}")
    print(f"Removed features:   {REMOVED_FEATURES}")

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric=["auc", "aucpr"],
        tree_method="hist",
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1,
        early_stopping_rounds=30,
        random_state=RANDOM_STATE,
        n_jobs=4,
    )

    print("\nTraining selected model...")
    start = time.time()

    model.fit(
        train_df[features],
        y_train,
        eval_set=[(validation_df[features], y_validation)],
        verbose=False,
    )

    training_seconds = time.time() - start

    print(f"Best iteration: {model.best_iteration}")
    print(f"Training seconds: {training_seconds:.2f}")

    print("\nLoading untouched test dataset...")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    y_test = test_df["Label"].astype(int).to_numpy()
    capture_names = test_df["SourceCaptureFile"].to_numpy()

    print(f"Test records: {len(test_df):,}")
    print(f"Test benign: {(y_test == 0).sum():,}")
    print(f"Test suspicious: {(y_test == 1).sum():,}")
    print(f"Test suspicious prevalence: {y_test.mean():.6%}")

    print("\nGenerating test predictions...")
    probabilities = model.predict_proba(
        test_df[features]
    )[:, 1]

    metrics = calculate_metrics(y_test, probabilities, THRESHOLD)

    roc_auc = roc_auc_score(y_test, probabilities)
    average_precision = average_precision_score(y_test, probabilities)

    print("\n" + "=" * 85)
    print("OVERALL LOCKED TEST RESULTS")
    print("=" * 85)

    print(f"Threshold:         {THRESHOLD:.8f}")
    print(f"ROC-AUC:           {roc_auc:.6f}")
    print(f"Average precision: {average_precision:.6f}")
    print(f"Precision:         {metrics['precision']:.6f}")
    print(f"Recall:            {metrics['recall']:.6f}")
    print(f"F1:                {metrics['f1']:.6f}")
    print(f"F2:                {metrics['f2']:.6f}")

    print(
        f"\nTP={metrics['tp']:,} "
        f"FP={metrics['fp']:,} "
        f"FN={metrics['fn']:,} "
        f"TN={metrics['tn']:,}"
    )

    print("\nCLASSIFICATION REPORT")
    print("-" * 85)
    print(
        classification_report(
            y_test,
            (probabilities >= THRESHOLD).astype(int),
            labels=[0, 1],
            target_names=["BENIGN", "SUSPICIOUS"],
            zero_division=0,
            digits=6,
        )
    )

    result = {
        "model": "remove_top_3_gain_features",
        "features": len(features),
        "removed_features": REMOVED_FEATURES,
        "validation_selected_threshold": THRESHOLD,
        "best_iteration": int(model.best_iteration),
        "training_seconds": float(training_seconds),
        "test_records": int(len(test_df)),
        "test_benign": int((y_test == 0).sum()),
        "test_suspicious": int((y_test == 1).sum()),
        "test_prevalence": float(y_test.mean()),
        "roc_auc": float(roc_auc),
        "average_precision": float(average_precision),
        "overall": metrics,
        "per_capture": {},
    }

    print("\n" + "=" * 85)
    print("PER-CAPTURE TEST RESULTS")
    print("=" * 85)

    for capture in sorted(np.unique(capture_names)):
        mask = capture_names == capture

        capture_y = y_test[mask]
        capture_probabilities = probabilities[mask]

        capture_metrics = calculate_metrics(
            capture_y,
            capture_probabilities,
            THRESHOLD,
        )

        if len(np.unique(capture_y)) == 2:
            capture_metrics["roc_auc"] = float(
                roc_auc_score(capture_y, capture_probabilities)
            )
            capture_metrics["average_precision"] = float(
                average_precision_score(capture_y, capture_probabilities)
            )
        else:
            capture_metrics["roc_auc"] = None
            capture_metrics["average_precision"] = None

        result["per_capture"][capture] = capture_metrics

        print(f"\n{capture}")
        print(f"Records:   {len(capture_y):,}")
        print(f"Benign:    {(capture_y == 0).sum():,}")
        print(f"Suspicious:{(capture_y == 1).sum():,}")
        print(f"ROC-AUC:   {capture_metrics['roc_auc']}")
        print(f"AP:        {capture_metrics['average_precision']}")
        print(f"Precision: {capture_metrics['precision']:.6f}")
        print(f"Recall:    {capture_metrics['recall']:.6f}")
        print(f"F1:        {capture_metrics['f1']:.6f}")
        print(f"F2:        {capture_metrics['f2']:.6f}")
        print(
            f"TP={capture_metrics['tp']:,} "
            f"FP={capture_metrics['fp']:,} "
            f"FN={capture_metrics['fn']:,} "
            f"TN={capture_metrics['tn']:,}"
        )

    output_file = OUTPUT_DIR / "final_locked_test_results.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    print("\n" + "=" * 85)
    print("FINAL TEST EVALUATION COMPLETED")
    print("=" * 85)
    print(f"Results saved: {output_file}")
    print("Threshold source: Validation dataset")
    print("Test dataset used for training: NO")
    print("Test dataset used for threshold selection: NO")


if __name__ == "__main__":
    main()
