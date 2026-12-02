import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset" / "capture_level_cleaned"
MODEL_DIR = ROOT / "models"

TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"

RANDOM_STATE = 42

REMOVED_FEATURES = {
    "baseline_78_features": [],
    "remove_bwd_packet_length_std": [
        "Bwd Packet Length Std"
    ],
    "remove_top_3_gain_features": [
        "Bwd Packet Length Std",
        "Packet Length Std",
        "Destination Port",
    ],
}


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


def find_best_threshold(y_true, probabilities, beta):
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    if len(thresholds) == 0:
        raise RuntimeError("No threshold candidates were generated.")

    precision = precision[:-1]
    recall = recall[:-1]

    beta_squared = beta ** 2
    denominator = beta_squared * precision + recall

    scores = np.divide(
        (1 + beta_squared) * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )

    best_index = int(np.argmax(scores))
    best_threshold = float(thresholds[best_index])

    return calculate_metrics(
        y_true, probabilities, best_threshold
    )


def main():
    print("=" * 85)
    print("XGBOOST FEATURE ABLATION - THRESHOLD RECALIBRATION")
    print("=" * 85)

    print("\nLoading datasets...")
    train_df = pd.read_csv(TRAIN_FILE)
    validation_df = pd.read_csv(VALIDATION_FILE)

    y_train = train_df["Label"].astype(int).to_numpy()
    y_validation = validation_df["Label"].astype(int).to_numpy()

    capture_names = validation_df["SourceCaptureFile"].to_numpy()

    excluded = ["Label", "SourceCaptureFile"]

    all_features = [
        column for column in train_df.columns
        if column not in excluded
    ]

    results = {}
    saved_predictions = {}

    for experiment, removed in REMOVED_FEATURES.items():
        print("\n" + "=" * 85)
        print(experiment.upper())
        print("=" * 85)

        features = [
            feature for feature in all_features
            if feature not in removed
        ]

        X_train = train_df[features]
        X_validation = validation_df[features]

        print(f"Features: {len(features)}")
        print(f"Removed: {removed if removed else 'None'}")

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

        print("\nTraining model...")
        start = time.time()

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_validation, y_validation)],
            verbose=False,
        )

        training_seconds = time.time() - start

        probabilities = model.predict_proba(
            X_validation
        )[:, 1]

        print("\nCalculating independent validation thresholds...")

        best_f1 = find_best_threshold(
            y_validation, probabilities, beta=1
        )

        best_f2 = find_best_threshold(
            y_validation, probabilities, beta=2
        )

        roc_auc = roc_auc_score(
            y_validation, probabilities
        )

        average_precision = average_precision_score(
            y_validation, probabilities
        )

        experiment_result = {
            "features": len(features),
            "removed_features": removed,
            "best_iteration": int(model.best_iteration),
            "training_seconds": float(training_seconds),
            "roc_auc": float(roc_auc),
            "average_precision": float(average_precision),
            "best_f1": best_f1,
            "best_f2": best_f2,
            "per_capture": {},
        }

        print("\nOVERALL VALIDATION RESULTS")
        print("-" * 85)
        print(f"ROC-AUC:          {roc_auc:.6f}")
        print(f"Average precision:{average_precision:.6f}")
        print(f"Best iteration:   {model.best_iteration}")
        print(f"Training seconds: {training_seconds:.2f}")

        for name, metrics in [
            ("BEST F1", best_f1),
            ("BEST F2", best_f2),
        ]:
            print(f"\n{name}")
            print(f"Threshold: {metrics['threshold']:.8f}")
            print(f"Precision: {metrics['precision']:.6f}")
            print(f"Recall:    {metrics['recall']:.6f}")
            print(f"F1:        {metrics['f1']:.6f}")
            print(f"F2:        {metrics['f2']:.6f}")
            print(
                f"TP={metrics['tp']:,} "
                f"FP={metrics['fp']:,} "
                f"FN={metrics['fn']:,} "
                f"TN={metrics['tn']:,}"
            )

        print("\nPER-CAPTURE RESULTS AT GLOBAL BEST F1 THRESHOLD")
        print("-" * 85)

        for capture in sorted(np.unique(capture_names)):
            mask = capture_names == capture

            capture_y = y_validation[mask]
            capture_probabilities = probabilities[mask]

            capture_metrics = calculate_metrics(
                capture_y,
                capture_probabilities,
                best_f1["threshold"],
            )

            if len(np.unique(capture_y)) == 2:
                capture_metrics["roc_auc"] = float(
                    roc_auc_score(capture_y, capture_probabilities)
                )
                capture_metrics["average_precision"] = float(
                    average_precision_score(
                        capture_y, capture_probabilities
                    )
                )
            else:
                capture_metrics["roc_auc"] = None
                capture_metrics["average_precision"] = None

            experiment_result["per_capture"][capture] = (
                capture_metrics
            )

            print(f"\n{capture}")
            print(f"Records:   {len(capture_y):,}")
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

        results[experiment] = experiment_result
        saved_predictions[experiment] = probabilities

    output_json = MODEL_DIR / "feature_ablation_threshold_results.json"
    output_predictions = MODEL_DIR / "feature_ablation_validation_predictions.npz"

    with open(output_json, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    np.savez_compressed(
        output_predictions,
        **saved_predictions,
    )

    print("\n" + "=" * 85)
    print("THRESHOLD RECALIBRATION SUMMARY")
    print("=" * 85)

    for name, result in results.items():
        print(f"\n{name}")
        print(f"ROC-AUC: {result['roc_auc']:.6f}")
        print(f"Average precision: {result['average_precision']:.6f}")
        print(
            f"Best F1: {result['best_f1']['f1']:.6f} "
            f"at threshold {result['best_f1']['threshold']:.8f}"
        )
        print(
            f"Best F2: {result['best_f2']['f2']:.6f} "
            f"at threshold {result['best_f2']['threshold']:.8f}"
        )

    print(f"\nSaved results: {output_json}")
    print(f"Saved predictions: {output_predictions}")
    print("\nTest dataset used: NO")
    print("THRESHOLD RECALIBRATION COMPLETED.")


if __name__ == "__main__":
    main()
