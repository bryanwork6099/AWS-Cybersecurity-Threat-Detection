from pathlib import Path
import gc
import json
import time

import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "dataset" / "capture_level_cleaned"
MODEL_DIR = ROOT / "models"

TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"

OUTPUT_FILE = MODEL_DIR / "feature_ablation_results.json"

TARGET = "Label"
METADATA = ["SourceCaptureFile"]

ABLATIONS = {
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

THRESHOLD = 0.10427508503198624


def main():
    print("=" * 85)
    print("XGBOOST FEATURE ABLATION EXPERIMENT")
    print("=" * 85)

    print("\nLoading training and validation datasets...")

    train_df = pd.read_csv(TRAIN_FILE)
    validation_df = pd.read_csv(VALIDATION_FILE)

    excluded = {TARGET, *METADATA}

    features = [
        column for column in train_df.columns
        if column not in excluded
    ]

    validation_features = [
        column for column in validation_df.columns
        if column not in excluded
    ]

    if features != validation_features:
        raise ValueError("Training and validation schemas differ.")

    if len(features) != 78:
        raise ValueError(f"Expected 78 features, found {len(features)}.")

    y_train = train_df[TARGET].astype("int8")
    y_validation = validation_df[TARGET].astype("int8")

    if not y_train.isin([0, 1]).all():
        raise ValueError("Invalid training labels.")

    if not y_validation.isin([0, 1]).all():
        raise ValueError("Invalid validation labels.")

    # Capture identity is retained only for separate reporting.
    validation_capture = validation_df["SourceCaptureFile"].copy()

    results = {}

    for experiment, removed_features in ABLATIONS.items():

        print("\n" + "=" * 85)
        print(experiment.upper())
        print("=" * 85)

        unknown = set(removed_features) - set(features)

        if unknown:
            raise ValueError(f"Unknown ablation features: {unknown}")

        selected_features = [
            feature for feature in features
            if feature not in removed_features
        ]

        X_train = train_df[selected_features]
        X_validation = validation_df[selected_features]

        print("Features:", len(selected_features))
        print("Removed:", removed_features or "None")
        print("Training records:", f"{len(X_train):,}")
        print("Validation records:", f"{len(X_validation):,}")

        model = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric=["auc", "aucpr"],
            tree_method="hist",
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=8,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            early_stopping_rounds=30,
            random_state=42,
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

        elapsed = round(time.time() - start, 2)

        probabilities = model.predict_proba(X_validation)[:, 1]
        predictions = (probabilities >= THRESHOLD).astype("int8")

        experiment_result = {
            "features": len(selected_features),
            "removed_features": removed_features,
            "best_iteration": int(model.best_iteration),
            "best_validation_pr_auc": float(model.best_score),
            "training_seconds": elapsed,
            "roc_auc": float(
                roc_auc_score(y_validation, probabilities)
            ),
            "average_precision": float(
                average_precision_score(y_validation, probabilities)
            ),
            "precision": float(
                precision_score(
                    y_validation, predictions, zero_division=0
                )
            ),
            "recall": float(
                recall_score(
                    y_validation, predictions, zero_division=0
                )
            ),
            "f1": float(
                f1_score(
                    y_validation, predictions, zero_division=0
                )
            ),
            "threshold": THRESHOLD,
            "per_capture": {},
        }

        for capture in sorted(validation_capture.unique()):

            mask = validation_capture == capture

            capture_y = y_validation.loc[mask]
            capture_probabilities = probabilities[mask]
            capture_predictions = predictions[mask]

            experiment_result["per_capture"][capture] = {
                "records": int(mask.sum()),
                "suspicious": int(capture_y.sum()),
                "roc_auc": (
                    float(roc_auc_score(capture_y, capture_probabilities))
                    if capture_y.nunique() == 2 else None
                ),
                "average_precision": (
                    float(average_precision_score(
                        capture_y, capture_probabilities
                    ))
                    if capture_y.sum() > 0 else None
                ),
                "precision": float(
                    precision_score(
                        capture_y, capture_predictions, zero_division=0
                    )
                ),
                "recall": float(
                    recall_score(
                        capture_y, capture_predictions, zero_division=0
                    )
                ),
                "f1": float(
                    f1_score(
                        capture_y, capture_predictions, zero_division=0
                    )
                ),
            }

        results[experiment] = experiment_result

        print("\nRESULTS")
        print("-" * 85)
        print("Best iteration:", experiment_result["best_iteration"])
        print("Best validation PR-AUC:",
              f'{experiment_result["best_validation_pr_auc"]:.6f}')
        print("ROC-AUC:", f'{experiment_result["roc_auc"]:.6f}')
        print("Average precision:",
              f'{experiment_result["average_precision"]:.6f}')
        print("Precision:", f'{experiment_result["precision"]:.6f}')
        print("Recall:", f'{experiment_result["recall"]:.6f}')
        print("F1:", f'{experiment_result["f1"]:.6f}')
        print("Training seconds:", elapsed)

        for capture, metrics in experiment_result["per_capture"].items():
            print("\n", capture)
            print("  ROC-AUC:", metrics["roc_auc"])
            print("  Average precision:", metrics["average_precision"])
            print("  Precision:", metrics["precision"])
            print("  Recall:", metrics["recall"])

        del model, X_train, X_validation, probabilities, predictions
        gc.collect()

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n" + "=" * 85)
    print("ABLATION SUMMARY")
    print("=" * 85)

    for name, result in results.items():
        print(
            f"{name:38s} "
            f"ROC-AUC={result['roc_auc']:.6f} "
            f"AP={result['average_precision']:.6f} "
            f"F1={result['f1']:.6f}"
        )

    print("\nSaved:", OUTPUT_FILE)
    print("Test dataset used: NO")
    print("FEATURE ABLATION COMPLETED.")


if __name__ == "__main__":
    main()
