from pathlib import Path
import gc
import json
import time

import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "dataset" / "capture_level_cleaned"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"

MODEL_FILE = MODEL_DIR / "xgboost_capture_level_model.json"
METRICS_FILE = MODEL_DIR / "capture_level_training_metrics.json"

TARGET = "Label"
METADATA_COLUMNS = ["SourceCaptureFile"]


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("CAPTURE-LEVEL CYBERSECURITY THREAT DETECTION - XGBOOST TRAINING")
    print("=" * 75)

    # ---------------------------------------------------------------
    # 1. Load training and validation data only
    # ---------------------------------------------------------------

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(VALIDATION_FILE)

    print("\nLoading capture-level training dataset...")
    train_df = pd.read_csv(TRAIN_FILE)

    print("Loading capture-level validation dataset...")
    validation_df = pd.read_csv(VALIDATION_FILE)

    required_columns = {TARGET, *METADATA_COLUMNS}

    for name, df in [
        ("Training", train_df),
        ("Validation", validation_df),
    ]:
        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(
                f"{name} dataset is missing required columns: {missing}"
            )

    # ---------------------------------------------------------------
    # 2. Exclude target and provenance metadata from model features
    # ---------------------------------------------------------------

    excluded_columns = {TARGET, *METADATA_COLUMNS}

    feature_columns = [
        col for col in train_df.columns
        if col not in excluded_columns
    ]

    validation_features = [
        col for col in validation_df.columns
        if col not in excluded_columns
    ]

    if feature_columns != validation_features:
        raise ValueError(
            "Training and validation feature schemas differ."
        )

    if len(feature_columns) != 78:
        raise ValueError(
            f"Expected 78 network features, found {len(feature_columns)}."
        )

    X_train = train_df[feature_columns]
    y_train = train_df[TARGET]

    X_validation = validation_df[feature_columns]
    y_validation = validation_df[TARGET]

    # ---------------------------------------------------------------
    # 3. Validate labels and numeric feature data
    # ---------------------------------------------------------------

    for name, labels in [
        ("Training", y_train),
        ("Validation", y_validation),
    ]:
        if not labels.isin([0, 1]).all():
            raise ValueError(f"{name} labels are not binary.")

        if labels.nunique() != 2:
            raise ValueError(
                f"{name} dataset must contain both classes."
            )

    non_numeric = [
        col for col in feature_columns
        if not pd.api.types.is_numeric_dtype(X_train[col])
        or not pd.api.types.is_numeric_dtype(X_validation[col])
    ]

    if non_numeric:
        raise ValueError(
            f"Non-numeric model features detected: {non_numeric}"
        )

    print("\nDataset information")
    print("-" * 75)
    print(f"Training records:   {len(X_train):,}")
    print(f"Validation records: {len(X_validation):,}")
    print(f"Network features:   {len(feature_columns)}")
    print(f"Excluded metadata:  {METADATA_COLUMNS}")

    print("\nTraining label distribution:")
    print(y_train.value_counts().sort_index())

    print("\nValidation label distribution:")
    print(y_validation.value_counts().sort_index())

    print("\nTraining suspicious percentage:")
    print(f"{y_train.mean() * 100:.4f}%")

    print("\nValidation suspicious percentage:")
    print(f"{y_validation.mean() * 100:.4f}%")

    del train_df, validation_df
    gc.collect()

    # ---------------------------------------------------------------
    # 4. Configure XGBoost
    # ---------------------------------------------------------------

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

    print("\nModel configuration")
    print("-" * 75)
    print("Objective:              binary:logistic")
    print("Evaluation metrics:     ROC-AUC and PR-AUC")
    print("Early stopping metric:  PR-AUC (aucpr)")
    print("Maximum estimators:     1000")
    print("Learning rate:          0.05")
    print("Maximum depth:          8")
    print("Minimum child weight:   5")
    print("Subsample:              0.8")
    print("Column sampling:        0.8")
    print("L2 regularization:      1.0")
    print("Early stopping rounds:  30")
    print("Random seed:            42")
    print("CPU workers:            4")

    # ---------------------------------------------------------------
    # 5. Train using validation only
    # ---------------------------------------------------------------

    print("\nStarting capture-level XGBoost training...")
    print("The test dataset will NOT be loaded or evaluated.")

    start_time = time.time()

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_validation, y_validation)],
        verbose=50,
    )

    training_seconds = round(time.time() - start_time, 2)

    print(f"\nTraining completed in {training_seconds:.2f} seconds.")

    # ---------------------------------------------------------------
    # 6. Evaluate validation at the default 0.5 threshold
    # ---------------------------------------------------------------

    print("\nEvaluating validation dataset...")

    probabilities = model.predict_proba(X_validation)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    validation_roc_auc = roc_auc_score(
        y_validation, probabilities
    )

    validation_average_precision = average_precision_score(
        y_validation, probabilities
    )

    matrix = confusion_matrix(
        y_validation,
        predictions,
        labels=[0, 1],
    )

    metrics = {
        "experiment": "capture_level_cleaned",
        "dataset_directory": str(DATA_DIR),
        "training_records": int(len(X_train)),
        "validation_records": int(len(X_validation)),
        "feature_count": len(feature_columns),
        "excluded_metadata_columns": METADATA_COLUMNS,
        "feature_columns": feature_columns,
        "training_class_distribution": {
            str(k): int(v)
            for k, v in y_train.value_counts().sort_index().items()
        },
        "validation_class_distribution": {
            str(k): int(v)
            for k, v in y_validation.value_counts().sort_index().items()
        },
        "best_iteration": int(model.best_iteration),
        "best_validation_pr_auc": float(model.best_score),
        "training_seconds": training_seconds,
        "decision_threshold": 0.5,
        "accuracy": float(
            accuracy_score(y_validation, predictions)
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
        "f1_score": float(
            f1_score(
                y_validation, predictions, zero_division=0
            )
        ),
        "roc_auc": float(validation_roc_auc),
        "average_precision_pr_auc": float(
            validation_average_precision
        ),
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            y_validation,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
        "evaluation_history": model.evals_result(),
        "test_dataset_used": False,
    }

    # ---------------------------------------------------------------
    # 7. Save separate model and metrics
    # ---------------------------------------------------------------

    model.save_model(str(MODEL_FILE))

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # ---------------------------------------------------------------
    # 8. Display results
    # ---------------------------------------------------------------

    print("\nClassification report:")
    print(
        classification_report(
            y_validation,
            predictions,
            zero_division=0,
        )
    )

    print("\nConfusion matrix:")
    print(matrix)

    print("\nCapture-level validation metrics:")
    print(f"Best iteration:       {model.best_iteration}")
    print(f"Best validation PR-AUC: {model.best_score}")
    print(f"Accuracy:             {metrics['accuracy']:.6f}")
    print(f"Precision:            {metrics['precision']:.6f}")
    print(f"Recall:               {metrics['recall']:.6f}")
    print(f"F1-score:             {metrics['f1_score']:.6f}")
    print(f"ROC-AUC:              {metrics['roc_auc']:.6f}")
    print(
        "Average Precision:   "
        f"{metrics['average_precision_pr_auc']:.6f}"
    )

    print("\nSaved artifacts:")
    print(f"Model:   {MODEL_FILE}")
    print(f"Metrics: {METRICS_FILE}")

    print("\nTest dataset used: NO")
    print("\nCAPTURE-LEVEL TRAINING COMPLETED.")


if __name__ == "__main__":
    main()
