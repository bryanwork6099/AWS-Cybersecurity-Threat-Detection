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
    confusion_matrix,
    classification_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_FILE = DATA_DIR / "train.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
MODEL_FILE = MODEL_DIR / "xgboost_cybersecurity_model.json"
METRICS_FILE = MODEL_DIR / "training_metrics.json"

TARGET = "Label"

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("CYBERSECURITY THREAT DETECTION - XGBOOST TRAINING")
    print("=" * 65)

    print("\nLoading training dataset...")
    train_df = pd.read_csv(TRAIN_FILE)

    print("Loading validation dataset...")
    validation_df = pd.read_csv(VALIDATION_FILE)

    feature_columns = [col for col in train_df.columns if col != TARGET]

    if TARGET not in validation_df.columns:
        raise ValueError("Validation dataset is missing Label.")

    if feature_columns != [
        col for col in validation_df.columns if col != TARGET
    ]:
        raise ValueError("Training and validation feature schemas differ.")

    X_train = train_df[feature_columns]
    y_train = train_df[TARGET]

    X_validation = validation_df[feature_columns]
    y_validation = validation_df[TARGET]

    print(f"\nTraining records:   {len(X_train):,}")
    print(f"Validation records: {len(X_validation):,}")
    print(f"Features:           {len(feature_columns)}")

    print("\nTraining label distribution:")
    print(y_train.value_counts().sort_index())

    print("\nValidation label distribution:")
    print(y_validation.value_counts().sort_index())

    del train_df, validation_df
    gc.collect()

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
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

    print("\nStarting XGBoost training...")
    start_time = time.time()

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_validation, y_validation)],
        verbose=50,
    )

    training_seconds = round(time.time() - start_time, 2)

    print("\nEvaluating validation dataset...")
    predictions = model.predict(X_validation)
    probabilities = model.predict_proba(X_validation)[:, 1]

    metrics = {
        "training_records": int(len(X_train)),
        "validation_records": int(len(X_validation)),
        "feature_count": len(feature_columns),
        "best_iteration": int(model.best_iteration),
        "training_seconds": training_seconds,
        "accuracy": float(accuracy_score(y_validation, predictions)),
        "precision": float(
            precision_score(y_validation, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_validation, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_validation, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_validation, probabilities)),
        "confusion_matrix": confusion_matrix(
            y_validation, predictions
        ).tolist(),
    }

    model.save_model(str(MODEL_FILE))

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nClassification report:")
    print(classification_report(y_validation, predictions, zero_division=0))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_validation, predictions))

    print("\nTraining metrics:")
    print(json.dumps(metrics, indent=4))

    print(f"\nModel saved: {MODEL_FILE}")
    print(f"Metrics saved: {METRICS_FILE}")
    print("\nTRAINING COMPLETED.")

if __name__ == "__main__":
    main()
