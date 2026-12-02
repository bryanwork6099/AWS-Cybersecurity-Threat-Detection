import json
import time
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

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


def main():
    print("=" * 80)
    print("EXPORT FINAL 75-FEATURE XGBOOST MODEL")
    print("=" * 80)

    print("\nLoading training and validation datasets...")

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    validation_df = pd.read_csv(DATA_DIR / "validation.csv")

    excluded = ["Label", "SourceCaptureFile"]

    features = [
        column for column in train_df.columns
        if column not in excluded and column not in REMOVED_FEATURES
    ]

    if len(features) != 75:
        raise ValueError(f"Expected 75 features, found {len(features)}")

    if features != [
        column for column in validation_df.columns
        if column not in excluded and column not in REMOVED_FEATURES
    ]:
        raise ValueError("Training and validation feature order mismatch")

    y_train = train_df["Label"].astype(int).to_numpy()
    y_validation = validation_df["Label"].astype(int).to_numpy()

    print("Training records:", f"{len(train_df):,}")
    print("Validation records:", f"{len(validation_df):,}")
    print("Selected features:", len(features))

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
        train_df[features],
        y_train,
        eval_set=[(validation_df[features], y_validation)],
        verbose=False,
    )

    elapsed = time.time() - start

    model_path = OUTPUT_DIR / "xgboost_cybersecurity_75_features.json"
    metadata_path = OUTPUT_DIR / "xgboost_cybersecurity_75_features_metadata.json"

    model.save_model(model_path)

    metadata = {
        "model_name": "remove_top_3_gain_features",
        "model_file": model_path.name,
        "feature_count": len(features),
        "feature_order": features,
        "removed_features": REMOVED_FEATURES,
        "threshold": THRESHOLD,
        "best_iteration": int(model.best_iteration),
        "training_records": int(len(train_df)),
        "validation_records": int(len(validation_df)),
        "training_seconds": float(elapsed),
        "random_state": RANDOM_STATE,
        "objective": "binary:logistic",
        "test_data_used": False,
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    print("\nEXPORT RESULTS")
    print("Best iteration:", model.best_iteration)
    print("Training seconds:", round(elapsed, 2))
    print("Model saved:", model_path)
    print("Metadata saved:", metadata_path)
    print("Feature count:", len(features))
    print("Threshold:", THRESHOLD)
    print("Test dataset accessed: NO")

    print("\nEXPORT COMPLETED")


if __name__ == "__main__":
    main()
