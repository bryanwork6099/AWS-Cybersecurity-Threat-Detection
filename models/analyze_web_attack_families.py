from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = (
    ROOT / "dataset" / "raw"
    / "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"
)

MODEL_FILE = ROOT / "models" / "xgboost_capture_level_model.json"
OUTPUT_FILE = ROOT / "models" / "web_attack_family_analysis.csv"

THRESHOLD = 0.10427508503198624
CHUNK_SIZE = 50_000

def main():
    print("=" * 75)
    print("WEB ATTACK FAMILY PERFORMANCE ANALYSIS")
    print("=" * 75)

    model = xgb.XGBClassifier()
    model.load_model(str(MODEL_FILE))

    results = []

    for chunk in pd.read_csv(RAW_FILE, chunksize=CHUNK_SIZE):
        chunk.columns = chunk.columns.str.strip()

        label_column = "Label"
        feature_columns = [
            col for col in chunk.columns
            if col != label_column
        ]

        chunk[label_column] = chunk[label_column].astype(str).str.strip()

        X = chunk[feature_columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        X = X.replace([np.inf, -np.inf], np.nan)

        valid = X.notna().all(axis=1)

        X = X.loc[valid]
        labels = chunk.loc[valid, label_column]

        if X.empty:
            continue

        scores = model.predict_proba(X)[:, 1]

        for attack in labels.unique():
            mask = labels.to_numpy() == attack

            attack_scores = scores[mask]
            count = len(attack_scores)

            is_benign = attack.strip().upper() == "BENIGN"

            actual = np.zeros(count, dtype=int) if is_benign else np.ones(count, dtype=int)
            predictions = (attack_scores >= THRESHOLD).astype(int)

            tp = int(np.sum((actual == 1) & (predictions == 1)))
            fp = int(np.sum((actual == 0) & (predictions == 1)))
            fn = int(np.sum((actual == 1) & (predictions == 0)))
            tn = int(np.sum((actual == 0) & (predictions == 0)))

            results.append({
                "OriginalLabel": attack,
                "Records": count,
                "MeanScore": float(np.mean(attack_scores)),
                "MedianScore": float(np.median(attack_scores)),
                "P95Score": float(np.percentile(attack_scores, 95)),
                "MinScore": float(np.min(attack_scores)),
                "MaxScore": float(np.max(attack_scores)),
                "PredictedSuspicious": int(predictions.sum()),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
                "Precision": (
                    float(precision_score(actual, predictions, zero_division=0))
                    if not is_benign else None
                ),
                "Recall": (
                    float(recall_score(actual, predictions, zero_division=0))
                    if not is_benign else None
                ),
                "F1": (
                    float(f1_score(actual, predictions, zero_division=0))
                    if not is_benign else None
                ),
            })

    result = pd.DataFrame(results)
    result.to_csv(OUTPUT_FILE, index=False)

    print("\nRESULTS BY ORIGINAL ATTACK LABEL")
    print("=" * 75)

    columns = [
        "OriginalLabel",
        "Records",
        "MeanScore",
        "MedianScore",
        "P95Score",
        "PredictedSuspicious",
        "TP",
        "FN",
        "Recall",
        "F1",
    ]

    print(
        result[columns].sort_values(
            "Records",
            ascending=False,
        ).to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )

    print("\nThreshold:", THRESHOLD)
    print("Saved report:", OUTPUT_FILE)
    print("\nTest dataset used: NO")
    print("\nATTACK FAMILY ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()
