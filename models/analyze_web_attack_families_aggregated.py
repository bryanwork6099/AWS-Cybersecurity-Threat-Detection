from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
)

ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = (
    ROOT / "dataset" / "raw"
    / "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"
)

MODEL_FILE = ROOT / "models" / "xgboost_capture_level_model.json"
OUTPUT_FILE = ROOT / "models" / "web_attack_family_analysis_aggregated.csv"

THRESHOLD = 0.10427508503198624
CHUNK_SIZE = 50_000


def main():
    print("=" * 75)
    print("AGGREGATED WEB ATTACK FAMILY ANALYSIS")
    print("=" * 75)

    model = xgb.XGBClassifier()
    model.load_model(str(MODEL_FILE))

    scores_by_label = {}

    for chunk in pd.read_csv(RAW_FILE, chunksize=CHUNK_SIZE):
        chunk.columns = chunk.columns.str.strip()

        labels = chunk["Label"].astype(str).str.strip()

        X = chunk.drop(columns=["Label"]).apply(
            pd.to_numeric,
            errors="coerce",
        )

        X = X.replace([np.inf, -np.inf], np.nan)

        valid = X.notna().all(axis=1)

        X = X.loc[valid]
        labels = labels.loc[valid]

        if X.empty:
            continue

        scores = model.predict_proba(X)[:, 1]

        for attack in labels.unique():
            mask = labels.to_numpy() == attack

            scores_by_label.setdefault(attack, []).append(
                scores[mask]
            )

    results = []

    for attack, score_chunks in scores_by_label.items():
        scores = np.concatenate(score_chunks)

        predictions = (scores >= THRESHOLD).astype(int)

        is_benign = attack.upper() == "BENIGN"

        detected = int(predictions.sum())
        missed = int(len(predictions) - detected)

        results.append({
            "OriginalLabel": attack,
            "Records": len(scores),
            "MeanScore": float(np.mean(scores)),
            "MedianScore": float(np.median(scores)),
            "P95Score": float(np.percentile(scores, 95)),
            "PredictedSuspicious": detected,
            "Missed": missed,
            "Recall": (
                float(recall_score(
                    np.ones(len(predictions)),
                    predictions,
                    zero_division=0,
                ))
                if not is_benign else None
            ),
            "PrecisionWithinFamily": (
                float(precision_score(
                    np.ones(len(predictions)),
                    predictions,
                    zero_division=0,
                ))
                if not is_benign else None
            ),
            "F1WithinFamily": (
                float(f1_score(
                    np.ones(len(predictions)),
                    predictions,
                    zero_division=0,
                ))
                if not is_benign else None
            ),
        })

    result = pd.DataFrame(results)

    result.to_csv(OUTPUT_FILE, index=False)

    print("\nAGGREGATED RESULTS")
    print("=" * 75)

    print(
        result.sort_values(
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
    print("\nAGGREGATED ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()
