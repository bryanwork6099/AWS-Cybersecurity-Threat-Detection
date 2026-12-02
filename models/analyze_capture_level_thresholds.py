from pathlib import Path
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "dataset" / "capture_level_cleaned"
MODEL_FILE = PROJECT_ROOT / "models" / "xgboost_capture_level_model.json"

OUTPUT_JSON = PROJECT_ROOT / "models" / "capture_level_threshold_analysis.json"
OUTPUT_CSV = PROJECT_ROOT / "models" / "capture_level_threshold_candidates.csv"

VALIDATION_FILE = DATA_DIR / "validation.csv"

TARGET = "Label"
METADATA_COLUMNS = ["SourceCaptureFile"]


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tp = int(((y_true == 1) & (predictions == 1)).sum())
    fp = int(((y_true == 0) & (predictions == 1)).sum())
    fn = int(((y_true == 1) & (predictions == 0)).sum())
    tn = int(((y_true == 0) & (predictions == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    beta = 2
    f2 = (
        (1 + beta**2) * precision * recall
        / (beta**2 * precision + recall)
        if beta**2 * precision + recall else 0.0
    )

    return {
        "threshold": float(threshold),
        "predicted_suspicious": tp + fp,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
    }


def main():
    print("=" * 75)
    print("CAPTURE-LEVEL VALIDATION THRESHOLD ANALYSIS")
    print("=" * 75)

    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(VALIDATION_FILE)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    print("\nLoading validation data...")
    validation_df = pd.read_csv(VALIDATION_FILE)

    feature_columns = [
        col for col in validation_df.columns
        if col not in [TARGET, *METADATA_COLUMNS]
    ]

    X_validation = validation_df[feature_columns]
    y_validation = validation_df[TARGET].to_numpy()

    print("Loading trained capture-level model...")
    model = xgb.XGBClassifier()
    model.load_model(str(MODEL_FILE))

    if len(feature_columns) != 78:
        raise ValueError(
            f"Expected 78 features, found {len(feature_columns)}"
        )

    print("\nGenerating validation probabilities...")
    probabilities = model.predict_proba(X_validation)[:, 1]

    roc_auc = roc_auc_score(y_validation, probabilities)
    average_precision = average_precision_score(
        y_validation, probabilities
    )

    print("\nRanking metrics")
    print("-" * 75)
    print(f"ROC-AUC:          {roc_auc:.6f}")
    print(f"Average Precision: {average_precision:.6f}")
    print(f"Positive prevalence: {y_validation.mean():.6%}")

    # ---------------------------------------------------------------
    # Probability distributions
    # ---------------------------------------------------------------

    print("\nProbability score distribution")
    print("-" * 75)

    for label, name in [(0, "BENIGN"), (1, "SUSPICIOUS")]:
        scores = probabilities[y_validation == label]

        print(f"\n{name}:")
        print(f"Count: {len(scores):,}")

        for percentile in [0, 25, 50, 75, 90, 95, 99, 99.9, 100]:
            print(
                f"P{percentile:<5}: "
                f"{np.percentile(scores, percentile):.8f}"
            )

    # ---------------------------------------------------------------
    # Threshold candidates
    # ---------------------------------------------------------------

    precision, recall, thresholds = precision_recall_curve(
        y_validation,
        probabilities,
    )

    rows = []

    for threshold in thresholds:
        rows.append(
            calculate_metrics(
                y_validation,
                probabilities,
                threshold,
            )
        )

    candidates = pd.DataFrame(rows)

    if candidates.empty:
        raise RuntimeError("No threshold candidates generated.")

    candidates["f1_rank"] = candidates["f1"].rank(
        method="min", ascending=False
    )

    candidates["f2_rank"] = candidates["f2"].rank(
        method="min", ascending=False
    )

    candidates.to_csv(OUTPUT_CSV, index=False)

    best_f1 = candidates.loc[candidates["f1"].idxmax()].to_dict()
    best_f2 = candidates.loc[candidates["f2"].idxmax()].to_dict()

    print("\nBest threshold by F1")
    print("-" * 75)
    print(json.dumps(best_f1, indent=4))

    print("\nBest threshold by F2 (recall-weighted)")
    print("-" * 75)
    print(json.dumps(best_f2, indent=4))

    # ---------------------------------------------------------------
    # Precision-constrained alternatives
    # ---------------------------------------------------------------

    print("\nBest recall at selected minimum precision levels")
    print("-" * 75)

    precision_constraints = [0.10, 0.25, 0.50, 0.75]

    constrained_results = {}

    for minimum_precision in precision_constraints:
        eligible = candidates[
            candidates["precision"] >= minimum_precision
        ]

        if eligible.empty:
            print(
                f"Precision >= {minimum_precision:.0%}: "
                "No threshold available"
            )
            continue

        best = eligible.loc[eligible["recall"].idxmax()].to_dict()

        constrained_results[str(minimum_precision)] = best

        print(
            f"Precision >= {minimum_precision:.0%}: "
            f"threshold={best['threshold']:.8f}, "
            f"precision={best['precision']:.4f}, "
            f"recall={best['recall']:.4f}, "
            f"F1={best['f1']:.4f}, "
            f"alerts={int(best['predicted_suspicious']):,}"
        )

    # ---------------------------------------------------------------
    # Top candidate thresholds
    # ---------------------------------------------------------------

    print("\nTop 15 thresholds by F1")
    print("-" * 75)

    display_columns = [
        "threshold",
        "predicted_suspicious",
        "precision",
        "recall",
        "f1",
        "f2",
    ]

    print(
        candidates.sort_values("f1", ascending=False)
        .head(15)[display_columns]
        .to_string(index=False)
    )

    # ---------------------------------------------------------------
    # Save analysis
    # ---------------------------------------------------------------

    report = {
        "experiment": "capture_level_cleaned",
        "validation_records": int(len(y_validation)),
        "validation_positive_prevalence": float(y_validation.mean()),
        "roc_auc": float(roc_auc),
        "average_precision": float(average_precision),
        "probability_distribution": {
            name: {
                f"p{percentile}": float(
                    np.percentile(
                        probabilities[y_validation == label],
                        percentile,
                    )
                )
                for percentile in [0, 25, 50, 75, 90, 95, 99, 99.9, 100]
            }
            for label, name in [(0, "benign"), (1, "suspicious")]
        },
        "best_f1": best_f1,
        "best_f2": best_f2,
        "precision_constrained_results": constrained_results,
        "test_dataset_used": False,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nAnalysis saved:")
    print(OUTPUT_JSON)
    print(OUTPUT_CSV)

    print("\nTest dataset used: NO")
    print("\nTHRESHOLD ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()
