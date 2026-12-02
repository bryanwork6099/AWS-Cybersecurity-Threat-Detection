import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

PATH = Path(
    "dataset/multiclass_capture_level_normalized/"
    "benign_capture_diagnostic_full.csv"
)

RANDOM_STATE = 42

TRAIN_PER_KNOWN_CAPTURE = 20000
REFERENCE_PER_KNOWN_CAPTURE = 5000
HELDOUT_TEST_RECORDS = 10000

print("=" * 85)
print("LEAVE-ONE-CAPTURE-OUT BENIGN NOVELTY DETECTION")
print("=" * 85)

df = pd.read_csv(PATH, low_memory=False)

FEATURES = [
    c for c in df.columns
    if c not in ["Label", "SourceCaptureFile"]
]

if len(FEATURES) != 78:
    raise ValueError(f"Expected 78 features, found {len(FEATURES)}")

captures = sorted(df["SourceCaptureFile"].unique())

if len(captures) != 3:
    raise ValueError(f"Expected 3 captures, found {len(captures)}")

print("Records:", f"{len(df):,}")
print("Features:", len(FEATURES))
print("Captures:", captures)

results = []

for experiment_number, heldout_capture in enumerate(captures, start=1):

    print("\n" + "=" * 85)
    print(f"EXPERIMENT {experiment_number}/3")
    print("HELD-OUT:", heldout_capture)
    print("=" * 85)

    known_captures = [
        capture for capture in captures
        if capture != heldout_capture
    ]

    train_parts = []
    reference_parts = []

    for capture_index, capture in enumerate(known_captures):

        group = df[df["SourceCaptureFile"] == capture]

        required = (
            TRAIN_PER_KNOWN_CAPTURE
            + REFERENCE_PER_KNOWN_CAPTURE
        )

        if len(group) < required:
            raise ValueError(
                f"Insufficient records for {capture}: {len(group)}"
            )

        selected = group.sample(
            n=required,
            random_state=RANDOM_STATE + experiment_number * 100
            + capture_index
        )

        train_parts.append(
            selected.iloc[:TRAIN_PER_KNOWN_CAPTURE][FEATURES]
        )

        reference_parts.append(
            selected.iloc[TRAIN_PER_KNOWN_CAPTURE:][FEATURES]
        )

    heldout_group = df[
        df["SourceCaptureFile"] == heldout_capture
    ]

    heldout_sample = heldout_group.sample(
        n=HELDOUT_TEST_RECORDS,
        random_state=RANDOM_STATE + experiment_number * 1000
    )

    X_train = pd.concat(train_parts, ignore_index=True)
    X_reference = pd.concat(reference_parts, ignore_index=True)
    X_heldout = heldout_sample[FEATURES]

    X_test = pd.concat(
        [X_reference, X_heldout],
        ignore_index=True
    )

    y_test = np.concatenate([
        np.zeros(len(X_reference), dtype=int),
        np.ones(len(X_heldout), dtype=int)
    ])

    print("Training records:", f"{len(X_train):,}")
    print("Known reference records:", f"{len(X_reference):,}")
    print("Held-out records:", f"{len(X_heldout):,}")

    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=4
    )

    print("\nFitting Isolation Forest...")
    model.fit(X_train)

    # Higher values represent more anomalous records.
    anomaly_scores = -model.decision_function(X_test)

    auc = roc_auc_score(y_test, anomaly_scores)

    known_scores = anomaly_scores[:len(X_reference)]
    heldout_scores = anomaly_scores[len(X_reference):]

    threshold = np.percentile(known_scores, 95)

    known_detection_rate = np.mean(known_scores > threshold)
    heldout_detection_rate = np.mean(heldout_scores > threshold)

    print("\nRESULTS")
    print(f"ROC-AUC: {auc:.6f}")
    print(f"Known reference mean anomaly score: {known_scores.mean():.6f}")
    print(f"Held-out mean anomaly score:        {heldout_scores.mean():.6f}")
    print(f"Known reference 95th percentile:    {threshold:.6f}")
    print(f"Known reference flagged:            {known_detection_rate:.2%}")
    print(f"Held-out capture flagged:           {heldout_detection_rate:.2%}")

    results.append({
        "HeldOutCapture": heldout_capture,
        "ROC_AUC": auc,
        "KnownMeanScore": known_scores.mean(),
        "HeldoutMeanScore": heldout_scores.mean(),
        "KnownFlagRate": known_detection_rate,
        "HeldoutFlagRate": heldout_detection_rate
    })

results_df = pd.DataFrame(results)

OUTPUT = Path(
    "dataset/multiclass_capture_level_normalized/"
    "leave_one_capture_out_results.csv"
)

results_df.to_csv(OUTPUT, index=False)

print("\n" + "=" * 85)
print("OVERALL RESULTS")
print("=" * 85)

print(results_df.to_string(index=False))

print("\nMean ROC-AUC:", f"{results_df['ROC_AUC'].mean():.6f}")
print("Results saved:", OUTPUT)
print("\nEXPERIMENT COMPLETED")
