import pandas as pd
import xgboost as xgb

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report
)

PATH = Path(
    "dataset/multiclass_capture_level_normalized/"
    "benign_capture_diagnostic_full.csv"
)

df = pd.read_csv(PATH, low_memory=False)

REMOVED = ["Max Packet Length", "min_seg_size_forward"]

FEATURES = [
    c for c in df.columns
    if c not in ["Label", "SourceCaptureFile"] + REMOVED
]

if len(FEATURES) != 76:
    raise ValueError(f"Expected 76 features, found {len(FEATURES)}")

X = df[FEATURES]
encoder = LabelEncoder()
y = encoder.fit_transform(df["SourceCaptureFile"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("=" * 85)
print("76-FEATURE CAPTURE IDENTIFICATION ABLATION")
print("=" * 85)
print("Records:", f"{len(df):,}")
print("Features:", len(FEATURES))
print("Removed:", REMOVED)

model = xgb.XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=4,
    tree_method="hist"
)

print("\nTraining model...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\nRESULTS")
print(f"Accuracy:          {accuracy_score(y_test, predictions):.6f}")
print(f"Balanced accuracy: {balanced_accuracy_score(y_test, predictions):.6f}")
print(f"Macro F1:          {f1_score(y_test, predictions, average='macro'):.6f}")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    predictions,
    target_names=encoder.classes_,
    zero_division=0
))

print("\nTOP 15 FEATURE IMPORTANCES")
for name, importance in sorted(
    zip(FEATURES, model.feature_importances_),
    key=lambda item: item[1],
    reverse=True
)[:15]:
    print(f"{name:35} {importance:.6f}")

print("\nABLATION EXPERIMENT COMPLETED")
