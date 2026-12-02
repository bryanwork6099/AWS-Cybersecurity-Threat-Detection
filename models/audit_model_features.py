from pathlib import Path

import pandas as pd
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = PROJECT_ROOT / "models" / "xgboost_cybersecurity_model.json"
TRAIN_FILE = PROJECT_ROOT / "dataset" / "processed" / "train.csv"

print("=" * 65)
print("XGBOOST FEATURE IMPORTANCE AUDIT")
print("=" * 65)

model = xgb.XGBClassifier()
model.load_model(str(MODEL_FILE))

# Read only the CSV header to inspect the feature schema.
columns = pd.read_csv(TRAIN_FILE, nrows=0).columns.tolist()
features = [column for column in columns if column != "Label"]

if len(features) != len(model.feature_importances_):
    raise ValueError("Feature count does not match the trained model.")

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_,
})

importance = importance.sort_values(
    "Importance", ascending=False
).reset_index(drop=True)

print("\nTOP 25 MOST IMPORTANT FEATURES")
print(importance.head(25).to_string(index=False))

print("\nBOTTOM 15 LEAST IMPORTANT FEATURES")
print(importance.tail(15).to_string(index=False))

print("\nFEATURE IMPORTANCE SUMMARY")
print(f"Total features: {len(importance)}")
print(f"Non-zero importance: {(importance['Importance'] > 0).sum()}")
print(f"Zero importance: {(importance['Importance'] == 0).sum()}")

print("\nFEATURE AUDIT COMPLETED.")
