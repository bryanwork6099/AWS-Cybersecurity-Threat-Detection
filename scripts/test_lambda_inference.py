import csv
import importlib.util
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "xgboost_cybersecurity_75_features.json"
METADATA_PATH = ROOT / "models" / "xgboost_cybersecurity_75_features_metadata.json"
EVENTS_PATH = ROOT / "dataset" / "replay" / "inference_events.jsonl"
TRUTH_PATH = ROOT / "dataset" / "replay" / "ground_truth.csv"
HANDLER_PATH = ROOT / "lambda" / "handler.py"
LAMBDA_DIR = str(ROOT / "lambda")
if LAMBDA_DIR not in sys.path:
    sys.path.insert(0, LAMBDA_DIR)

required = [MODEL_PATH, METADATA_PATH, EVENTS_PATH, TRUTH_PATH, HANDLER_PATH]
for path in required:
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")

os.environ["MODEL_PATH"] = str(MODEL_PATH)
os.environ["METADATA_PATH"] = str(METADATA_PATH)

spec = importlib.util.spec_from_file_location("inference_handler", HANDLER_PATH)
handler = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = handler
spec.loader.exec_module(handler)

def normalize_label(value):
    text = str(value).strip().upper()
    if text in {"BENIGN", "NORMAL", "0"}:
        return 0
    if text in {"ATTACK", "SUSPICIOUS", "ANOMALY", "1"}:
        return 1
    # CIC-IDS2017 attack-family labels are suspicious in this binary task.
    if text and text != "NONE":
        return 1
    raise ValueError(f"Unrecognized ground-truth label: {value!r}")

truth = {}
with TRUTH_PATH.open("r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    if not reader.fieldnames:
        raise ValueError("Ground-truth CSV has no header")

    columns = {name.strip().lower(): name for name in reader.fieldnames}
    id_column = columns.get("record_id")
    label_column = columns.get("label")

    if not id_column or not label_column:
        raise ValueError(
            f"Expected record_id and Label columns; found {reader.fieldnames}"
        )

    for row in reader:
        record_id = row[id_column].strip()
        if not record_id or record_id in truth:
            raise ValueError(f"Missing or duplicate ground-truth ID: {record_id}")
        truth[record_id] = normalize_label(row[label_column])

if len(truth) != 10000:
    raise ValueError(f"Expected 10,000 ground-truth rows, found {len(truth)}")

tp = fp = tn = fn = 0
seen = set()
capture_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "tn": 0, "fn": 0})
probabilities = []

with EVENTS_PATH.open("r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        if not line.strip():
            continue

        payload = json.loads(line)
        result = handler.predict_payload(payload)

        record_id = result["record_id"]
        if record_id in seen:
            raise ValueError(f"Duplicate inference record: {record_id}")
        seen.add(record_id)

        if record_id not in truth:
            raise ValueError(f"No ground truth for {record_id}")

        actual = truth[record_id]
        predicted = result["prediction"]
        probabilities.append(result["anomaly_probability"])

        if actual == 1 and predicted == 1:
            tp += 1
            capture_stats[result["source_capture"]]["tp"] += 1
        elif actual == 0 and predicted == 1:
            fp += 1
            capture_stats[result["source_capture"]]["fp"] += 1
        elif actual == 0 and predicted == 0:
            tn += 1
            capture_stats[result["source_capture"]]["tn"] += 1
        else:
            fn += 1
            capture_stats[result["source_capture"]]["fn"] += 1

if len(seen) != 10000 or seen != set(truth):
    raise ValueError(
        f"Event/ground-truth mismatch: events={len(seen)}, truth={len(truth)}"
    )

precision = tp / (tp + fp) if tp + fp else 0.0
recall = tp / (tp + fn) if tp + fn else 0.0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
accuracy = (tp + tn) / (tp + tn + fp + fn)

print("\n" + "=" * 72)
print("10,000-RECORD LAMBDA INFERENCE REPLAY")
print("=" * 72)
print("Records processed:", len(seen))
print("Model features:", handler.EXPECTED_FEATURE_COUNT)
print("Frozen threshold:", handler.THRESHOLD)
print("Best iteration:", handler.BEST_ITERATION)
print("\nCONFUSION MATRIX")
print("TP:", tp)
print("FP:", fp)
print("TN:", tn)
print("FN:", fn)
print("\nMETRICS")
print(f"Accuracy:  {accuracy:.6f}")
print(f"Precision: {precision:.6f}")
print(f"Recall:    {recall:.6f}")
print(f"F1:        {f1:.6f}")
print(
    "Probability range:",
    f"{min(probabilities):.8f} to {max(probabilities):.8f}"
)

print("\nCAPTURE-LEVEL RESULTS")
for capture, values in sorted(capture_stats.items()):
    print(capture, values)

# Confirm malformed input is rejected.
valid_payload = json.loads(
    EVENTS_PATH.open("r", encoding="utf-8").readline()
)

for description, mutate in [
    ("missing feature", lambda p: p["features"].pop(next(iter(p["features"])))),
    ("extra feature", lambda p: p["features"].update({"unexpected_feature": 1})),
    ("invalid numeric value", lambda p: p["features"].update({
        next(iter(p["features"])): float("nan")
    })),
    ("invalid schema version", lambda p: p.update({"schema_version": "99.0"})),
]:
    candidate = json.loads(json.dumps(valid_payload))
    mutate(candidate)
    try:
        handler.predict_payload(candidate)
    except (ValueError, TypeError):
        print(f"PASS: rejected {description}")
    else:
        raise AssertionError(f"Handler accepted {description}")

print("\nFULL REPLAY AND INPUT VALIDATION PASSED")
