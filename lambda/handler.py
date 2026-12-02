import base64
import json
import logging
import time
import math
import os
from pathlib import Path

import numpy as np
import xgboost as xgb
from persistence import store_detection


# ---------------------------------------------------------
# Configuration and model initialization
# ---------------------------------------------------------

LOGGER = logging.getLogger()
LOGGER.setLevel(logging.INFO)

MODEL_PATH = Path(
    os.environ.get(
        "MODEL_PATH",
        str(Path(__file__).parent / "model.json")
    )
)

METADATA_PATH = Path(
    os.environ.get(
        "METADATA_PATH",
        str(Path(__file__).parent / "model_metadata.json")
    )
)

with METADATA_PATH.open("r", encoding="utf-8") as file:
    METADATA = json.load(file)

MODEL = xgb.Booster()
MODEL.load_model(str(MODEL_PATH))

FEATURE_NAMES = MODEL.feature_names
EXPECTED_FEATURE_COUNT = int(METADATA["feature_count"])
THRESHOLD = float(METADATA["threshold"])
BEST_ITERATION = int(METADATA["best_iteration"])

PERSISTENCE_ENABLED = (
    os.environ.get("PERSISTENCE_ENABLED", "false").lower() == "true"
)

if FEATURE_NAMES is None:
    raise RuntimeError("Model does not contain embedded feature names")

if len(FEATURE_NAMES) != EXPECTED_FEATURE_COUNT:
    raise RuntimeError("Model feature count does not match metadata")

if MODEL.num_features() != EXPECTED_FEATURE_COUNT:
    raise RuntimeError("Unexpected model feature count")

if not math.isfinite(THRESHOLD) or not 0.0 <= THRESHOLD <= 1.0:
    raise RuntimeError("Invalid decision threshold")

LOGGER.info(
    json.dumps({
        "event": "model_initialized",
        "model_file": MODEL_PATH.name,
        "feature_count": EXPECTED_FEATURE_COUNT,
        "threshold": THRESHOLD,
        "best_iteration": BEST_ITERATION
    })
)


# ---------------------------------------------------------
# Event validation
# ---------------------------------------------------------

def validate_event(payload):
    if not isinstance(payload, dict):
        raise ValueError("Event must be a JSON object")

    if payload.get("schema_version") != "1.0":
        raise ValueError("Unsupported schema_version")

    record_id = payload.get("record_id")
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError("record_id must be a non-empty string")

    source_capture = payload.get("source_capture")
    if not isinstance(source_capture, str) or not source_capture.strip():
        raise ValueError("source_capture must be a non-empty string")

    features = payload.get("features")
    if not isinstance(features, dict):
        raise ValueError("features must be a JSON object")

    received_names = set(features.keys())
    expected_names = set(FEATURE_NAMES)

    missing = expected_names - received_names
    extra = received_names - expected_names

    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")

    if extra:
        raise ValueError(f"Unexpected features: {sorted(extra)}")

    values = []

    for name in FEATURE_NAMES:
        value = features[name]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Feature {name!r} must be numeric")

        numeric_value = float(value)

        if not math.isfinite(numeric_value):
            raise ValueError(f"Feature {name!r} is not finite")

        values.append(numeric_value)

    return record_id, source_capture, values


# ---------------------------------------------------------
# Inference
# ---------------------------------------------------------

def predict_payload(payload):
    record_id, source_capture, values = validate_event(payload)

    matrix = xgb.DMatrix(
        np.asarray([values], dtype=np.float64),
        feature_names=FEATURE_NAMES
    )

    probability = float(
        MODEL.predict(
            matrix,
            iteration_range=(0, BEST_ITERATION + 1)
        )[0]
    )

    prediction = int(probability >= THRESHOLD)

    result = {
        "record_id": record_id,
        "source_capture": source_capture,
        "anomaly_probability": probability,
        "prediction": prediction,
        "threshold": THRESHOLD,
        "model_name": METADATA.get("model_name", "unknown")
    }

    return result


# ---------------------------------------------------------
# AWS Lambda Kinesis event handler
# ---------------------------------------------------------


def lambda_handler(event, context):
    records = event.get("Records", [])

    if not isinstance(records, list):
        raise ValueError("Kinesis Records must be a list")

    processed = 0
    suspicious = 0
    failures = []

    for record in records:
        sequence_number = (
            record.get("kinesis", {}).get("sequenceNumber")
        )

        try:
            encoded_data = record["kinesis"]["data"]
            decoded_data = base64.b64decode(
                encoded_data,
                validate=True
            )
            payload = json.loads(decoded_data.decode("utf-8"))

            result = predict_payload(payload)

            if result["prediction"] and PERSISTENCE_ENABLED:
                store_detection(result)

            processed += 1
            suspicious += result["prediction"]

        except Exception:
            LOGGER.exception(
                "Record processing failed; sequence=%s",
                sequence_number
            )

            if sequence_number is not None:
                failures.append({
                    "itemIdentifier": sequence_number
                })
            else:
                raise

    batch_metrics = {
        "event": "batch_summary",
        "received": len(records),
        "processed": processed,
        "suspicious": suspicious,
        "failed": len(failures),
        "_aws": {
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [
                {
                    "Namespace": "CICIDS2017/ThreatDetection",
                    "Dimensions": [["Service"]],
                    "Metrics": [
                        {"Name": "RecordsReceived", "Unit": "Count"},
                        {"Name": "RecordsProcessed", "Unit": "Count"},
                        {"Name": "SuspiciousDetections", "Unit": "Count"},
                        {"Name": "RecordsFailed", "Unit": "Count"}
                    ]
                }
            ]
        },
        "Service": "KinesisInference",
        "RecordsReceived": len(records),
        "RecordsProcessed": processed,
        "SuspiciousDetections": suspicious,
        "RecordsFailed": len(failures)
    }

    LOGGER.info(json.dumps(batch_metrics, allow_nan=False))

    return {
        "batchItemFailures": failures
    }
