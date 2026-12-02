import sys
import io
import json
import base64
import logging
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path("lambda").resolve()))

import handler

log_output = io.StringIO()
capture = logging.StreamHandler(log_output)
capture.setLevel(logging.INFO)

handler.LOGGER.addHandler(capture)
handler.PERSISTENCE_ENABLED = False

good_payload = {
    "schema_version": "1.0",
    "record_id": "emf-test-record-001",
    "source_capture": "local-test",
    "features": {}
}

good_data = base64.b64encode(
    json.dumps(good_payload).encode("utf-8")
).decode("ascii")

bad_data = base64.b64encode(b"{invalid-json").decode("ascii")

event = {
    "Records": [
        {
            "kinesis": {
                "sequenceNumber": "1001",
                "data": good_data
            }
        },
        {
            "kinesis": {
                "sequenceNumber": "1002",
                "data": bad_data
            }
        }
    ]
}

fake_prediction = {
    "record_id": "emf-test-record-001",
    "source_capture": "local-test",
    "anomaly_probability": 0.95,
    "prediction": 1,
    "threshold": 0.11282156,
    "model_name": "xgboost-cybersecurity-75-features"
}

try:
    with patch.object(
        handler,
        "predict_payload",
        return_value=fake_prediction
    ):
        response = handler.lambda_handler(event, None)
finally:
    handler.LOGGER.removeHandler(capture)

assert response == {
    "batchItemFailures": [
        {"itemIdentifier": "1002"}
    ]
}, response

log_lines = [
    line for line in log_output.getvalue().splitlines()
    if line.strip().startswith("{")
]

summary = None

for line in log_lines:
    parsed = json.loads(line)
    if parsed.get("event") == "batch_summary":
        summary = parsed

assert summary is not None, "Batch summary log not found"
assert summary["_aws"]["CloudWatchMetrics"][0]["Namespace"] == (
    "CICIDS2017/ThreatDetection"
)

metrics = {
    item["Name"]: item
    for item in summary["_aws"]["CloudWatchMetrics"][0]["Metrics"]
}

expected = {
    "RecordsReceived": 2,
    "RecordsProcessed": 1,
    "SuspiciousDetections": 1,
    "RecordsFailed": 1
}

for name, expected_value in expected.items():
    assert name in metrics, f"Missing EMF metric: {name}"
    assert summary[name] == expected_value, (
        f"{name}: expected {expected_value}, got {summary[name]}"
    )
    print(f"PASS: {name} = {expected_value}")

assert summary["Service"] == "KinesisInference"
assert summary["_aws"]["CloudWatchMetrics"][0]["Dimensions"] == [
    ["Service"]
]

print("PASS: CloudWatch namespace and dimensions")
print("PASS: Partial batch failure preserved")
print("\nALL EMF METRICS TESTS PASSED")
