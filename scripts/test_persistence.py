import os
import sys
from pathlib import Path
from decimal import Decimal
from botocore.exceptions import ClientError

sys.path.insert(0, str(Path("lambda").resolve()))

os.environ["DETECTIONS_TABLE"] = "local-mock-table"
os.environ["DETECTION_TTL_DAYS"] = "3"

import persistence


class FakeTable:
    def __init__(self, behavior="success"):
        self.behavior = behavior
        self.calls = []

    def put_item(self, **kwargs):
        self.calls.append(kwargs)

        if self.behavior == "duplicate":
            raise ClientError(
                {"Error": {"Code": "ConditionalCheckFailedException",
                           "Message": "Duplicate key"}},
                "PutItem"
            )

        if self.behavior == "failure":
            raise ClientError(
                {"Error": {"Code": "ProvisionedThroughputExceededException",
                           "Message": "Simulated write failure"}},
                "PutItem"
            )


sample = {
    "record_id": "cicids2017-test-row-123",
    "source_capture": "Friday-Test-Capture.csv",
    "anomaly_probability": 0.37675017,
    "threshold": 0.11282156,
    "prediction": 1,
    "model_name": "remove_top_3_gain_features"
}


def inject_table(behavior):
    table = FakeTable(behavior)
    persistence._TABLE = table
    return table


# Test 1: successful conditional write
table = inject_table("success")
assert persistence.store_detection(sample) is True
assert len(table.calls) == 1

item = table.calls[0]["Item"]
assert item["record_id"] == sample["record_id"]
assert item["source_capture"] == sample["source_capture"]
assert item["prediction"] == 1
assert isinstance(item["anomaly_probability"], Decimal)
assert item["expires_at"] - item["detected_at"] == 3 * 86400
assert table.calls[0]["ConditionExpression"] == "attribute_not_exists(record_id)"

print("PASS: Conditional write and 3-day TTL")

# Test 2: duplicate
inject_table("duplicate")
assert persistence.store_detection(sample) is True
print("PASS: Duplicate treated as success")

# Test 3: genuine service failure
inject_table("failure")
try:
    persistence.store_detection(sample)
    raise AssertionError("Expected service failure")
except ClientError as error:
    assert error.response["Error"]["Code"] == "ProvisionedThroughputExceededException"

print("PASS: Genuine service failure propagated")

# Test 4: invalid TTL
inject_table("success")
os.environ["DETECTION_TTL_DAYS"] = "0"

try:
    persistence.store_detection(sample)
    raise AssertionError("Expected invalid TTL rejection")
except ValueError:
    pass

print("PASS: Invalid TTL rejected")

persistence._TABLE = None
os.environ.pop("DETECTIONS_TABLE", None)
os.environ.pop("DETECTION_TTL_DAYS", None)

print("\nALL MOCKED PERSISTENCE TESTS PASSED")
