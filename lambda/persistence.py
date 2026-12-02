import json
import os
import time
import logging
from decimal import Decimal

import boto3
from botocore.exceptions import ClientError

LOGGER = logging.getLogger()
_TABLE = None


def _get_table():
    global _TABLE

    table_name = os.environ.get("DETECTIONS_TABLE")
    if not table_name:
        raise RuntimeError("DETECTIONS_TABLE environment variable is required")

    if _TABLE is None:
        region = os.environ.get("AWS_REGION", "ap-southeast-1")
        dynamodb = boto3.resource("dynamodb", region_name=region)
        _TABLE = dynamodb.Table(table_name)

    return _TABLE


def store_detection(result):
    ttl_days = int(os.environ.get("DETECTION_TTL_DAYS", "3"))
    if not 1 <= ttl_days <= 30:
        raise ValueError("DETECTION_TTL_DAYS must be between 1 and 30")

    now = int(time.time())

    item = {
        "record_id": result["record_id"],
        "source_capture": result["source_capture"],
        "anomaly_probability": Decimal(str(result["anomaly_probability"])),
        "threshold": Decimal(str(result["threshold"])),
        "prediction": int(result["prediction"]),
        "model_name": result["model_name"],
        "detected_at": now,
        "expires_at": now + ttl_days * 86400
    }

    try:
        _get_table().put_item(
            Item=item,
            ConditionExpression="attribute_not_exists(record_id)"
        )
        return True

    except ClientError as error:
        code = error.response.get("Error", {}).get("Code")

        if code == "ConditionalCheckFailedException":
            LOGGER.info(json.dumps({
                "event": "duplicate_detection_skipped",
                "record_id": result["record_id"]
            }))
            return True

        raise
