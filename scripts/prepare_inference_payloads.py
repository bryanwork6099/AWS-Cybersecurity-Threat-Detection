import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPLAY_DIR = ROOT / "dataset" / "replay"
METADATA_PATH = ROOT / "models" / "xgboost_cybersecurity_75_features_metadata.json"

SOURCE = REPLAY_DIR / "replay_10000.csv"
EVENTS_OUTPUT = REPLAY_DIR / "inference_events.jsonl"
GROUND_TRUTH_OUTPUT = REPLAY_DIR / "ground_truth.csv"


def main():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    features = metadata["feature_order"]

    df = pd.read_csv(SOURCE)

    if len(df) != 10000:
        raise ValueError("Expected exactly 10,000 replay records")

    if len(features) != 75:
        raise ValueError("Expected exactly 75 features")

    if df["record_id"].duplicated().any():
        raise ValueError("Duplicate record IDs detected")

    # Ground truth remains in a separate file and is not serialized
    # into the inference event stream.
    ground_truth = df[
        ["record_id", "SourceCaptureFile", "Label"]
    ].copy()

    ground_truth.to_csv(GROUND_TRUTH_OUTPUT, index=False)

    event_count = 0

    with EVENTS_OUTPUT.open("w", encoding="utf-8", newline="\n") as output:
        for _, row in df.iterrows():
            feature_values = {}

            for feature in features:
                value = row[feature]

                if pd.isna(value):
                    raise ValueError(
                        f"Missing feature value: {row['record_id']} / {feature}"
                    )

                numeric_value = float(value)

                if not math.isfinite(numeric_value):
                    raise ValueError(
                        f"Non-finite feature value: {row['record_id']} / {feature}"
                    )

                feature_values[feature] = numeric_value

            event = {
                "schema_version": "1.0",
                "record_id": str(row["record_id"]),
                "source_capture": str(row["SourceCaptureFile"]),
                "features": feature_values,
            }

            output.write(json.dumps(event, separators=(",", ":")) + "\n")
            event_count += 1

    if event_count != 10000:
        raise ValueError("Incorrect number of inference events")

    # Re-read the first and last events to validate serialization.
    with EVENTS_OUTPUT.open("r", encoding="utf-8") as source:
        first_event = json.loads(source.readline())

        last_line = None
        for line in source:
            if line.strip():
                last_line = line

    if last_line is None:
        raise ValueError("Could not read final event")

    last_event = json.loads(last_line)

    for event in (first_event, last_event):
        if set(event) != {
            "schema_version", "record_id", "source_capture", "features"
        }:
            raise ValueError("Unexpected inference event envelope")

        if len(event["features"]) != 75:
            raise ValueError("Inference event does not contain 75 features")

        if "Label" in event or "ground_truth" in event:
            raise ValueError("Ground truth leaked into inference event")

    if len(ground_truth) != event_count:
        raise ValueError("Ground truth count mismatch")

    print("=" * 75)
    print("SEPARATED REPLAY PAYLOAD PREPARATION")
    print("=" * 75)
    print("Inference events:", event_count)
    print("Features per event:", len(features))
    print("Ground-truth records:", len(ground_truth))
    print("Labels in inference events: NO")
    print("Ground truth stored separately: YES")
    print("First event schema: VERIFIED")
    print("Last event schema: VERIFIED")
    print("Inference JSONL size (MB):", round(
        EVENTS_OUTPUT.stat().st_size / (1024 * 1024), 2
    ))
    print("Ground-truth CSV size (KB):", round(
        GROUND_TRUTH_OUTPUT.stat().st_size / 1024, 2
    ))
    print("Inference output:", EVENTS_OUTPUT)
    print("Ground-truth output:", GROUND_TRUTH_OUTPUT)
    print("\nSEPARATED PAYLOAD PREPARATION PASSED")


if __name__ == "__main__":
    main()
