import argparse
import json
import random
import time
from pathlib import Path

MAX_RECORD_BYTES = 1024 * 1024
MAX_BATCH_RECORDS = 500
MAX_BATCH_BYTES = 10 * 1024 * 1024


class ReplayError(RuntimeError):
    pass


def load_events(path):
    events = []

    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise ReplayError(
                    f"Invalid JSON on line {line_number}: {error}"
                ) from error

            record_id = event.get("record_id")
            features = event.get("features")

            if not isinstance(record_id, str) or not record_id:
                raise ReplayError(
                    f"Missing record_id on line {line_number}"
                )

            if not isinstance(features, dict) or len(features) != 75:
                raise ReplayError(
                    f"Expected 75 features on line {line_number}"
                )

            if "Label" in event or "label" in event:
                raise ReplayError(
                    f"Ground-truth label found on line {line_number}"
                )

            data = json.dumps(
                event,
                separators=(",", ":"),
                allow_nan=False
            ).encode("utf-8")

            if len(data) > MAX_RECORD_BYTES:
                raise ReplayError(
                    f"Record {record_id} exceeds the 1 MiB Kinesis limit"
                )

            events.append({
                "record_id": record_id,
                "data": data
            })

    return events


def build_batches(events, batch_size=500):
    if not 1 <= batch_size <= MAX_BATCH_RECORDS:
        raise ValueError("batch_size must be between 1 and 500")

    batch = []
    batch_bytes = 0

    for event in events:
        size = len(event["data"])

        if batch and (
            len(batch) >= batch_size
            or batch_bytes + size > MAX_BATCH_BYTES
        ):
            yield batch
            batch = []
            batch_bytes = 0

        batch.append(event)
        batch_bytes += size

    if batch:
        yield batch


def send_batch(
    client,
    stream_name,
    events,
    max_attempts=5,
    base_delay=0.25,
    sleep_fn=time.sleep,
    jitter_fn=random.random
):
    pending = list(events)
    attempts = 0
    successful = 0

    while pending and attempts < max_attempts:
        attempts += 1

        request_records = [
            {
                "Data": event["data"],
                "PartitionKey": event["record_id"]
            }
            for event in pending
        ]

        response = client.put_records(
            StreamName=stream_name,
            Records=request_records
        )

        results = response.get("Records", [])

        if len(results) != len(pending):
            raise ReplayError(
                "Kinesis response count does not match request count"
            )

        retry_events = []

        for event, result in zip(pending, results):
            if result.get("ErrorCode"):
                retry_events.append(event)
            elif result.get("ShardId") and result.get("SequenceNumber"):
                successful += 1
            else:
                raise ReplayError(
                    "Kinesis returned an incomplete record response"
                )

        pending = retry_events

        if pending and attempts < max_attempts:
            delay = base_delay * (2 ** (attempts - 1))
            delay += jitter_fn() * base_delay
            sleep_fn(delay)

    if pending:
        failed_ids = [event["record_id"] for event in pending[:10]]
        raise ReplayError(
            f"{len(pending)} records remain failed after "
            f"{max_attempts} attempts. Sample IDs: {failed_ids}"
        )

    return {
        "successful": successful,
        "attempts": attempts
    }


def main():
    parser = argparse.ArgumentParser(
        description="Replay prepared CIC-IDS2017 inference events to Kinesis"
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--stream-name", required=True)
    parser.add_argument("--region", default="ap-southeast-1")
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--max-attempts", type=int, default=5)

    args = parser.parse_args()

    events = load_events(args.input)

    if not events:
        raise ReplayError("Input file contains no events")

    import boto3

    client = boto3.client("kinesis", region_name=args.region)

    total_sent = 0
    total_batches = 0

    print(f"Input records: {len(events)}")
    print(f"Stream: {args.stream_name}")
    print(f"Region: {args.region}")
    print("Ground-truth labels: excluded")

    for batch_number, batch in enumerate(
        build_batches(events, args.batch_size),
        start=1
    ):
        result = send_batch(
            client,
            args.stream_name,
            batch,
            max_attempts=args.max_attempts
        )

        total_sent += result["successful"]
        total_batches += 1

        print(json.dumps({
            "batch": batch_number,
            "records": result["successful"],
            "attempts": result["attempts"],
            "total_sent": total_sent
        }))

    print(json.dumps({
        "event": "replay_complete",
        "total_records": total_sent,
        "total_batches": total_batches
    }))


if __name__ == "__main__":
    main()
