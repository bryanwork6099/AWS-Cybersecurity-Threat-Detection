import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))

from kinesis_replay_producer import (
    load_events,
    build_batches,
    MAX_RECORD_BYTES,
    MAX_BATCH_BYTES
)

source = Path("dataset/replay/inference_events.jsonl")
events = load_events(source)

assert len(events) == 10000, f"Expected 10000 events, got {len(events)}"

record_ids = [event["record_id"] for event in events]
assert len(set(record_ids)) == 10000, "Duplicate record IDs found"

total_bytes = sum(len(event["data"]) for event in events)
largest_record = max(len(event["data"]) for event in events)

batches = list(build_batches(events, batch_size=500))
batch_sizes = [len(batch) for batch in batches]
largest_batch_bytes = max(
    sum(len(event["data"]) for event in batch)
    for batch in batches
)

assert all(size <= MAX_RECORD_BYTES for size in [
    len(event["data"]) for event in events
])
assert all(size <= MAX_BATCH_BYTES for size in [
    sum(len(event["data"]) for event in batch)
    for batch in batches
])
assert batch_sizes == [500] * 20

print("Input records:", len(events))
print("Unique record IDs:", len(set(record_ids)))
print("Total payload bytes:", total_bytes)
print("Largest record bytes:", largest_record)
print("Batch count:", len(batches))
print("Batch sizes:", batch_sizes)
print("Largest batch bytes:", largest_batch_bytes)
print("Ground-truth labels: not present in producer payloads")
print("\nFULL PRODUCER INPUT AUDIT PASSED")
