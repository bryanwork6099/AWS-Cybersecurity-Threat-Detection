import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))

from kinesis_replay_producer import (
    ReplayError,
    build_batches,
    send_batch,
)


class MockKinesis:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def put_records(self, StreamName, Records):
        self.calls.append(Records)

        if not self.responses:
            raise AssertionError("Unexpected additional Kinesis call")

        return {"Records": self.responses.pop(0)}


def event(record_id):
    return {
        "record_id": record_id,
        "data": ('{"record_id":"' + record_id + '"}').encode()
    }


# Test 1: one failed record is retried, successful record is not resent.
client = MockKinesis([
    [
        {"ShardId": "shardId-000", "SequenceNumber": "123456"},
        {"ErrorCode": "ProvisionedThroughputExceededException"}
    ],
    [{"ShardId": "shardId-000", "SequenceNumber": "123456"}]
])

result = send_batch(
    client,
    "mock-stream",
    [event("record-a"), event("record-b")],
    max_attempts=3,
    sleep_fn=lambda _: None,
    jitter_fn=lambda: 0
)

assert result["successful"] == 2
assert result["attempts"] == 2
assert len(client.calls) == 2
assert len(client.calls[0]) == 2
assert len(client.calls[1]) == 1
assert client.calls[1][0]["PartitionKey"] == "record-b"
print("PASS: Only failed records retried")


# Test 2: persistent failure stops at maximum attempts.
client = MockKinesis([
    [{"ErrorCode": "InternalFailure"}],
    [{"ErrorCode": "InternalFailure"}],
    [{"ErrorCode": "InternalFailure"}]
])

try:
    send_batch(
        client,
        "mock-stream",
        [event("record-fail")],
        max_attempts=3,
        sleep_fn=lambda _: None,
        jitter_fn=lambda: 0
    )
    raise AssertionError("Expected ReplayError")
except ReplayError as error:
    assert "after 3 attempts" in str(error)
    assert len(client.calls) == 3

print("PASS: Retry limit enforced")


# Test 3: batching respects configured batch size.
events = [event(f"record-{i}") for i in range(1201)]
batches = list(build_batches(events, batch_size=500))

assert [len(batch) for batch in batches] == [500, 500, 201]
assert sum(len(batch) for batch in batches) == 1201
print("PASS: Batch sizes 500, 500, 201")


# Test 4: invalid batch size rejected.
for invalid_size in [0, 501]:
    try:
        list(build_batches(events, batch_size=invalid_size))
        raise AssertionError("Invalid batch size accepted")
    except ValueError:
        pass

print("PASS: Invalid batch sizes rejected")

print("\nALL MOCKED KINESIS PRODUCER TESTS PASSED")
