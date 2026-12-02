import sys
from pathlib import Path

sys.path.insert(0, str(Path("scripts").resolve()))

from kinesis_replay_producer import ReplayError, send_batch


class MockKinesis:
    def put_records(self, StreamName, Records):
        return {"Records": [{}]}


event = {
    "record_id": "malformed-response-test",
    "data": b'{"record_id":"malformed-response-test"}'
}

client = MockKinesis()

try:
    send_batch(
        client,
        "mock-stream",
        [event],
        max_attempts=1,
        sleep_fn=lambda _: None,
        jitter_fn=lambda: 0
    )
    raise AssertionError("Incomplete response was incorrectly accepted")
except ReplayError as error:
    assert "incomplete record response" in str(error)
    print("PASS: Incomplete Kinesis success response rejected")

print("\nMALFORMED RESPONSE TEST PASSED")
