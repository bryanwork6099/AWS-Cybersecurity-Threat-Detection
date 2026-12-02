# CLI Deployment Evidence

`deployment-validation.json` contains a sanitized snapshot of the AWS deployment and runtime validation.

It records:
- Deployment region and capture timestamp
- Kinesis and Lambda pipeline state
- Event source mapping status
- DynamoDB persistence configuration and detection count
- Replay submission and processing totals
- Suspicious detection and processing failure totals

The AWS account ID and identity fields have been excluded.

The full replay contained 10,000 records. The aggregate runtime metrics also include 5 earlier integration-test records, for 10,005 total records received and processed.

No replay payloads or ground-truth labels are included in this evidence directory.
