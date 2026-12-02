# AWS Deployment and Validation

## 1. Scope

This document describes the temporary portfolio deployment of the CIC-IDS2017-derived XGBoost inference pipeline in AWS Region `ap-southeast-1`.

The deployment validates streaming inference, suspicious-event persistence, and runtime metrics. It is not a production intrusion detection service.

## 2. Architecture

```text
Replay producer
      |
      v
Amazon Kinesis Data Streams
      |
      v
AWS Lambda container
  - XGBoost model inference
  - Batch record handling
  - CloudWatch EMF metrics
      |
      +---- suspicious predictions ----> Amazon DynamoDB
      |
      +---- runtime metrics -----------> Amazon CloudWatch
```

## 3. Deployed components

| Component | Resource |
|---|---|
| Kinesis stream | `cicids2017-threat-stream` |
| Lambda function | `cicids2017-threat-inference` |
| ECR repository | `cicids2017-threat-inference` |
| DynamoDB table | `cicids2017-threat-detections` |
| Lambda IAM role | `cicids2017-threat-lambda-role` |
| CloudWatch log group | `/aws/lambda/cicids2017-threat-inference` |
| CloudWatch namespace | `CICIDS2017/ThreatDetection` |
| Region | `ap-southeast-1` |

## 4. Processing workflow

1. The replay producer reads prepared inference events.
2. Events are submitted to Kinesis in batches.
3. The Lambda event source mapping consumes stream records.
4. The Lambda container loads the exported 75-feature XGBoost model.
5. The handler performs inference.
6. Suspicious predictions are conditionally persisted to DynamoDB.
7. CloudWatch Embedded Metric Format publishes runtime metrics.

Ground-truth labels are excluded from inference payloads.

## 5. Validation results

The full replay contained 10,000 records. An earlier five-record integration test was also performed.

| Metric | Verified result |
|---|---:|
| Full replay submitted | 10,000 |
| Earlier integration test | 5 |
| Total records received | 10,005 |
| Total records processed | 10,005 |
| Suspicious predictions | 1,441 |
| Processing failures | 0 |
| DynamoDB persisted detections | 1,441 |
| Event source mapping | Enabled; last result OK |
| DynamoDB TTL | Enabled (`expires_at`) |

CloudWatch EMF metrics:

- `RecordsReceived`
- `RecordsProcessed`
- `SuspiciousDetections`
- `RecordsFailed`

The DynamoDB scan returned 1,441 persisted detection records.

These are model predictions, not independently confirmed attacks. The counts validate processing and persistence, not ground-truth detection accuracy.

## 6. Model limitations

The locked capture-level test results were:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.822884 |
| Average precision | 0.797314 |
| Precision | 0.924147 |
| Recall | 0.376646 |

Per-capture results showed substantial weaknesses:

- DDoS detection was comparatively strong.
- PortScan recall was approximately 0.475%.
- Bot precision and recall were both zero at the selected threshold.

The model is experimental and is not suitable as a standalone production IDS.

## 7. Container vulnerability findings

The ECR scan of image `v1.0.2` completed with 4 HIGH, 6 MEDIUM, and 1 LOW finding entries.

Some CVEs were reported against both `rpm` and `rpm-libs`. The finding-entry count is therefore not the number of unique CVEs.

The findings were not represented as resolved. The image should not be promoted to production without remediation and a fresh scan.

## 8. Security and operational limitations

- The Kinesis stream used encryption setting `NONE` during this temporary test.
- DynamoDB used on-demand billing and TTL-based expiry.
- IAM runtime permissions were scoped to required stream, table, and logging operations.
- Production alerting and incident-response integration were not implemented.
- This deployment was intended for controlled portfolio validation.

## 9. Evidence

See `evidence/cli/deployment-validation.json` for captured deployment configuration and validation results.

Do not publish AWS credentials, private keys, replay payloads, or ground-truth labels.