# AWS Cybersecurity Threat Detection

An end-to-end cybersecurity machine-learning and AWS streaming inference project using the CIC-IDS2017 dataset, XGBoost, Amazon Kinesis Data Streams, AWS Lambda, Amazon DynamoDB, Amazon ECR, and Amazon CloudWatch.

The project explores how network traffic can be analyzed using machine learning and how suspicious predictions can be processed and persisted through a serverless AWS architecture.

**Project status:** Capture-level machine-learning evaluation completed. AWS inference pipeline deployed and validated with a 10,000-record replay, plus an earlier five-record integration test. This is an experimental portfolio project, not a production-ready intrusion detection system.

---

## 1. Project Objectives

The objectives are to:

- Prepare and validate network intrusion detection data.
- Build a binary machine-learning classifier for suspicious traffic detection.
- Evaluate model generalization using capture-level dataset partitioning.
- Export a model suitable for containerized inference.
- Stream inference events through Amazon Kinesis.
- Perform real-time inference using AWS Lambda.
- Persist suspicious predictions in Amazon DynamoDB.
- Monitor ingestion and inference processing through Amazon CloudWatch.
- Demonstrate security-conscious AWS deployment and operational validation.

## 2. Technology Stack

| Category | Technology |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | XGBoost |
| Dataset | CIC-IDS2017 |
| Streaming ingestion | Amazon Kinesis Data Streams |
| Serverless inference | AWS Lambda |
| Container registry | Amazon ECR |
| Persistence | Amazon DynamoDB |
| Monitoring | Amazon CloudWatch |
| Runtime metrics | CloudWatch Embedded Metric Format |
| Containerization | Docker |
| Cloud platform | Amazon Web Services |
| Automation | AWS CLI, PowerShell |

## 3. Dataset

The project uses the CIC-IDS2017 benchmark dataset.

Dataset characteristics:

- Eight original CSV files.
- Approximately 2,830,743 raw records.
- 78 network traffic features and a label column.
- Benign and malicious network traffic.
- Multiple attack categories, including DDoS, PortScan, Bot, Web Attacks, and Infiltration.

### Capture-level partitioning

To reduce capture-related data leakage, the dataset was divided according to capture periods rather than randomly splitting individual rows.

| Partition | Capture periods |
|---|---|
| Training | Monday, Tuesday, Wednesday |
| Validation | Thursday morning WebAttacks and Thursday afternoon Infiltration |
| Test | Friday morning Bot, Friday DDoS, Friday PortScan |

Cleaned partition sizes:

| Partition | Records |
|---|---:|
| Training | 1,502,864 |
| Validation | 401,822 |
| Test | 614,848 |

A total of 632 conflicting feature hashes across partitions were investigated and removed. No remaining exact feature overlaps were found after the cleaning process.

This does not establish the absence of every possible form of data leakage or capture-related confounding.

See [Dataset Quality Report](documentation/dataset-quality-report.md) for the detailed methodology.

## 4. Machine Learning Model

The selected experimental model is an XGBoost binary classifier using 75 network traffic features.

The following three features were excluded during feature ablation:

- `Bwd Packet Length Std`
- `Packet Length Std`
- `Destination Port`

The classification threshold was selected using validation data and frozen before final test evaluation.

The deployment model was trained using the training and validation partitions. The locked test partition was not used to train the deployment model.

Model artifacts:

- `models/xgboost_cybersecurity_75_features.json`
- `models/xgboost_cybersecurity_75_features_metadata.json`

### Locked test results

| Metric | Result |
|---|---:|
| ROC-AUC | 0.822884 |
| Average precision | 0.797314 |
| Precision | 0.924147 |
| Recall | 0.376646 |
| F1-score | 0.535175 |
| F2-score | 0.427273 |
| Accuracy | 0.765799 |

### Per-capture results

| Test capture | ROC-AUC | Average precision | Precision | Recall |
|---|---:|---:|---:|---:|
| Friday DDoS | 0.979142 | 0.984680 | 0.953707 | 0.644221 |
| Friday PortScan | 0.624509 | 0.635229 | 0.270886 | 0.004749 |
| Friday morning Bot | 0.857247 | 0.048768 | 0 | 0 |

### Model interpretation and limitations

The model performed comparatively well on DDoS traffic but detected very few PortScan records and no Bot records at the selected threshold.

Overall test recall was approximately 37.66%.

The suspicious-traffic prevalence differs substantially between validation and test datasets. Average precision values across these partitions are therefore not directly comparable.

A random row split produced substantially inflated results because of capture-related leakage risk. Those results are not used as evidence of generalization.

**The current model is experimental and is not production-ready as a general-purpose intrusion detection system.**

See [Model Evaluation Report](documentation/model_evaluation_report.md) for detailed experiments, ablation results, confusion matrices, and limitations.

## 5. AWS Deployment Architecture

The project includes a deployed streaming inference pipeline.

### Architecture

```text
                Inference Events
                       |
                       v
             Amazon Kinesis Data
                  Streams
                       |
                       v
                AWS Lambda
             Container Runtime
                       |
             +---------+---------+
             |                   |
             v                   v
       XGBoost Model       CloudWatch EMF
         Inference             Metrics
             |
       Suspicious Result
             |
             v
          DynamoDB
       Detection Records
             |
             v
        TTL Expiration
          (3 Days)
```

### Deployed AWS components

| Component | Resource |
|---|---|
| AWS Region | `ap-southeast-1` |
| Kinesis stream | `cicids2017-threat-stream` |
| Lambda function | `cicids2017-threat-inference` |
| ECR repository | `cicids2017-threat-inference` |
| DynamoDB table | `cicids2017-threat-detections` |
| Lambda IAM role | `cicids2017-threat-lambda-role` |
| CloudWatch log group | `/aws/lambda/cicids2017-threat-inference` |
| CloudWatch namespace | `CICIDS2017/ThreatDetection` |

### Inference workflow

1. The replay producer reads prepared inference events.
2. Events are submitted to Amazon Kinesis Data Streams.
3. The Lambda event source mapping consumes stream records.
4. The Lambda container loads the exported XGBoost model.
5. The handler performs inference using the 75-feature model.
6. Suspicious predictions are conditionally persisted to DynamoDB.
7. CloudWatch Embedded Metric Format publishes runtime metrics.
8. DynamoDB TTL expires stored detection records after the configured retention period.

Ground-truth labels are excluded from inference payloads.

## 6. AWS Deployment Validation

The deployed pipeline was validated using a 10,000-record replay.

An earlier five-record integration test was also performed.

### Runtime validation results

| Validation | Result |
|---|---:|
| Full replay submitted | 10,000 |
| Earlier integration test | 5 |
| Total records received | 10,005 |
| Total records processed | 10,005 |
| Suspicious predictions | 1,441 |
| Processing failures | 0 |
| DynamoDB persisted detections | 1,441 |
| Kinesis event source mapping | Enabled |
| Last processing result | `OK` |
| DynamoDB table status | `ACTIVE` |
| DynamoDB billing mode | `PAY_PER_REQUEST` |
| DynamoDB TTL | Enabled |

The CloudWatch metrics verified were:

- `RecordsReceived`
- `RecordsProcessed`
- `SuspiciousDetections`
- `RecordsFailed`

The DynamoDB scan returned 1,441 persisted detection records, matching the suspicious-detection metric.

The cumulative CloudWatch totals include both the 10,000-record replay and the earlier five-record integration test.

**Important:** The 1,441 suspicious predictions are model outputs, not independently confirmed malicious events. These counts validate pipeline processing and persistence, not ground-truth detection accuracy.

Deployment evidence is available in:

- `evidence/cli/deployment-validation.json`
- `evidence/cli/README.md`
- [AWS Deployment and Validation](documentation/aws-deployment-and-validation.md)

## 7. Security Considerations

The project incorporates several security and operational practices:

- Scoped IAM permissions for the Lambda runtime.
- Dedicated IAM execution role.
- Container image stored in Amazon ECR.
- Immutable ECR image tags.
- ECR image scanning enabled.
- DynamoDB conditional writes to handle duplicate detections.
- DynamoDB TTL for automatic record expiration.
- CloudWatch centralized logging.
- CloudWatch EMF runtime metrics.
- Partial batch failure reporting for Kinesis event processing.
- Bounded retry behavior in the replay producer.
- Exclusion of ground-truth labels from inference payloads.

### Known deployment limitations

The temporary deployment used the following settings:

- Kinesis stream encryption setting was `NONE`.
- DynamoDB used on-demand billing.
- Detection records were configured for three-day TTL.
- Production alerting and incident-response integration were not implemented.
- The deployment was intended for controlled portfolio validation.

These limitations must be addressed before any production deployment.

### Container vulnerability findings

The ECR scan of image `v1.0.2` completed with:

| Severity | Finding entries |
|---|---:|
| HIGH | 4 |
| MEDIUM | 6 |
| LOW | 1 |

Some findings were reported against both `rpm` and `rpm-libs`, so the finding-entry count is not the same as the number of unique CVEs.

The findings were not represented as resolved. The image was used only for temporary controlled validation and should not be promoted to production without remediation and a fresh scan.

## 8. Project Structure

```text
AWS-Cybersecurity-Threat-Detection/
|
+-- dataset/
|   +-- raw/
|   +-- processed/
|   +-- capture_level/
|   +-- capture_level_cleaned/
|   +-- multiclass_capture_level/
|   +-- multiclass_capture_level_normalized/
|   +-- replay/
|
+-- models/
|   +-- prepare_capture_level_dataset.py
|   +-- train_capture_level_xgboost.py
|   +-- run_feature_ablation.py
|   +-- run_feature_ablation_thresholds.py
|   +-- run_final_locked_test.py
|   +-- export_final_75_feature_model.py
|   +-- xgboost_cybersecurity_75_features.json
|   +-- xgboost_cybersecurity_75_features_metadata.json
|
+-- lambda/
|   +-- Dockerfile
|   +-- handler.py
|   +-- persistence.py
|   +-- requirements.txt
|   +-- model.json
|   +-- model_metadata.json
|
+-- scripts/
|   +-- kinesis_replay_producer.py
|   +-- prepare_inference_payloads.py
|   +-- test_lambda_inference.py
|   +-- test_persistence.py
|   +-- test_kinesis_replay_producer.py
|   +-- test_kinesis_malformed_response.py
|   +-- test_emf_metrics.py
|
+-- documentation/
|   +-- dataset-quality-report.md
|   +-- model_evaluation_report.md
|   +-- aws-deployment-and-validation.md
|   +-- evaluation/
|
+-- evidence/
|   +-- cli/
|       +-- README.md
|       +-- deployment-validation.json
|
+-- README.md
```

The structure above is a logical overview. Additional scripts and supporting files may exist.

Replay payloads, ground-truth labels, temporary test events, local credentials, and private configuration should not be committed to the public repository.

## 9. Future Improvements

1. Improve PortScan and Bot detection.
2. Investigate complementary anomaly-detection methods.
3. Evaluate on additional independent network datasets.
4. Assess false-positive rates under realistic traffic distributions.
5. Evaluate model calibration and threshold selection under changing traffic prevalence.
6. Improve container vulnerability remediation and scanning.
7. Enable encryption for streaming data.
8. Implement production-grade alerting and incident-response integration.
9. Introduce model versioning and controlled deployment.
10. Perform further AWS cost and security validation.

## 10. Disclaimer

This is an educational and portfolio-oriented cybersecurity engineering experiment.

CIC-IDS2017 is a benchmark dataset. Its results do not establish detection effectiveness on live enterprise networks or guarantee detection of previously unseen attacks.

The AWS deployment demonstrates a working streaming inference and persistence workflow, but it does not establish production readiness.

The current model should not be used as the sole security control in a production environment.
