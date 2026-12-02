# AWS Cybersecurity Threat Detection

An experimental network threat detection platform using machine learning and AWS security services.

**Project status:** Dataset preparation and initial machine-learning evaluation completed. AWS architecture and deployment remain planned work.

## 1. Project Objectives

- Analyze network-flow records for suspicious behavior.
- Distinguish benign traffic from potentially malicious traffic.
- Evaluate model generalization across independent capture sessions.
- Investigate machine-learning weaknesses under distribution shift.
- Develop a foundation for cloud-based security monitoring.

## 2. Technology Stack

### Machine Learning
- Python 3.15.2
- XGBoost 3.4.1
- Pandas
- NumPy
- Scikit-learn
- CIC-IDS2017

### Planned AWS Services
- Amazon S3 — dataset and model artifact storage
- Amazon Kinesis — telemetry ingestion
- AWS Lambda — event-driven processing
- Amazon DynamoDB — detection results
- Amazon EventBridge — event routing
- Amazon CloudWatch — monitoring and alarms
- Amazon SNS — security notifications
- AWS IAM — access control

These AWS services are proposed components, not currently deployed infrastructure.

## 3. Dataset

The project uses CIC-IDS2017 from the Canadian Institute for Cybersecurity.

| Property | Value |
|---|---:|
| Original CSV files | 8 |
| Original records | 2,830,743 |
| Network features | 78 |
| Classification labels | 1 |

Attack categories include DoS, DDoS, PortScan, Bot, FTP/SSH-Patator, web attacks, Infiltration, and Heartbleed.

### Preprocessing

The pipeline includes:
1. Column-name normalization.
2. Numeric feature conversion.
3. Infinite and invalid-value handling.
4. Duplicate removal.
5. Binary label conversion.
6. Original attack-label preservation for multiclass experiments.
7. Label normalization.
8. Capture-level partitioning.
9. Cross-partition conflicting feature-vector removal.
10. Dataset integrity validation.

The original raw dataset was preserved separately.

See [Dataset Quality Assessment](documentation/dataset-quality-report.md).

## 4. Capture-Level Evaluation

Random row-level splitting can produce overly optimistic metrics when related traffic records occur in multiple partitions.

A separate capture-level split was therefore prepared:

| Partition | Capture sessions |
|---|---|
| Training | Monday, Tuesday, Wednesday |
| Validation | Thursday morning WebAttacks, Thursday afternoon Infiltration |
| Test | Friday morning Bot, Friday DDoS, Friday PortScan |

### Final dataset sizes

| Partition | Records |
|---|---:|
| Training | 1,502,864 |
| Validation | 401,822 |
| Test | 614,848 |
| **Total** | **2,519,534** |

A total of 632 conflicting feature hashes were identified. All occurrences were removed. Final integrity validation found zero remaining exact feature overlaps across partitions.

This does not establish the absence of every possible form of data leakage or capture-related confounding.

## 5. Machine Learning Results

The selected experimental model is an XGBoost binary classifier using 75 features.

The following three high-gain features were excluded during ablation:
- Bwd Packet Length Std
- Packet Length Std
- Destination Port

The classification threshold was selected using validation data and frozen before final test evaluation.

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

### Interpretation

The model performed strongly on DDoS traffic but detected very few PortScan records and no Bot records at the selected threshold.

Overall test recall was approximately 37.66%.

The suspicious-traffic prevalence differs substantially between validation and test datasets. Average precision values across these partitions are therefore not directly comparable.

**The current model is experimental and is not production-ready as a general-purpose intrusion detection system.**

See [Model Evaluation Report](documentation/model_evaluation_report.md) for detailed experiments, ablation results, confusion matrices, and limitations.

## 6. Proposed AWS Architecture

The planned pipeline will investigate:

```text
Network Telemetry
       |
       v
Amazon Kinesis
       |
       v
AWS Lambda
       |
       v
Feature Processing
       |
       v
Threat Detection Model
       |
       +-------------------+
       |                   |
       v                   v
   DynamoDB             CloudWatch
       |                   |
       v                   v
  EventBridge          CloudWatch Alarms
       |                   |
       +---------+---------+
                 |
                 v
              Amazon SNS
                 |
                 v
        Security Notification
```

This is a proposed architecture, not a deployed environment. The current model's limitations must be addressed before operational use.

## 7. Security Considerations

The planned implementation will consider:
- Least-privilege IAM policies.
- Encryption at rest and in transit.
- Secure model and dataset storage.
- Centralized logging and monitoring.
- Detection-event retention and traceability.
- Alerting and false-positive management.
- Cost-aware serverless processing.
- Validation of model outputs before operational use.

## 8. Project Structure

```text
AWS-Cybersecurity-Threat-Detection/
├── dataset/
│   ├── raw/
│   ├── processed/
│   ├── capture_level/
│   ├── capture_level_cleaned/
│   ├── multiclass_capture_level/
│   └── multiclass_capture_level_normalized/
├── models/
│   ├── prepare_capture_level_dataset.py
│   ├── train_capture_level_xgboost.py
│   ├── run_feature_ablation.py
│   ├── run_feature_ablation_thresholds.py
│   ├── run_final_locked_test.py
│   └── final_locked_test_results.json
├── documentation/
│   ├── dataset-quality-report.md
│   └── model_evaluation_report.md
└── README.md
```

This is a logical overview; the actual project structure may evolve.

## 9. Project Status

| Workstream | Status |
|---|---|
| Dataset acquisition and inspection | Completed |
| Data quality assessment | Completed |
| Binary preprocessing | Completed |
| Multiclass label reconstruction | Completed |
| Capture-level partitioning | Completed |
| Dataset integrity validation | Completed |
| Random-split baseline | Completed |
| Capture-level baseline | Completed |
| Feature ablation | Completed |
| Validation threshold selection | Completed |
| Locked test evaluation | Completed |
| Dataset documentation | Completed |
| Model evaluation documentation | Completed |
| AWS architecture implementation | Planned |
| Cloud deployment and integration testing | Planned |
| Operational monitoring and alerting | Planned |

## 10. Future Improvements

1. Investigate complementary anomaly-detection methods.
2. Improve PortScan and Bot detection.
3. Evaluate on additional independent network datasets.
4. Assess false-positive rates under realistic traffic distributions.
5. Design a scalable AWS telemetry ingestion pipeline.
6. Implement secure model deployment and inference.
7. Integrate monitoring, alerting, and detection-result aggregation.
8. Perform cloud security and cost validation.

## 11. Disclaimer

This is an educational and portfolio-oriented cybersecurity engineering experiment.

CIC-IDS2017 is a benchmark dataset. Its results do not establish detection effectiveness on live enterprise networks or guarantee detection of previously unseen attacks.

The current model should not be used as the sole security control in a production environment.