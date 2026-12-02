# Model Evaluation Evidence

## Overview

This directory contains supporting CSV evidence from the CIC-IDS2017 cybersecurity threat detection experiments.

The files document class-conditional feature behavior, distribution shifts, multiclass class distribution, and differences between training and validation captures.

These artifacts supplement the primary evaluation report and the final locked test results.

## Evidence Files

| File | Description |
|---|---|
| `evidence/class_conditional_feature_analysis.csv` | Compares feature distributions between benign and suspicious traffic. Includes means, medians, percentiles, and Kolmogorovâ€“Smirnov statistics. |
| `evidence/class_conditional_shift.csv` | Examines feature distribution differences between training and validation captures, separated by traffic class. |
| `evidence/feature_distribution_shift.csv` | Measures feature distribution shifts between training and validation captures using KS statistics and Population Stability Index (PSI). |
| `evidence/multiclass_class_distribution.csv` | Records multiclass label distribution across training, validation, and test captures. |
| `evidence/train_validation_capture_comparison.csv` | Compares capture-level binary classification metrics and prediction behavior. |

## Evaluation Methodology

The project uses capture-level partitioning to investigate generalization beyond randomly mixed network-flow records.

The capture assignment is:

- Training: Monday, Tuesday, Wednesday
- Validation: Thursday morning WebAttacks and Thursday afternoon Infiltration
- Test: Friday morning, Friday DDoS, and Friday PortScan

Exact feature-vector overlaps with conflicting labels were investigated and removed across partitions.

The final selected experimental model uses 75 features. Three features were excluded:

- `Bwd Packet Length Std`
- `Packet Length Std`
- `Destination Port`

The classification threshold was selected using validation data and fixed before the final test evaluation.

See `../model_evaluation_report.md` for the detailed evaluation and `../../README.md` for the project overview.

## Important Limitations

1. Training metrics are in-sample metrics and should not be interpreted as independent generalization performance.
2. Distribution-shift statistics are diagnostic indicators, not proof of causation.
3. Feature-distribution samples and class-conditional comparisons have sampling limitations.
4. Attack families are confounded with capture days in this dataset partition. Therefore, capture-level results do not establish controlled generalization to every unseen attack family.
5. The final model has substantially different performance across attack captures. In particular, PortScan recall is very low and Bot detection is unsuccessful at the selected threshold.
6. The model is an experimental research baseline and is not production-ready.

## Reproducibility

The original experiment scripts are maintained in the `models/` directory.

The dataset is excluded from this public repository. Users must obtain CIC-IDS2017 separately and reproduce the preprocessing pipeline before running the experiments.