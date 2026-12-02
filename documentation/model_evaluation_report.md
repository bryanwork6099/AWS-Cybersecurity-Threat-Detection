# CIC-IDS2017 Machine Learning Evaluation Report

## 1. Executive Summary

This report documents the development and evaluation of an XGBoost-based network intrusion detection model using the CIC-IDS2017 dataset.

The project investigated whether a supervised binary classifier could distinguish benign network flows from suspicious flows when training and evaluation data originated from different capture days.

The initial random row-split experiment achieved exceptionally high metrics. However, capture-level evaluation exposed substantial generalization problems.

Feature ablation subsequently improved validation performance. The selected 75-feature model achieved the following locked test results:

| Metric | Test result |
|---|---:|
| ROC-AUC | 0.822884 |
| Average precision | 0.797314 |
| Precision | 0.924147 |
| Recall | 0.376646 |
| F1 | 0.535175 |
| F2 | 0.427273 |
| Accuracy | 0.765799 |

The model performed strongly on DDoS traffic but poorly on PortScan and Bot traffic.

**Conclusion:** The selected model is an experimental detector, not a production-ready general-purpose intrusion detection system.

---

## 2. Dataset

Dataset: CIC-IDS2017

The dataset contains network-flow records generated from multiple capture sessions.

The original dataset contained approximately 2.83 million records and 78 network-flow features, plus the attack label.

The project performed numeric conversion, invalid-value handling, duplicate removal, label normalization, and integrity checks.

### 2.1 Capture-level partitioning

| Partition | Capture sessions |
|---|---|
| Training | Monday, Tuesday, Wednesday |
| Validation | Thursday morning WebAttacks, Thursday afternoon Infiltration |
| Test | Friday morning, Friday DDoS, Friday PortScan |

The purpose of this split was to evaluate generalization across capture sessions rather than relying exclusively on randomly distributed rows.

### 2.2 Cleaned partition sizes

| Partition | Records |
|---|---:|
| Training | 1,502,864 |
| Validation | 401,822 |
| Test | 614,848 |
| Total | 2,519,534 |

### 2.3 Cross-partition duplicate conflict handling

An audit identified 632 feature hashes appearing across partitions with conflicting binary labels.

All occurrences of those hashes were removed.

| Partition | Records removed |
|---|---:|
| Training | 66 |
| Validation | 613 |
| Test | 585 |
| Total | 1,264 |

The final integrity checks reported zero remaining cross-partition exact feature overlaps.

This check addresses exact feature-vector overlap; it does not establish the absence of every possible form of data leakage.

---

## 3. Initial Binary Classification Baseline

The first XGBoost experiment used a random stratified row split.

### 3.1 Baseline test metrics

| Metric | Result |
|---|---:|
| Accuracy | 0.999230 |
| Precision | 0.996951 |
| Recall | 0.998497 |
| F1 | 0.997723 |
| ROC-AUC | 0.999981 |

These results were exceptionally high but were not accepted as sufficient evidence of real-world generalization.

The random split could distribute highly related traffic records across training and evaluation partitions.

The subsequent capture-level evaluation was therefore treated as a more meaningful generalization test.

---

## 4. Capture-Level Baseline

The capture-level training partition contained 1,502,864 records.

The validation partition contained 401,822 records, including 2,179 suspicious records.

The original 78-feature model produced:

| Metric | Validation result |
|---|---:|
| ROC-AUC | 0.887964 |
| Average precision | 0.086588 |
| Precision | 0.099863 |
| Recall | 0.906379 |
| F1 | 0.179905 |
| F2 | 0.346576 |

At the default probability threshold of 0.5, the model classified all validation records as benign.

The threshold was subsequently optimized using validation data.

---

## 5. Feature Importance and Ablation

The original capture-level model showed concentrated reliance on certain features.

The most influential feature by gain was:

- Bwd Packet Length Std: 49.024% of total gain importance.

This observation motivated controlled feature-ablation experiments.

### 5.1 Ablation comparison

| Experiment | Features | ROC-AUC | Average precision |
|---|---:|---:|---:|
| Original baseline | 78 | 0.887964 | 0.086588 |
| Remove Bwd Packet Length Std | 77 | 0.965545 | 0.246539 |
| Remove top three gain features | 75 | 0.942907 | 0.271329 |

The three removed features in the final experiment were:

1. Bwd Packet Length Std
2. Packet Length Std
3. Destination Port

The 75-feature model achieved the best validation average precision and F1.

### 5.2 Validation threshold selection

Each experiment was evaluated using its own validation-optimized threshold.

| Experiment | Selected threshold | F1 | F2 |
|---|---:|---:|---:|
| Original baseline | 0.10427509 | 0.179905 | 0.346576 |
| Remove one feature | 0.06904621 | 0.433314 | 0.616849 |
| Remove three features | 0.11282156 | 0.465623 | 0.633154 |

The selected model was the 75-feature experiment.

Its threshold of 0.11282156 was frozen before the final test evaluation.

Threshold optimization was performed on validation data only.

---

## 6. Locked Test Evaluation

The selected model was retrained using the training partition, with validation data used for early stopping.

The test partition was not used for training, feature selection, or threshold selection.

### 6.1 Selected model configuration

| Property | Value |
|---|---|
| Algorithm | XGBoost binary classifier |
| Selected features | 75 |
| Removed features | Three high-gain features |
| Best boosting iteration | 5 |
| Probability threshold | 0.11282156 |
| Training random seed | 42 |
| Training time | 14.63 seconds |

### 6.2 Overall test dataset

| Category | Records |
|---|---:|
| Benign | 394,758 |
| Suspicious | 220,090 |
| Total | 614,848 |
| Suspicious prevalence | 35.795839% |

### 6.3 Overall test metrics

| Metric | Result |
|---|---:|
| ROC-AUC | 0.822884 |
| Average precision | 0.797314 |
| Precision | 0.924147 |
| Recall | 0.376646 |
| F1 | 0.535175 |
| F2 | 0.427273 |
| Accuracy | 0.765799 |

### 6.4 Confusion matrix

| | Predicted benign | Predicted suspicious |
|---|---:|---:|
| Actual benign | 387,954 | 6,804 |
| Actual suspicious | 137,194 | 82,896 |

The model produced high precision but missed a substantial proportion of suspicious traffic.

Overall recall was 37.66%.

---

## 7. Per-Capture Test Performance

The test partition contained three Friday capture sessions.

### 7.1 DDoS capture

| Metric | Result |
|---|---:|
| Records | 223,076 |
| Suspicious records | 128,012 |
| ROC-AUC | 0.979142 |
| Average precision | 0.984680 |
| Precision | 0.953707 |
| Recall | 0.644221 |
| F1 | 0.768993 |
| F2 | 0.688934 |

Confusion matrix:

- TP: 82,468
- FP: 4,003
- FN: 45,544
- TN: 91,061

The model demonstrated strong ranking and useful detection performance on this capture.

### 7.2 PortScan capture

| Metric | Result |
|---|---:|
| Records | 211,684 |
| Suspicious records | 90,130 |
| ROC-AUC | 0.624509 |
| Average precision | 0.635229 |
| Precision | 0.270886 |
| Recall | 0.004749 |
| F1 | 0.009334 |
| F2 | 0.005910 |

Confusion matrix:

- TP: 428
- FP: 1,152
- FN: 89,702
- TN: 120,402

The model failed to detect most PortScan records at the selected validation threshold.

### 7.3 Friday morning Bot capture

| Metric | Result |
|---|---:|
| Records | 180,088 |
| Suspicious records | 1,948 |
| ROC-AUC | 0.857247 |
| Average precision | 0.048768 |
| Precision | 0 |
| Recall | 0 |
| F1 | 0 |

Confusion matrix:

- TP: 0
- FP: 1,649
- FN: 1,948
- TN: 176,491

Although the ranking metric suggests some discrimination, no Bot records crossed the selected threshold.

The Bot capture therefore represents a serious operating-threshold limitation.

---

## 8. Interpretation and Limitations

### 8.1 Capture and attack-family confounding

Training attack families were concentrated in particular capture sessions.

Several attack families in the validation and test partitions did not appear in training.

This means the model was evaluated under a meaningful distribution shift, but attack-family generalization and capture-specific behavior cannot be completely separated.

### 8.2 Unequal test prevalence

Validation suspicious prevalence was approximately 0.542%, while test suspicious prevalence was approximately 35.796%.

Consequently, overall average precision values across these partitions are not directly comparable.

Average precision depends on class prevalence.

Per-capture metrics provide important additional context.

### 8.3 Limited attack-family coverage

The model was trained as a binary classifier.

It does not identify individual attack families.

Its results do not establish reliable detection of unknown attacks generally.

### 8.4 Small Infiltration sample

The validation Infiltration capture contained only 36 suspicious records.

Its metrics are unstable and should not be treated as definitive evidence of Infiltration detection performance.

### 8.5 Threshold limitations

The threshold was selected on validation data and applied unchanged to test data.

The test results must not be used to retrospectively select a better threshold and then report the resulting metrics as independent test performance.

### 8.6 Dataset limitations

CIC-IDS2017 is a benchmark dataset.

Results on this dataset do not establish performance on live enterprise networks, modern encrypted traffic, or different network environments.

---

## 9. Recommended Next Architecture

The results suggest that a single supervised binary classifier is insufficient for the intended general-purpose detection objective.

A future architecture should investigate:

1. A supervised detector for traffic patterns represented in training.
2. An anomaly-detection component for potentially unfamiliar traffic.
3. An explicit uncertain or unknown classification outcome.
4. Attack-family-specific evaluation.
5. Additional datasets and independent capture environments.
6. Alert aggregation and analyst review to control false positives.

The anomaly-detection component must itself be evaluated independently; it should not be assumed to solve the PortScan or Bot detection problem.

---

## 10. Final Conclusion

The project successfully established a reproducible capture-level machine-learning evaluation process.

The investigation identified weaknesses that would have been hidden by a random row split.

Feature ablation improved validation ranking and classification performance. However, the locked test evaluation exposed substantial differences between DDoS, PortScan, and Bot detection.

The selected 75-feature model is a useful experimental baseline for further research, particularly for DDoS detection.

It is not suitable for deployment as a standalone general-purpose intrusion detection system in its current state.

The next engineering phase should focus on a defensible multi-component detection architecture, measurable security controls, and independent validation before deployment.

---

## 11. Reproducibility Artifacts

Relevant project artifacts:

| Artifact | Purpose |
|---|---|
| `models/train_capture_level_xgboost.py` | Original capture-level baseline |
| `models/run_feature_ablation.py` | Feature ablation experiments |
| `models/run_feature_ablation_thresholds.py` | Validation threshold recalibration |
| `models/run_final_locked_test.py` | Locked test evaluation |
| `models/feature_ablation_results.json` | Initial ablation metrics |
| `models/feature_ablation_threshold_results.json` | Recalibrated validation results |
| `models/feature_ablation_validation_predictions.npz` | Saved validation probabilities |
| `models/final_locked_test_results.json` | Final locked test metrics |

The test evaluation used the validation-selected threshold and did not use the test partition for model training or threshold selection.
