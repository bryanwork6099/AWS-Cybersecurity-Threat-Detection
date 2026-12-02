# CIC-IDS2017 Dataset Quality Assessment

## 1. Dataset Overview

| Metric | Result |
|---|---:|
| Dataset | CIC-IDS2017 |
| Source | Canadian Institute for Cybersecurity |
| CSV files | 8 |
| Original network records | 2,830,743 |
| Columns per file | 79 |
| Network features | 78 |
| Classification labels | 1 |

The original dataset was preserved in the raw dataset directory. Preprocessing and evaluation datasets were generated separately.

## 2. Original Binary Classification Distribution

| Class | Records | Percentage |
|---|---:|---:|
| Normal (BENIGN) | 2,273,097 | 80.30% |
| Suspicious (Attack) | 557,646 | 19.70% |
| **Total** | **2,830,743** | **100%** |

Normal-to-suspicious class imbalance ratio: **4.08:1**.

## 3. Original Attack Category Distribution

| Attack Category | Records |
|---|---:|
| DoS Hulk | 231,073 |
| PortScan | 158,930 |
| DDoS | 128,027 |
| DoS GoldenEye | 10,293 |
| FTP-Patator | 7,938 |
| SSH-Patator | 5,897 |
| DoS slowloris | 5,796 |
| DoS Slowhttptest | 5,499 |
| Bot | 1,966 |
| Web Attack - Brute Force | 1,507 |
| Web Attack - XSS | 652 |
| Infiltration | 36 |
| Web Attack - SQL Injection | 21 |
| Heartbleed | 11 |

These counts represent the original raw dataset before preprocessing.

## 4. Initial Data Quality Findings

| Quality Check | Result |
|---|---:|
| Rows containing missing values | 1,358 |
| Missing values in Flow Bytes/s | 1,358 |
| Rows containing infinite values | 2,867 |
| Infinite values in Flow Packets/s | 2,867 |
| Infinite values in Flow Bytes/s | 1,509 |
| Unique records (hash-based) | 2,522,362 |
| Duplicate record occurrences | 308,381 |
| Duplicate percentage | 10.89% |

Note: Missing and infinite value counts may overlap. Duplicate analysis used 64-bit row hashes, so hash collisions are theoretically possible.

## 5. Data Quality Risks Identified

- Class imbalance may affect model performance.
- Duplicate records may cause data leakage between training and testing.
- Missing and infinite numeric values require preprocessing.
- Some attack categories have very few records.
- Column names contain inconsistent leading or trailing whitespace.
- Some attack labels contain non-ASCII replacement characters and require normalization.
- Random row-based splitting may produce overly optimistic evaluation results when related traffic records appear across partitions.
- Capture sessions can contain different traffic distributions and attack-family compositions.

## 6. Completed Preprocessing

The preprocessing pipeline performed the following operations:

1. Normalized column names using whitespace stripping.
2. Converted network features to numeric types.
3. Replaced positive and negative infinity with missing values.
4. Removed records containing invalid numeric values.
5. Removed duplicate records using feature and label hashes.
6. Converted BENIGN to binary class 0 and all attack labels to class 1 for binary experiments.
7. Preserved original attack labels for multiclass experiments.
8. Normalized corrupted attack-label strings.
9. Validated numeric feature types, missing values, infinities, and label integrity.
10. Preserved the original raw dataset unchanged.

### 6.1 Binary preprocessing results

| Metric | Records |
|---|---:|
| Original records | 2,830,743 |
| Invalid records removed | 2,867 |
| Duplicate occurrences removed after invalid-row filtering | 307,078 |
| Final cleaned binary records | 2,520,798 |

The duplicate-removal count differs from the initial raw duplicate audit because invalid rows were removed before the final binary deduplication stage.

### 6.2 Random stratified binary split

| Partition | Records |
|---|---:|
| Training | 1,764,558 |
| Validation | 378,120 |
| Test | 378,120 |
| Total | 2,520,798 |

This split was used for the initial random row-split baseline experiment.

### 6.3 Capture-level binary dataset

To evaluate generalization across capture sessions, a separate capture-level dataset was prepared.

| Partition | Capture sessions |
|---|---|
| Training | Monday, Tuesday, Wednesday |
| Validation | Thursday morning WebAttacks, Thursday afternoon Infiltration |
| Test | Friday morning Bot, Friday DDoS, Friday PortScan |

After invalid-row handling, duplicate processing, and cross-partition conflicting feature-vector removal:

| Partition | Final records |
|---|---:|
| Training | 1,502,864 |
| Validation | 401,822 |
| Test | 614,848 |
| **Total** | **2,519,534** |

A total of 632 conflicting feature hashes were identified. All occurrences were removed from their respective partitions.

Final integrity validation reported zero remaining cross-partition exact feature overlaps.

This check does not prove the absence of every possible form of data leakage.

### 6.4 Multiclass dataset

A separate multiclass dataset was reconstructed using the original attack labels.

The final normalized multiclass partitions contain:

| Partition | Records |
|---|---:|
| Training | 1,502,864 |
| Validation | 401,822 |
| Test | 614,848 |
| **Total** | **2,519,534** |

The multiclass labels were normalized, including:

- Web Attack Brute Force
- Web Attack SQL Injection
- Web Attack XSS

Full integrity validation passed for all three partitions, with no missing values, missing labels, replacement characters, or infinite values.

The training partition contains eight classes. Heartbleed has only 11 training records, which is insufficient for reliable standalone model-performance claims.

## 7. Evaluation Strategy

Two evaluation approaches were investigated.

### 7.1 Random stratified evaluation

A random stratified row split was used for the initial binary XGBoost baseline.

This produced very high metrics, but the results were treated cautiously because related traffic patterns could occur across partitions.

### 7.2 Capture-level evaluation

A separate capture-level split was used to assess generalization across different capture sessions.

The evaluation considered:

- Accuracy
- Precision
- Recall
- F1-score
- F2-score
- ROC-AUC
- Average precision
- Confusion matrix
- Per-capture performance

Precision and recall received particular attention because false positives and false negatives have different operational consequences in cybersecurity monitoring.

The capture-level evaluation and feature-ablation findings are documented in:

`documentation/model_evaluation_report.md`

## 8. Assessment Conclusion

The CIC-IDS2017 dataset contains 2,830,743 original network records across eight CSV files, with 78 network traffic features and one classification label.

The dataset underwent preprocessing, binary and multiclass reconstruction, label normalization, duplicate handling, capture-level partitioning, and integrity validation.

Both random stratified and capture-level evaluation datasets were prepared.

**Assessment status:** Completed.

**Preprocessing status:** Completed.

**Capture-level integrity validation:** Passed.

**Model evaluation:** Completed and documented separately.

The resulting datasets are suitable for continued experimental development, subject to the documented limitations involving class imbalance, capture distribution shifts, and limited attack-family representation.
