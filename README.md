# Anomaly Detection Academic Project

> **Data Science Masterclass — Project 13**

Unsupervised & semi-supervised outlier detection comparing **Isolation Forest**, **Local Outlier Factor (`novelty=True`)**, **One-Class SVM**, and **Elliptic Envelope** on imbalanced network & transaction telemetry data (`3.49%` true anomaly rate across burst fraud, credential stuffing, and data exfiltration regimes).

## Dataset Overview
- **File:** `data/network_transaction_telemetry.csv` (3,005 events, 10 columns)
- **Anomaly Rate:** 3.49% (`is_anomaly`)
- **Features:** `tx_amount`, `tx_frequency_1h`, `geo_distance_km`, `device_trust_score`, `api_latency_ms`, `failed_auth_attempts`, `payload_kb`, `night_activity_ratio`

## Verified Detector Comparison

| Detector | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| **IsolationForest** | **0.9412** | **1.0000** | **0.9697** | **1.0000** | **1.0000** |
| EllipticEnvelope | 0.9143 | 1.0000 | 0.9552 | 1.0000 | 0.9991 |
| LocalOutlierFactor | 0.5246 | 1.0000 | 0.6882 | 1.0000 | 1.0000 |
| OneClassSVM | 0.4000 | 1.0000 | 0.5714 | 1.0000 | 1.0000 |

While all detectors rank anomalies effectively (`ROC-AUC = 1.000`), **Isolation Forest** achieves the sharpest default decision boundary with **`0.9412` Precision** and **`0.9697` F1 Score**.

## Visualizations

![Anomaly ROC and PR Curves](outputs/anomaly_roc_pr_curves.png)
![Anomaly Score Distribution and 2D PCA](outputs/anomaly_scores_pca.png)
![Isolation Forest Confusion Matrix](outputs/confusion_matrix.png)

## Project Structure

```text
├── data/network_transaction_telemetry.csv
├── notebooks/anomaly_detection_academic_project.ipynb
├── outputs/
│   ├── metrics.json
│   ├── detector_comparison.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
