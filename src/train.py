"""Anomaly Detection Academic Project: Isolation Forest, LOF, One-Class SVM & Elliptic Envelope."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.covariance import EllipticEnvelope
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM

sns.set_theme(style="whitegrid", palette="deep")


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "network_transaction_telemetry.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=["event_id", "is_anomaly"])
    y = df["is_anomaly"].to_numpy()
    contamination = float(y.mean())

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    scaler = RobustScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    # Train unsupervised detectors (OneClassSVM / LOF fit on normal-majority / training split without labels)
    X_tr_normal = X_tr_s[y_train == 0]

    detectors = {
        "IsolationForest": (
            IsolationForest(n_estimators=250, contamination=contamination, random_state=42, n_jobs=-1),
            X_tr_s,
        ),
        "LocalOutlierFactor": (
            LocalOutlierFactor(n_neighbors=25, contamination=contamination, novelty=True, n_jobs=-1),
            X_tr_normal,
        ),
        "OneClassSVM": (
            OneClassSVM(kernel="rbf", nu=min(0.08, contamination * 1.3), gamma="scale"),
            X_tr_normal,
        ),
        "EllipticEnvelope": (
            EllipticEnvelope(contamination=contamination, random_state=42),
            X_tr_s,
        ),
    }

    rows = []
    scores_dict: dict[str, np.ndarray] = {}
    pr_curves = {}
    roc_curves = {}

    for name, (model, fit_data) in detectors.items():
        model.fit(fit_data)
        # Higher anomaly_score = more anomalous
        anomaly_scores = -model.decision_function(X_te_s)
        scores_dict[name] = anomaly_scores
        pred_anom = (model.predict(X_te_s) == -1).astype(int)

        roc_auc = round(float(roc_auc_score(y_test, anomaly_scores)), 4)
        pr_auc = round(float(average_precision_score(y_test, anomaly_scores)), 4)
        rows.append(
            {
                "detector": name,
                "precision": round(float(precision_score(y_test, pred_anom, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, pred_anom, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, pred_anom, zero_division=0)), 4),
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
            }
        )
        fpr, tpr, _ = roc_curve(y_test, anomaly_scores)
        prec, rec, _ = precision_recall_curve(y_test, anomaly_scores)
        roc_curves[name] = (fpr, tpr, roc_auc)
        pr_curves[name] = (rec, prec, pr_auc)

    comp_df = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    comp_df.to_csv(out_dir / "detector_comparison.csv", index=False)

    best_name = str(comp_df.iloc[0]["detector"])
    best_model, _ = detectors[best_name]
    best_pred = (best_model.predict(X_te_s) == -1).astype(int)

    # Plot 1: ROC & Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, (fpr, tpr, auc_val) in roc_curves.items():
        axes[0].plot(fpr, tpr, linewidth=1.9, label=f"{name} ({auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set_title("Anomaly Detection ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    for name, (rec, prec, pr_val) in pr_curves.items():
        axes[1].plot(rec, prec, linewidth=1.9, label=f"{name} ({pr_val:.3f})")
    axes[1].set_title("Precision-Recall Curves (Imbalanced Anomaly Evaluation)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_dir / "anomaly_roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # Plot 2: Anomaly Score Distribution & 2D PCA Visualization
    pca_2d = PCA(n_components=2, random_state=42).fit_transform(X_te_s)
    best_scores = scores_dict[best_name]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(best_scores[y_test == 0], bins=35, stat="density", color="#1f77b4", alpha=0.6, label="Normal", ax=axes[0])
    sns.histplot(best_scores[y_test == 1], bins=20, stat="density", color="#d62728", alpha=0.65, label="True Anomaly", ax=axes[0])
    axes[0].set_title(f"{best_name} Anomaly Score Distribution")
    axes[0].set_xlabel("Anomaly Score (Higher = More Anomalous)")
    axes[0].legend()

    axes[1].scatter(pca_2d[y_test == 0, 0], pca_2d[y_test == 0, 1], alpha=0.4, s=18, color="#1f77b4", label="Normal")
    axes[1].scatter(pca_2d[y_test == 1, 0], pca_2d[y_test == 1, 1], alpha=0.9, s=42, color="#d62728", marker="x", label="True Anomaly")
    axes[1].set_title("2D PCA Projection of Telemetry Events")
    axes[1].set_xlabel("PC 1")
    axes[1].set_ylabel("PC 2")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "anomaly_scores_pca.png", dpi=150)
    plt.close(fig)

    # Plot 3: Confusion Matrix of Top Detector
    cm = confusion_matrix(y_test, best_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", xticklabels=["Normal", "Anomaly"], yticklabels=["Normal", "Anomaly"], ax=ax)
    ax.set_title(f"Confusion Matrix — {best_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    results = {
        "dataset_shape": list(df.shape),
        "anomaly_rate": round(contamination, 4),
        "best_detector_by_pr_auc": best_name,
        "detectors": comp_df.to_dict(orient="records"),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Comparison:")
    print(comp_df.to_string(index=False))
    return results


if __name__ == "__main__":
    run_pipeline()
