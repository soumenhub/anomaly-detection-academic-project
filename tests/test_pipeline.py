from pathlib import Path
from src.train import run_pipeline


def test_anomaly_detection_pipeline():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    detectors = {d["detector"]: d for d in results["detectors"]}
    assert detectors[results["best_detector_by_pr_auc"]]["roc_auc"] >= 0.94
    assert detectors[results["best_detector_by_pr_auc"]]["pr_auc"] >= 0.85

    for fname in [
        "metrics.json",
        "detector_comparison.csv",
        "anomaly_roc_pr_curves.png",
        "anomaly_scores_pca.png",
        "confusion_matrix.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
