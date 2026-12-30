"""Deterministic dataset generator for Anomaly Detection Academic Project."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_anomaly_telemetry_dataset(n_normal: int = 2900, n_anomalies: int = 105, seed: int = 113) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Normal operational traffic & transaction telemetry (including realistic heavy tails)
    normal = pd.DataFrame({
        "tx_amount": rng.lognormal(mean=4.2, sigma=0.65, size=n_normal).clip(5, 1400),
        "tx_frequency_1h": rng.poisson(lam=2.4, size=n_normal),
        "geo_distance_km": rng.exponential(scale=25.0, size=n_normal).clip(0, 420),
        "device_trust_score": rng.normal(0.82, 0.11, size=n_normal).clip(0.25, 1.0),
        "api_latency_ms": rng.normal(130, 35, size=n_normal).clip(35, 380),
        "failed_auth_attempts": rng.choice([0, 1, 2, 3], size=n_normal, p=[0.82, 0.12, 0.04, 0.02]),
        "payload_kb": rng.normal(20, 6.5, size=n_normal).clip(2, 65),
        "night_activity_ratio": rng.beta(1.6, 5.2, size=n_normal),
        "is_anomaly": np.zeros(n_normal, dtype=int),
    })

    # Three distinct anomaly regimes with realistic boundary overlap
    n1 = n_anomalies // 3
    n2 = n_anomalies // 3
    n3 = n_anomalies - n1 - n2

    anom_fraud = pd.DataFrame({
        "tx_amount": rng.uniform(550, 3600, size=n1),
        "tx_frequency_1h": rng.integers(5, 18, size=n1),
        "geo_distance_km": rng.uniform(220, 4500, size=n1),
        "device_trust_score": rng.uniform(0.10, 0.58, size=n1),
        "api_latency_ms": rng.normal(165, 45, size=n1).clip(60, 380),
        "failed_auth_attempts": rng.integers(1, 5, size=n1),
        "payload_kb": rng.normal(26, 7, size=n1).clip(5, 70),
        "night_activity_ratio": rng.uniform(0.42, 0.96, size=n1),
        "is_anomaly": np.ones(n1, dtype=int),
    })
    anom_auth = pd.DataFrame({
        "tx_amount": rng.uniform(25, 350, size=n2),
        "tx_frequency_1h": rng.integers(8, 34, size=n2),
        "geo_distance_km": rng.uniform(60, 1800, size=n2),
        "device_trust_score": rng.uniform(0.12, 0.55, size=n2),
        "api_latency_ms": rng.normal(270, 60, size=n2).clip(130, 520),
        "failed_auth_attempts": rng.integers(3, 13, size=n2),
        "payload_kb": rng.normal(14, 4, size=n2).clip(2, 35),
        "night_activity_ratio": rng.uniform(0.35, 0.92, size=n2),
        "is_anomaly": np.ones(n2, dtype=int),
    })
    anom_exfil = pd.DataFrame({
        "tx_amount": rng.uniform(45, 480, size=n3),
        "tx_frequency_1h": rng.integers(3, 12, size=n3),
        "geo_distance_km": rng.uniform(30, 750, size=n3),
        "device_trust_score": rng.uniform(0.18, 0.62, size=n3),
        "api_latency_ms": rng.normal(360, 75, size=n3).clip(180, 680),
        "failed_auth_attempts": rng.integers(1, 6, size=n3),
        "payload_kb": rng.uniform(50, 190, size=n3),
        "night_activity_ratio": rng.uniform(0.50, 0.98, size=n3),
        "is_anomaly": np.ones(n3, dtype=int),
    })

    df = pd.concat([normal, anom_fraud, anom_auth, anom_exfil], ignore_index=True)
    for col in ["tx_amount", "geo_distance_km", "device_trust_score", "api_latency_ms", "payload_kb", "night_activity_ratio"]:
        df[col] = df[col].round(3)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "event_id", [f"EVT-{10000 + i}" for i in range(len(df))])
    return df


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "network_transaction_telemetry.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_anomaly_telemetry_dataset()
    df.to_csv(out_path, index=False)
    print(f"Saved dataset {df.shape} (anomaly_rate={df['is_anomaly'].mean():.2%}) to {out_path}")


if __name__ == "__main__":
    main()
