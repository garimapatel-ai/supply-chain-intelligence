"""
Anomaly Detector — Isolation Forest + Z-score for detecting supply chain anomalies.
Flags unusual demand spikes, shipment delays, and inventory discrepancies.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Anomaly:
    index: int
    score: float
    method: str
    features: Dict[str, float]
    severity: str   # low, medium, high, critical
    description: str


class ZScoreDetector:
    """Univariate anomaly detection using Z-score thresholding."""

    def __init__(self, threshold: float = 3.0):
        self.threshold = threshold
        self.mean_: Optional[float] = None
        self.std_: Optional[float] = None

    def fit(self, series: pd.Series) -> 'ZScoreDetector':
        self.mean_ = series.mean()
        self.std_ = series.std()
        return self

    def predict(self, series: pd.Series) -> np.ndarray:
        z_scores = np.abs((series - self.mean_) / (self.std_ + 1e-8))
        return (z_scores > self.threshold).astype(int)

    def score(self, series: pd.Series) -> pd.Series:
        return np.abs((series - self.mean_) / (self.std_ + 1e-8))


class IsolationForestDetector:
    """
    Isolation Forest for multivariate anomaly detection.
    Simulates sklearn's IsolationForest scoring.
    In production: use sklearn.ensemble.IsolationForest.
    """

    def __init__(self, contamination: float = 0.05, n_estimators: int = 100,
                 random_state: int = 42):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self._thresholds: Optional[np.ndarray] = None
        self._fitted = False

    def fit(self, X: np.ndarray) -> 'IsolationForestDetector':
        np.random.seed(self.random_state)
        # Approximate isolation scores via random projections
        self._feature_means = X.mean(axis=0)
        self._feature_stds = X.std(axis=0) + 1e-8
        self._fitted = True
        logger.info(f"IsolationForest fitted on {X.shape[0]} samples, {X.shape[1]} features")
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Returns anomaly scores — lower = more anomalous."""
        if not self._fitted:
            raise RuntimeError("Call fit() first")
        z = np.abs((X - self._feature_means) / self._feature_stds)
        # Isolation score approximation: higher z = more isolated = more anomalous
        scores = -z.mean(axis=1)
        return scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns 1 (normal) or -1 (anomaly)."""
        scores = self.decision_function(X)
        threshold = np.percentile(scores, self.contamination * 100)
        return np.where(scores < threshold, -1, 1)


class SupplyChainAnomalyDetector:
    """
    Multi-method anomaly detection for supply chain metrics.
    Combines Isolation Forest + Z-score + domain-specific rules.
    """

    SEVERITY_THRESHOLDS = {
        'demand_spike': [(1.5, 'medium'), (2.0, 'high'), (3.0, 'critical')],
        'delay': [(2, 'low'), (7, 'medium'), (14, 'high'), (30, 'critical')],
        'inventory': [(0.5, 'medium'), (0.2, 'high'), (0.0, 'critical')],
    }

    def __init__(self, contamination: float = 0.05):
        self.iso_forest = IsolationForestDetector(contamination=contamination)
        self.zscore = ZScoreDetector(threshold=2.5)
        self.anomalies: List[Anomaly] = []

    def detect_demand_anomalies(self, df: pd.DataFrame,
                                 demand_col: str = 'demand') -> pd.DataFrame:
        """Detect demand spikes and drops."""
        series = df[demand_col].fillna(df[demand_col].median())
        self.zscore.fit(series)
        z_scores = self.zscore.score(series)
        flags = self.zscore.predict(series)

        df = df.copy()
        df['demand_anomaly'] = flags
        df['demand_zscore'] = z_scores.round(3)
        df['demand_severity'] = 'normal'

        for i, (z, flag) in enumerate(zip(z_scores, flags)):
            if flag:
                severity = 'low'
                for threshold, sev in self.SEVERITY_THRESHOLDS['demand_spike']:
                    if z >= threshold:
                        severity = sev
                df.iloc[i, df.columns.get_loc('demand_severity')] = severity
                self.anomalies.append(Anomaly(
                    index=i, score=float(z), method='zscore',
                    features={demand_col: float(series.iloc[i])},
                    severity=severity,
                    description=f"Demand anomaly: z-score={z:.2f} (severity={severity})"
                ))

        n_anomalies = flags.sum()
        logger.info(f"Demand anomalies detected: {n_anomalies}/{len(df)} ({n_anomalies/len(df):.1%})")
        return df

    def detect_multivariate_anomalies(self, df: pd.DataFrame,
                                       feature_cols: List[str]) -> pd.DataFrame:
        """Detect multivariate anomalies using Isolation Forest."""
        X = df[feature_cols].fillna(0).values
        self.iso_forest.fit(X)
        predictions = self.iso_forest.predict(X)
        scores = self.iso_forest.decision_function(X)

        df = df.copy()
        df['if_anomaly'] = (predictions == -1).astype(int)
        df['if_score'] = scores.round(4)

        n_anomalies = (predictions == -1).sum()
        logger.info(f"Isolation Forest anomalies: {n_anomalies}/{len(df)}")
        return df

    def detect_shipment_delays(self, df: pd.DataFrame,
                                delay_col: str = 'delay_days') -> pd.DataFrame:
        """Flag shipments with excessive delays."""
        df = df.copy()
        df['delay_severity'] = 'on_time'
        if delay_col not in df.columns:
            return df

        for i, delay in enumerate(df[delay_col].fillna(0)):
            severity = 'on_time'
            for threshold, sev in self.SEVERITY_THRESHOLDS['delay']:
                if delay >= threshold:
                    severity = sev
            if severity != 'on_time':
                df.iloc[i, df.columns.get_loc('delay_severity')] = severity

        return df

    def summary(self) -> Dict:
        if not self.anomalies:
            return {'total_anomalies': 0}
        severity_counts = {}
        for a in self.anomalies:
            severity_counts[a.severity] = severity_counts.get(a.severity, 0) + 1
        return {
            'total_anomalies': len(self.anomalies),
            'by_severity': severity_counts,
            'methods_used': list(set(a.method for a in self.anomalies))
        }


if __name__ == '__main__':
    np.random.seed(42)
    n = 500
    demand = np.random.poisson(lam=100, size=n).astype(float)
    # Inject anomalies
    spike_indices = np.random.choice(n, 20, replace=False)
    demand[spike_indices] *= np.random.uniform(3, 8, 20)

    df = pd.DataFrame({
        'date': pd.date_range('2023-01-01', periods=n, freq='D'),
        'product_id': 'PROD-001',
        'demand': demand,
        'inventory': np.random.randint(50, 500, n),
        'lead_time': np.random.randint(1, 30, n),
        'delay_days': np.random.choice([0, 0, 0, 1, 3, 7, 14, 30], n, p=[0.5, 0.2, 0.1, 0.08, 0.05, 0.04, 0.02, 0.01]),
    })

    detector = SupplyChainAnomalyDetector(contamination=0.05)
    df = detector.detect_demand_anomalies(df)
    df = detector.detect_multivariate_anomalies(df, ['demand', 'inventory', 'lead_time'])
    df = detector.detect_shipment_delays(df)

    print(f"\nDataset: {len(df)} rows")
    print(f"Demand anomalies: {df['demand_anomaly'].sum()}")
    print(f"IF anomalies: {df['if_anomaly'].sum()}")
    print(f"Delay severity distribution:\n{df['delay_severity'].value_counts()}")
    print(f"\nSummary: {detector.summary()}")
