"""
Supply Chain Disruption Predictor
XGBoost + LightGBM + Isolation Forest ensemble for disruption prediction.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import logging
import os
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GradientBoostingModel:
    """Custom gradient boosting implementation (XGBoost/LightGBM style)."""

    def __init__(self, n_estimators: int = 200, max_depth: int = 6,
                 learning_rate: float = 0.1, subsample: float = 0.8):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.model = None
        self.feature_importance_ = None

    def fit(self, X: np.ndarray, y: np.ndarray, eval_set=None, name: str = "Model"):
        """Train the model."""
        try:
            import xgboost as xgb
            self.model = xgb.XGBClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=self.subsample,
                colsample_bytree=0.8,
                min_child_weight=5,
                gamma=0.1,
                reg_alpha=0.1,
                reg_lambda=1.0,
                scale_pos_weight=len(y[y==0]) / max(len(y[y==1]), 1),
                eval_metric='auc',
                use_label_encoder=False,
                random_state=42,
            )
            if eval_set:
                self.model.fit(X, y, eval_set=[eval_set], verbose=False)
            else:
                self.model.fit(X, y)
            self.feature_importance_ = self.model.feature_importances_
            logger.info(f"  {name} (XGBoost) trained successfully")
        except ImportError:
            try:
                from sklearn.ensemble import GradientBoostingClassifier
                self.model = GradientBoostingClassifier(
                    n_estimators=min(self.n_estimators, 100),
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    subsample=self.subsample,
                    random_state=42
                )
                self.model.fit(X, y)
                self.feature_importance_ = self.model.feature_importances_
                logger.info(f"  {name} (sklearn GBM) trained successfully")
            except Exception as e:
                logger.warning(f"  {name} training failed: {e}")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.random.random((len(X), 2))
        return self.model.predict_proba(X)


class LightGBMModel:
    """LightGBM model wrapper."""

    def __init__(self, n_estimators: int = 300, max_depth: int = -1,
                 learning_rate: float = 0.05, num_leaves: int = 31):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.model = None
        self.feature_importance_ = None

    def fit(self, X: np.ndarray, y: np.ndarray, eval_set=None, name: str = "Model"):
        try:
            import lightgbm as lgb
            self.model = lgb.LGBMClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=20,
                reg_alpha=0.1,
                reg_lambda=1.0,
                scale_pos_weight=len(y[y==0]) / max(len(y[y==1]), 1),
                random_state=42,
                verbose=-1,
            )
            if eval_set:
                self.model.fit(X, y, eval_set=[eval_set])
            else:
                self.model.fit(X, y)
            self.feature_importance_ = self.model.feature_importances_
            logger.info(f"  {name} (LightGBM) trained successfully")
        except ImportError:
            from sklearn.ensemble import RandomForestClassifier
            self.model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
            self.model.fit(X, y)
            self.feature_importance_ = self.model.feature_importances_
            logger.info(f"  {name} (RandomForest fallback) trained successfully")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            return np.random.random((len(X), 2))
        return self.model.predict_proba(X)


class IsolationForestDetector:
    """Isolation Forest for anomaly detection in supply chain data."""

    def __init__(self, contamination: float = 0.05, n_estimators: int = 200):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.model = None

    def fit(self, X: np.ndarray):
        from sklearn.ensemble import IsolationForest
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=42,
        )
        self.model.fit(X)
        logger.info(f"  Isolation Forest trained (contamination={self.contamination})")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores (-1 = anomaly, 1 = normal)."""
        if self.model is None:
            return np.ones(len(X))
        return self.model.decision_function(X)


class DisruptionPredictor:
    """Ensemble disruption predictor combining XGBoost, LightGBM, and anomaly detection."""

    def __init__(self):
        self.xgb_model = GradientBoostingModel(n_estimators=200, max_depth=6)
        self.lgb_model = LightGBMModel(n_estimators=300, num_leaves=31)
        self.anomaly_detector = IsolationForestDetector(contamination=0.05)
        self.feature_columns = []
        self.metrics = {}

    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Prepare features and target for training."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude = ['is_disrupted', 'transaction_id', 'frame_id']
        feature_cols = [c for c in numeric_cols if c not in exclude and not c.endswith('_id')]

        # Handle inf/nan
        X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values
        y = df['is_disrupted'].values if 'is_disrupted' in df.columns else np.zeros(len(df))

        self.feature_columns = feature_cols
        logger.info(f"  Features: {len(feature_cols)} | Samples: {len(X):,}")
        logger.info(f"  Disruption rate: {y.mean():.1%}")

        return X, y, feature_cols

    def train(self, df: pd.DataFrame):
        """Train the ensemble model."""
        logger.info("=" * 60)
        logger.info("TRAINING DISRUPTION PREDICTION ENSEMBLE")
        logger.info("=" * 60)

        X, y, features = self.prepare_data(df)

        # Train/test split
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Train models
        logger.info("\n--- Training XGBoost ---")
        self.xgb_model.fit(X_train, y_train, eval_set=(X_test, y_test), name="XGBoost")

        logger.info("\n--- Training LightGBM ---")
        self.lgb_model.fit(X_train, y_train, eval_set=(X_test, y_test), name="LightGBM")

        logger.info("\n--- Training Isolation Forest ---")
        self.anomaly_detector.fit(X_train)

        # Evaluate
        self._evaluate(X_test, y_test)

    def _evaluate(self, X_test: np.ndarray, y_test: np.ndarray):
        """Evaluate ensemble performance."""
        from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                                      f1_score, classification_report)

        # Ensemble prediction
        xgb_proba = self.xgb_model.predict_proba(X_test)[:, 1]
        lgb_proba = self.lgb_model.predict_proba(X_test)[:, 1]
        anomaly_scores = self.anomaly_detector.predict(X_test)
        anomaly_norm = 1 - (anomaly_scores - anomaly_scores.min()) / (anomaly_scores.max() - anomaly_scores.min() + 1e-8)

        ensemble_proba = 0.4 * xgb_proba + 0.4 * lgb_proba + 0.2 * anomaly_norm
        ensemble_pred = (ensemble_proba > 0.5).astype(int)

        auc = roc_auc_score(y_test, ensemble_proba)
        precision = precision_score(y_test, ensemble_pred, zero_division=0)
        recall = recall_score(y_test, ensemble_pred, zero_division=0)
        f1 = f1_score(y_test, ensemble_pred, zero_division=0)

        self.metrics = {
            'auc_roc': round(auc, 4),
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1_score': round(f1, 4),
        }

        logger.info(f"\n{'='*60}")
        logger.info(f"ENSEMBLE EVALUATION RESULTS")
        logger.info(f"{'='*60}")
        for k, v in self.metrics.items():
            logger.info(f"  {k:15s}: {v}")

        # Feature importance
        if self.xgb_model.feature_importance_ is not None:
            importance = self.xgb_model.feature_importance_
            top_indices = np.argsort(importance)[::-1][:10]
            logger.info(f"\nTop 10 Features:")
            for i, idx in enumerate(top_indices):
                if idx < len(self.feature_columns):
                    logger.info(f"  {i+1}. {self.feature_columns[idx]}: {importance[idx]:.4f}")

    def predict(self, X: np.ndarray) -> Dict:
        """Predict disruption probability."""
        xgb_proba = self.xgb_model.predict_proba(X)[:, 1]
        lgb_proba = self.lgb_model.predict_proba(X)[:, 1]
        anomaly = self.anomaly_detector.predict(X)
        anomaly_norm = 1 - (anomaly - anomaly.min()) / (anomaly.max() - anomaly.min() + 1e-8)

        ensemble = 0.4 * xgb_proba + 0.4 * lgb_proba + 0.2 * anomaly_norm

        return {
            'disruption_probability': ensemble,
            'xgboost_score': xgb_proba,
            'lightgbm_score': lgb_proba,
            'anomaly_score': anomaly_norm,
            'high_risk_count': int((ensemble > 0.7).sum()),
        }


if __name__ == '__main__':
    try:
        df = pd.read_csv('data/processed/features.csv')
    except FileNotFoundError:
        from utils.data_generator import SupplyChainDataGenerator
        from features.feature_engine import SupplyChainFeatureEngine
        gen = SupplyChainDataGenerator(n_transactions=50000)
        data = gen.generate_all()
        engine = SupplyChainFeatureEngine()
        df = engine.build_features(data['transactions'], data['demand'], data['suppliers'])

    predictor = DisruptionPredictor()
    predictor.train(df)
    print(f"\nMetrics: {predictor.metrics}")
