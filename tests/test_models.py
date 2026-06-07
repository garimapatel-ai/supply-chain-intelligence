"""Tests for supply chain ML models."""

import pytest
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.anomaly_detector import ZScoreDetector, SupplyChainAnomalyDetector
from src.features.time_series_features import TimeSeriesFeatureEngineer, SeasonalDecomposer
from src.optimization.monte_carlo import MonteCarloSimulator


class TestZScoreDetector:
    def setup_method(self):
        self.detector = ZScoreDetector(threshold=2.5)
        series = pd.Series(np.random.normal(100, 10, 500))
        self.detector.fit(series)

    def test_fit_sets_stats(self):
        assert self.detector.mean_ is not None
        assert self.detector.std_ is not None

    def test_normal_data_no_anomalies(self):
        normal = pd.Series(np.random.normal(100, 10, 100))
        flags = self.detector.predict(normal)
        assert flags.sum() < 10  # very few anomalies

    def test_spike_detected(self):
        series = pd.Series([100] * 50 + [1000])  # obvious spike
        self.detector.fit(pd.Series([100] * 200))
        flags = self.detector.predict(series)
        assert flags.iloc[-1] == 1


class TestAnomalyDetector:
    def setup_method(self):
        self.detector = SupplyChainAnomalyDetector(contamination=0.05)
        np.random.seed(42)
        n = 300
        demand = np.random.poisson(100, n).astype(float)
        demand[np.random.choice(n, 15, replace=False)] *= 5
        self.df = pd.DataFrame({'date': pd.date_range('2023-01-01', periods=n), 'demand': demand})

    def test_detects_demand_anomalies(self):
        result = self.detector.detect_demand_anomalies(self.df)
        assert 'demand_anomaly' in result.columns
        assert result['demand_anomaly'].sum() > 0

    def test_severity_column_exists(self):
        result = self.detector.detect_demand_anomalies(self.df)
        assert 'demand_severity' in result.columns
        assert set(result['demand_severity'].unique()).issubset({'normal', 'low', 'medium', 'high', 'critical'})

    def test_summary_dict(self):
        self.detector.detect_demand_anomalies(self.df)
        summary = self.detector.summary()
        assert 'total_anomalies' in summary


class TestTimeSeriesFeatures:
    def setup_method(self):
        n = 100
        self.df = pd.DataFrame({
            'date': pd.date_range('2023-01-01', periods=n),
            'product_id': 'P001',
            'demand': np.random.poisson(100, n).astype(float)
        })
        self.engineer = TimeSeriesFeatureEngineer('demand', 'date', 'product_id')

    def test_lag_features_created(self):
        result = self.engineer.generate_lag_features(self.df, lags=[1, 7])
        assert 'demand_lag_1' in result.columns
        assert 'demand_lag_7' in result.columns

    def test_rolling_features_created(self):
        result = self.engineer.generate_rolling_features(self.df, windows=[7])
        assert 'demand_roll_mean_7' in result.columns

    def test_date_features_created(self):
        result = self.engineer.generate_date_features(self.df)
        for col in ['day_of_week', 'month', 'quarter', 'is_weekend']:
            assert col in result.columns

    def test_all_features_increases_columns(self):
        result = self.engineer.generate_all(self.df)
        assert len(result.columns) > len(self.df.columns) + 10


class TestMonteCarloSimulator:
    def setup_method(self):
        self.sim = MonteCarloSimulator(n_simulations=500, random_state=42)

    def test_demand_simulation_shape(self):
        sims = self.sim.simulate_demand(mean_demand=100, horizon_days=30)
        assert sims.shape == (500, 30)

    def test_demand_non_negative(self):
        sims = self.sim.simulate_demand(mean_demand=100)
        assert (sims >= 0).all()

    def test_scenario_result_has_stats(self):
        values = np.random.normal(1000, 200, 500)
        result = self.sim.run_scenario_analysis('cost', values, 'test')
        assert result.mean > 0
        assert result.p5 < result.p95
        assert result.var_95 > 0

    def test_inventory_policy_returns_service_level(self):
        result = self.sim.simulate_inventory_policy(
            initial_stock=1000, reorder_point=200, order_qty=500,
            mean_demand=100, mean_lead_time=14
        )
        assert 'service_level' in result
        assert 0 <= result['service_level'] <= 1
