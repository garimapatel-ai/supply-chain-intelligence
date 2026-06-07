"""Tests for the data pipeline and feature engineering."""

import pytest
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.ingestion.data_pipeline import SupplyChainETL, DataValidator, CurrencyNormalizer
from src.risk_analysis.sentiment_engine import NewsRiskSentimentEngine, RuleBasedSentimentAnalyzer
from src.optimization.monte_carlo import MonteCarloSimulator, DISRUPTION_SCENARIOS


class TestDataValidator:
    def setup_method(self):
        self.validator = DataValidator()

    def test_validates_orders(self):
        df = pd.DataFrame({
            'order_id': ['O1', 'O2'],
            'product_id': ['P1', 'P2'],
            'quantity': [10, 20],
            'order_date': ['2024-01-01', '2024-01-02'],
            'unit_price': [100.0, 200.0],
        })
        result, issues = self.validator.validate(df, 'orders')
        assert len(result) == 2

    def test_drops_null_id_rows(self):
        df = pd.DataFrame({
            'order_id': ['O1', None, 'O3'],
            'product_id': ['P1', 'P2', 'P3'],
            'quantity': [10, 20, 30],
            'order_date': ['2024-01-01'] * 3,
            'unit_price': [100.0] * 3,
        })
        result, issues = self.validator.validate(df, 'orders')
        assert len(result) == 2

    def test_clips_negative_quantities(self):
        df = pd.DataFrame({
            'order_id': ['O1'],
            'product_id': ['P1'],
            'quantity': [-5.0],
            'order_date': ['2024-01-01'],
            'unit_price': [100.0],
        })
        result, issues = self.validator.validate(df, 'orders')
        assert result['quantity'].min() >= 0


class TestCurrencyNormalizer:
    def test_usd_unchanged(self):
        fx = CurrencyNormalizer()
        df = pd.DataFrame({'price': [100.0], 'currency': ['USD']})
        result = fx.normalize(df, 'price', 'currency')
        assert abs(result['price_usd'].iloc[0] - 100.0) < 0.01

    def test_eur_converted(self):
        fx = CurrencyNormalizer()
        df = pd.DataFrame({'price': [100.0], 'currency': ['EUR']})
        result = fx.normalize(df, 'price', 'currency')
        assert result['price_usd'].iloc[0] > 100.0


class TestSupplyChainETL:
    def setup_method(self):
        self.etl = SupplyChainETL()
        n = 100
        self.orders = pd.DataFrame({
            'order_id': [f'O{i}' for i in range(n)],
            'product_id': [f'P{i%10}' for i in range(n)],
            'quantity': np.random.randint(1, 100, n),
            'unit_price': np.random.uniform(10, 500, n),
            'order_date': pd.date_range('2024-01-01', periods=n, freq='D'),
        })

    def test_process_orders(self):
        result = self.etl.process_orders(self.orders)
        assert len(result) == 100
        assert 'order_value_usd' in result.columns

    def test_pipeline_summary(self):
        self.etl.process_orders(self.orders)
        summary = self.etl.pipeline_summary()
        assert len(summary) == 1
        assert 'records_in' in summary.columns


class TestSentimentEngine:
    def setup_method(self):
        self.engine = NewsRiskSentimentEngine()

    def test_negative_sentiment_on_disruption(self):
        result = self.engine.analyze("Major supply chain disruption causing shortage and delays.")
        assert result.sentiment == 'negative'
        assert result.risk_score > 0.3

    def test_positive_sentiment_on_growth(self):
        result = self.engine.analyze("Strong recovery with improved efficiency and stable supply.")
        assert result.sentiment == 'positive'

    def test_risk_keywords_extracted(self):
        result = self.engine.analyze("Port congestion and strike causing severe disruption.")
        assert len(result.risk_keywords) > 0

    def test_batch_returns_dataframe(self):
        articles = [{'text': 'Supply shortage risk.', 'entity': 'Supplier A'},
                    {'text': 'Strong growth and expansion.', 'entity': 'Supplier B'}]
        df = self.engine.batch_analyze(articles)
        assert len(df) == 2
        assert 'risk_score' in df.columns
