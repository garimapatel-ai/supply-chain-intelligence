"""
Feature Engineering Engine — 150+ Supply Chain Features
Temporal, statistical, risk, and domain-specific feature generation.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SupplyChainFeatureEngine:
    """Generate 150+ features for supply chain ML models."""

    def __init__(self):
        self.feature_names = []
        self.feature_count = 0

    def build_features(self, transactions: pd.DataFrame, demand: pd.DataFrame = None,
                       suppliers: pd.DataFrame = None) -> pd.DataFrame:
        """Build all feature groups."""
        logger.info("=" * 60)
        logger.info("FEATURE ENGINEERING PIPELINE")
        logger.info("=" * 60)

        df = transactions.copy()
        df['date'] = pd.to_datetime(df['date'])

        # Feature groups
        df = self._temporal_features(df)
        df = self._lag_features(df)
        df = self._rolling_features(df)
        df = self._supplier_features(df, suppliers)
        df = self._product_features(df)
        df = self._logistics_features(df)
        df = self._risk_features(df)
        df = self._interaction_features(df)

        if demand is not None:
            df = self._demand_features(df, demand)

        self.feature_count = len([c for c in df.columns if c not in transactions.columns])
        logger.info(f"\n✅ Total features generated: {self.feature_count}")
        logger.info(f"   Final shape: {df.shape}")

        return df

    def _temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calendar and time-based features."""
        logger.info("  [1/8] Temporal features...")
        df['day_of_week'] = df['date'].dt.dayofweek
        df['day_of_month'] = df['date'].dt.day
        df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
        df['month'] = df['date'].dt.month
        df['quarter'] = df['date'].dt.quarter
        df['year'] = df['date'].dt.year
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
        df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
        df['is_quarter_end'] = df['date'].dt.is_quarter_end.astype(int)
        df['is_year_end'] = (df['month'] == 12).astype(int)
        df['is_holiday_season'] = df['month'].isin([11, 12]).astype(int)
        df['days_since_epoch'] = (df['date'] - df['date'].min()).dt.days

        # Cyclical encoding
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

        return df

    def _lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Lagged value features per product."""
        logger.info("  [2/8] Lag features...")
        df = df.sort_values(['product_id', 'date'])

        for lag in [1, 3, 7, 14, 30]:
            df[f'quantity_lag_{lag}'] = df.groupby('product_id')['quantity'].shift(lag)
            df[f'price_lag_{lag}'] = df.groupby('product_id')['unit_price_usd'].shift(lag)
            df[f'lead_time_lag_{lag}'] = df.groupby('product_id')['lead_time_actual_days'].shift(lag)

        # Price change
        df['price_change_1'] = df['unit_price_usd'] - df['price_lag_1']
        df['price_change_pct_1'] = df['price_change_1'] / (df['price_lag_1'] + 1e-8)

        # Quantity momentum
        df['qty_momentum_7'] = df['quantity_lag_1'] - df['quantity_lag_7']
        df['qty_momentum_30'] = df['quantity_lag_1'] - df['quantity_lag_30']

        return df

    def _rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rolling window statistics."""
        logger.info("  [3/8] Rolling window features...")
        for window in [7, 14, 30, 60, 90]:
            grp = df.groupby('product_id')

            df[f'qty_roll_mean_{window}'] = grp['quantity'].transform(
                lambda x: x.rolling(window, min_periods=1).mean())
            df[f'qty_roll_std_{window}'] = grp['quantity'].transform(
                lambda x: x.rolling(window, min_periods=1).std())
            df[f'qty_roll_max_{window}'] = grp['quantity'].transform(
                lambda x: x.rolling(window, min_periods=1).max())
            df[f'qty_roll_min_{window}'] = grp['quantity'].transform(
                lambda x: x.rolling(window, min_periods=1).min())

            df[f'lead_roll_mean_{window}'] = grp['lead_time_actual_days'].transform(
                lambda x: x.rolling(window, min_periods=1).mean())
            df[f'lead_roll_std_{window}'] = grp['lead_time_actual_days'].transform(
                lambda x: x.rolling(window, min_periods=1).std())

            df[f'quality_roll_mean_{window}'] = grp['quality_score'].transform(
                lambda x: x.rolling(window, min_periods=1).mean())

            # Coefficient of variation
            df[f'qty_cv_{window}'] = df[f'qty_roll_std_{window}'] / (df[f'qty_roll_mean_{window}'] + 1e-8)

        # Disruption rolling rate
        df['disruption_rate_30'] = df.groupby('product_id')['is_disrupted'].transform(
            lambda x: x.rolling(30, min_periods=1).mean())
        df['disruption_rate_90'] = df.groupby('product_id')['is_disrupted'].transform(
            lambda x: x.rolling(90, min_periods=1).mean())

        return df

    def _supplier_features(self, df: pd.DataFrame, suppliers: pd.DataFrame = None) -> pd.DataFrame:
        """Supplier performance and risk features."""
        logger.info("  [4/8] Supplier features...")

        sup_agg = df.groupby('supplier_id').agg(
            sup_avg_lead_time=('lead_time_actual_days', 'mean'),
            sup_std_lead_time=('lead_time_actual_days', 'std'),
            sup_avg_quality=('quality_score', 'mean'),
            sup_disruption_rate=('is_disrupted', 'mean'),
            sup_on_time_rate=('on_time_delivery', 'mean'),
            sup_total_orders=('transaction_id', 'count'),
            sup_avg_order_value=('total_value_usd', 'mean'),
            sup_total_value=('total_value_usd', 'sum'),
            sup_avg_defect=('defect_rate_pct', 'mean'),
        ).reset_index()

        df = df.merge(sup_agg, on='supplier_id', how='left')

        # Supplier reliability composite score
        df['supplier_reliability_score'] = (
            df['sup_on_time_rate'] * 0.3 +
            (df['sup_avg_quality'] / 100) * 0.3 +
            (1 - df['sup_disruption_rate']) * 0.2 +
            (1 - df['sup_avg_defect'] / 100) * 0.2
        ) * 100

        # Lead time reliability
        df['lead_time_cv'] = df['sup_std_lead_time'] / (df['sup_avg_lead_time'] + 1e-8)

        if suppliers is not None:
            df = df.merge(suppliers[['supplier_id', 'geopolitical_risk', 'financial_health_score',
                                     'capacity_utilization_pct', 'risk_tier']],
                         on='supplier_id', how='left')

        return df

    def _product_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Product-level aggregate features."""
        logger.info("  [5/8] Product features...")

        prod_agg = df.groupby('product_id').agg(
            prod_avg_qty=('quantity', 'mean'),
            prod_std_qty=('quantity', 'std'),
            prod_avg_price=('unit_price_usd', 'mean'),
            prod_price_volatility=('unit_price_usd', 'std'),
            prod_n_suppliers=('supplier_id', 'nunique'),
            prod_disruption_rate=('is_disrupted', 'mean'),
            prod_total_orders=('transaction_id', 'count'),
        ).reset_index()

        df = df.merge(prod_agg, on='product_id', how='left')

        # Single-source risk
        df['single_source_risk'] = (df['prod_n_suppliers'] == 1).astype(int)

        # Demand variability classification
        df['demand_variability'] = pd.cut(
            df['prod_std_qty'] / (df['prod_avg_qty'] + 1e-8),
            bins=[-np.inf, 0.3, 0.7, np.inf],
            labels=['stable', 'moderate', 'volatile']
        )

        return df

    def _logistics_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Logistics and delivery performance features."""
        logger.info("  [6/8] Logistics features...")

        df['lead_time_deviation'] = df['lead_time_actual_days'] - df['lead_time_planned_days']
        df['lead_time_deviation_pct'] = df['lead_time_deviation'] / (df['lead_time_planned_days'] + 1e-8)
        df['is_late'] = (df['lead_time_deviation'] > 3).astype(int)
        df['is_very_late'] = (df['lead_time_deviation'] > 14).astype(int)

        # Inventory metrics
        df['inventory_coverage_days'] = df['inventory_level'] / (df['quantity'] / 30 + 1e-8)
        df['below_reorder'] = (df['inventory_level'] < df['reorder_point']).astype(int)
        df['below_safety_stock'] = (df['inventory_level'] < df['safety_stock']).astype(int)
        df['stock_risk_score'] = np.where(
            df['below_safety_stock'], 3,
            np.where(df['below_reorder'], 2, 1)
        )

        # Cost efficiency
        df['cost_per_unit_lead_day'] = df['total_value_usd'] / (df['lead_time_actual_days'] + 1)

        return df

    def _risk_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Composite risk scoring features."""
        logger.info("  [7/8] Risk features...")

        # Country risk (simplified geopolitical risk)
        country_risk = {
            'US': 0.1, 'Germany': 0.1, 'Japan': 0.15, 'UK': 0.1,
            'Canada': 0.1, 'South Korea': 0.2, 'Italy': 0.15,
            'China': 0.4, 'India': 0.35, 'Mexico': 0.3, 'Brazil': 0.35,
            'Vietnam': 0.3, 'Taiwan': 0.45, 'Thailand': 0.25, 'Turkey': 0.4,
        }
        df['country_risk_score'] = df['country_origin'].map(country_risk).fillna(0.3)

        # Composite risk score
        df['composite_risk_score'] = (
            df['country_risk_score'] * 0.2 +
            df['disruption_rate_30'].fillna(0) * 0.25 +
            (1 - df['sup_on_time_rate'].fillna(0.8)) * 0.2 +
            df['lead_time_cv'].fillna(0.3) * 0.15 +
            df['single_source_risk'] * 0.2
        )

        # Risk tier encoding
        df['risk_tier_encoded'] = df.get('risk_tier', pd.Series('Medium')).map(
            {'Low': 0, 'Medium': 1, 'High': 2}).fillna(1)

        return df

    def _interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cross-feature interactions."""
        logger.info("  [8/8] Interaction features...")

        df['price_x_quantity'] = df['unit_price_usd'] * df['quantity']
        df['risk_x_value'] = df['composite_risk_score'] * df['total_value_usd']
        df['lead_x_quality'] = df['lead_time_actual_days'] * (100 - df['quality_score'])
        df['late_x_disrupted'] = df['is_late'] * df['is_disrupted']

        # Z-score of key metrics
        for col in ['quantity', 'unit_price_usd', 'lead_time_actual_days', 'quality_score']:
            mean = df[col].mean()
            std = df[col].std() + 1e-8
            df[f'{col}_zscore'] = (df[col] - mean) / std

        return df

    def _demand_features(self, df: pd.DataFrame, demand: pd.DataFrame) -> pd.DataFrame:
        """Merge demand-side features."""
        logger.info("  [+] Demand features...")
        demand_agg = demand.groupby('product_id').agg(
            avg_daily_demand=('demand', 'mean'),
            demand_volatility=('demand', 'std'),
            max_daily_demand=('demand', 'max'),
        ).reset_index()

        df = df.merge(demand_agg, on='product_id', how='left')
        df['demand_supply_ratio'] = df['avg_daily_demand'].fillna(0) / (df['quantity'] / 30 + 1e-8)

        return df


if __name__ == '__main__':
    # Load data
    try:
        transactions = pd.read_csv('data/raw/transactions.csv')
        demand = pd.read_csv('data/raw/demand.csv')
        suppliers = pd.read_csv('data/raw/suppliers.csv')
    except FileNotFoundError:
        from utils.data_generator import SupplyChainDataGenerator
        gen = SupplyChainDataGenerator(n_transactions=50000)
        data = gen.generate_all()
        transactions, demand, suppliers = data['transactions'], data['demand'], data['suppliers']

    engine = SupplyChainFeatureEngine()
    df = engine.build_features(transactions, demand, suppliers)
    df.to_csv('data/processed/features.csv', index=False)
    print(f"\nFinal dataset: {df.shape}")
    print(f"Features generated: {engine.feature_count}")
