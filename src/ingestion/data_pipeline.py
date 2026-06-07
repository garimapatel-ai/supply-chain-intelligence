"""
Data Pipeline — ETL from ERP, IoT, and supplier APIs into unified supply chain dataset.
Handles multi-currency normalization, unit standardization, and data validation.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    source: str
    records_in: int
    records_out: int
    dropped: int
    issues: List[str]
    processing_time_ms: float


class DataValidator:
    """Validates supply chain records against schema and business rules."""

    REQUIRED_COLS = {
        'orders': ['order_id', 'product_id', 'quantity', 'order_date', 'unit_price'],
        'inventory': ['product_id', 'warehouse_id', 'quantity_on_hand', 'reorder_point'],
        'shipments': ['shipment_id', 'origin', 'destination', 'status', 'carrier'],
    }

    def validate(self, df: pd.DataFrame, schema: str) -> Tuple[pd.DataFrame, List[str]]:
        issues = []
        required = self.REQUIRED_COLS.get(schema, [])
        missing_cols = [c for c in required if c not in df.columns]
        if missing_cols:
            issues.append(f"Missing required columns: {missing_cols}")
            for col in missing_cols:
                df[col] = None

        # Drop rows with null required IDs
        id_col = required[0] if required else None
        if id_col and id_col in df.columns:
            before = len(df)
            df = df.dropna(subset=[id_col])
            dropped = before - len(df)
            if dropped:
                issues.append(f"Dropped {dropped} rows with null {id_col}")

        # Validate numeric ranges
        for col in df.select_dtypes(include=[np.number]).columns:
            neg_count = (df[col] < 0).sum()
            if neg_count > 0 and col in ['quantity', 'unit_price', 'quantity_on_hand']:
                issues.append(f"'{col}': {neg_count} negative values — clipping to 0")
                df[col] = df[col].clip(lower=0)

        return df, issues


class CurrencyNormalizer:
    """Converts multi-currency amounts to USD."""

    FX_RATES = {
        'USD': 1.0, 'EUR': 1.08, 'GBP': 1.26, 'JPY': 0.0067,
        'CNY': 0.138, 'INR': 0.012, 'BRL': 0.20, 'MXN': 0.058,
    }

    def normalize(self, df: pd.DataFrame, amount_col: str,
                  currency_col: str) -> pd.DataFrame:
        if currency_col not in df.columns:
            return df
        rates = df[currency_col].map(self.FX_RATES).fillna(1.0)
        df[f'{amount_col}_usd'] = (df[amount_col] * rates).round(2)
        return df


class SupplyChainETL:
    """
    End-to-end ETL pipeline for supply chain data from multiple sources.
    Cleans, normalizes, joins, and outputs analysis-ready datasets.
    """

    def __init__(self):
        self.validator = DataValidator()
        self.fx = CurrencyNormalizer()
        self.pipeline_results: List[PipelineResult] = []

    def process_orders(self, df: pd.DataFrame) -> pd.DataFrame:
        t0 = datetime.now()
        n_in = len(df)
        issues = []

        df, val_issues = self.validator.validate(df, 'orders')
        issues.extend(val_issues)

        # Normalize currency
        if 'unit_price' in df.columns and 'currency' in df.columns:
            df = self.fx.normalize(df, 'unit_price', 'currency')
        elif 'unit_price' in df.columns:
            df['unit_price_usd'] = df['unit_price']

        # Feature engineering
        if 'quantity' in df.columns and 'unit_price_usd' in df.columns:
            df['order_value_usd'] = df['quantity'] * df['unit_price_usd']

        if 'order_date' in df.columns:
            df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
            df['order_month'] = df['order_date'].dt.to_period('M').astype(str)
            df['order_dow'] = df['order_date'].dt.dayofweek

        elapsed = (datetime.now() - t0).total_seconds() * 1000
        self.pipeline_results.append(PipelineResult('orders', n_in, len(df), n_in - len(df), issues, elapsed))
        logger.info(f"Orders ETL: {n_in} → {len(df)} records ({elapsed:.1f}ms)")
        return df

    def process_inventory(self, df: pd.DataFrame) -> pd.DataFrame:
        t0 = datetime.now()
        n_in = len(df)

        df, issues = self.validator.validate(df, 'inventory')

        if all(c in df.columns for c in ['quantity_on_hand', 'reorder_point']):
            df['stock_status'] = pd.cut(
                df['quantity_on_hand'] / (df['reorder_point'] + 1),
                bins=[0, 0.5, 1.0, 2.0, float('inf')],
                labels=['critical', 'low', 'adequate', 'excess']
            )
            df['days_of_supply'] = (df['quantity_on_hand'] / (df.get('avg_daily_demand', 1) + 1)).round(1)

        elapsed = (datetime.now() - t0).total_seconds() * 1000
        self.pipeline_results.append(PipelineResult('inventory', n_in, len(df), n_in - len(df), issues, elapsed))
        logger.info(f"Inventory ETL: {n_in} → {len(df)} records")
        return df

    def process_shipments(self, df: pd.DataFrame) -> pd.DataFrame:
        t0 = datetime.now()
        n_in = len(df)

        df, issues = self.validator.validate(df, 'shipments')

        if 'status' in df.columns:
            df['is_delayed'] = df['status'] == 'delayed'
        if 'delay_days' in df.columns:
            df['delay_bucket'] = pd.cut(
                df['delay_days'].fillna(0),
                bins=[-1, 0, 2, 7, float('inf')],
                labels=['on_time', 'minor', 'moderate', 'severe']
            )

        elapsed = (datetime.now() - t0).total_seconds() * 1000
        self.pipeline_results.append(PipelineResult('shipments', n_in, len(df), n_in - len(df), issues, elapsed))
        logger.info(f"Shipments ETL: {n_in} → {len(df)} records")
        return df

    def pipeline_summary(self) -> pd.DataFrame:
        return pd.DataFrame([
            {'source': r.source, 'records_in': r.records_in, 'records_out': r.records_out,
             'drop_rate': f"{(r.dropped/r.records_in*100):.1f}%" if r.records_in else '0%',
             'time_ms': round(r.processing_time_ms, 1)}
            for r in self.pipeline_results
        ])


if __name__ == '__main__':
    etl = SupplyChainETL()
    np.random.seed(42)

    orders = pd.DataFrame({
        'order_id': [f'ORD-{i:05d}' for i in range(1000)],
        'product_id': [f'P{np.random.randint(1,200):03d}' for _ in range(1000)],
        'quantity': np.random.randint(1, 500, 1000),
        'unit_price': np.random.uniform(10, 1000, 1000),
        'currency': np.random.choice(['USD', 'EUR', 'GBP', 'JPY'], 1000),
        'order_date': pd.date_range('2023-01-01', periods=1000, freq='8H'),
    })

    processed = etl.process_orders(orders)
    print(f"\nProcessed orders shape: {processed.shape}")
    print(f"New columns: {[c for c in processed.columns if c not in orders.columns]}")
    print(f"\nPipeline summary:\n{etl.pipeline_summary()}")
