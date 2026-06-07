"""
Synthetic Supply Chain Data Generator
Generates realistic multi-supplier, multi-product transaction data.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
np.random.seed(42)


class SupplyChainDataGenerator:
    """Generate realistic supply chain transaction data."""

    PRODUCTS = [f'PROD_{str(i).zfill(4)}' for i in range(1, 201)]
    SUPPLIERS = [f'SUP_{str(i).zfill(3)}' for i in range(1, 51)]
    WAREHOUSES = ['US-East', 'US-West', 'US-Central', 'EU-West', 'EU-East',
                  'APAC-East', 'APAC-South', 'LATAM', 'MEA']
    CATEGORIES = ['Electronics', 'Raw Materials', 'Packaging', 'Chemicals',
                  'Components', 'Machinery', 'Textiles', 'Food & Beverage']
    COUNTRIES = ['US', 'China', 'Germany', 'Japan', 'India', 'Mexico',
                 'Vietnam', 'Brazil', 'UK', 'South Korea', 'Taiwan',
                 'Thailand', 'Italy', 'Canada', 'Turkey']

    def __init__(self, n_transactions: int = 500000, n_days: int = 1095):
        self.n_transactions = n_transactions
        self.n_days = n_days  # 3 years
        self.start_date = datetime(2022, 1, 1)

    def generate_transactions(self) -> pd.DataFrame:
        """Generate supply chain transaction records."""
        logger.info(f"Generating {self.n_transactions:,} transactions...")

        dates = [self.start_date + timedelta(days=np.random.randint(0, self.n_days))
                 for _ in range(self.n_transactions)]
        products = np.random.choice(self.PRODUCTS, self.n_transactions)
        suppliers = np.random.choice(self.SUPPLIERS, self.n_transactions)

        # Generate realistic quantities and prices
        quantities = np.clip(np.random.lognormal(6, 1.5, self.n_transactions).astype(int), 10, 100000)
        unit_prices = np.clip(np.random.lognormal(3, 1, self.n_transactions), 0.5, 5000).round(2)

        # Lead times with variability
        base_lead = np.random.choice([7, 14, 21, 30, 45, 60, 90], self.n_transactions,
                                      p=[0.15, 0.25, 0.2, 0.15, 0.1, 0.1, 0.05])
        lead_time_actual = np.clip(base_lead + np.random.normal(0, 5, self.n_transactions).astype(int),
                                    1, 180)

        # Quality scores
        quality_scores = np.clip(np.random.beta(8, 2, self.n_transactions) * 100, 50, 100).round(1)

        # Disruption flags (~5% disruption rate)
        disruption_prob = np.random.random(self.n_transactions)
        is_disrupted = (disruption_prob < 0.05).astype(int)

        # Increase disruptions during certain periods (COVID simulation)
        date_arr = pd.to_datetime(dates)
        covid_mask = (date_arr >= '2022-01-01') & (date_arr <= '2022-06-30')
        is_disrupted[covid_mask] = (np.random.random(covid_mask.sum()) < 0.15).astype(int)

        df = pd.DataFrame({
            'transaction_id': [f'TXN_{str(i).zfill(8)}' for i in range(1, self.n_transactions + 1)],
            'date': dates,
            'product_id': products,
            'supplier_id': suppliers,
            'warehouse': np.random.choice(self.WAREHOUSES, self.n_transactions),
            'country_origin': np.random.choice(self.COUNTRIES, self.n_transactions),
            'category': np.random.choice(self.CATEGORIES, self.n_transactions),
            'quantity': quantities,
            'unit_price_usd': unit_prices,
            'total_value_usd': (quantities * unit_prices).round(2),
            'lead_time_planned_days': base_lead,
            'lead_time_actual_days': lead_time_actual,
            'lead_time_variance_days': lead_time_actual - base_lead,
            'quality_score': quality_scores,
            'defect_rate_pct': np.clip(100 - quality_scores + np.random.normal(0, 2, self.n_transactions), 0, 50).round(2),
            'is_disrupted': is_disrupted,
            'disruption_type': np.where(is_disrupted, np.random.choice(
                ['delay', 'shortage', 'quality_issue', 'logistics', 'force_majeure'],
                self.n_transactions), 'none'),
            'on_time_delivery': (lead_time_actual <= base_lead + 3).astype(int),
            'inventory_level': np.clip(np.random.normal(5000, 2000, self.n_transactions).astype(int), 0, 50000),
            'reorder_point': np.random.randint(500, 3000, self.n_transactions),
            'safety_stock': np.random.randint(200, 1500, self.n_transactions),
        })

        df['date'] = pd.to_datetime(df['date'])
        return df.sort_values('date').reset_index(drop=True)

    def generate_demand_data(self) -> pd.DataFrame:
        """Generate daily demand time series with seasonality."""
        logger.info("Generating demand time series...")
        dates = pd.date_range(self.start_date, periods=self.n_days, freq='D')
        products = self.PRODUCTS[:50]  # Top 50 products

        records = []
        for product in products:
            base_demand = np.random.uniform(100, 2000)
            trend = np.random.uniform(-0.5, 2)
            seasonal_amp = np.random.uniform(0.1, 0.4) * base_demand

            for i, date in enumerate(dates):
                # Trend + Seasonality + Noise
                demand = (base_demand +
                          trend * i / 365 +
                          seasonal_amp * np.sin(2 * np.pi * i / 365) +
                          seasonal_amp * 0.5 * np.sin(2 * np.pi * i / 7) +
                          np.random.normal(0, base_demand * 0.1))

                # Holiday spikes
                if date.month == 12:
                    demand *= np.random.uniform(1.2, 1.8)
                elif date.month == 11 and date.day > 20:
                    demand *= np.random.uniform(1.3, 1.6)

                records.append({
                    'date': date,
                    'product_id': product,
                    'demand': max(0, int(demand)),
                    'day_of_week': date.dayofweek,
                    'month': date.month,
                    'is_weekend': int(date.dayofweek >= 5),
                    'is_holiday_season': int(date.month in [11, 12]),
                })

        return pd.DataFrame(records)

    def generate_supplier_risk_data(self) -> pd.DataFrame:
        """Generate supplier risk scores."""
        logger.info("Generating supplier risk data...")
        records = []
        for sup in self.SUPPLIERS:
            records.append({
                'supplier_id': sup,
                'country': np.random.choice(self.COUNTRIES),
                'reliability_score': round(np.random.beta(7, 3) * 100, 1),
                'financial_health_score': round(np.random.beta(6, 4) * 100, 1),
                'geopolitical_risk': round(np.random.beta(3, 7) * 100, 1),
                'quality_consistency': round(np.random.beta(8, 2) * 100, 1),
                'lead_time_reliability': round(np.random.beta(7, 3) * 100, 1),
                'capacity_utilization_pct': round(np.random.uniform(40, 95), 1),
                'years_relationship': np.random.randint(1, 20),
                'contract_value_usd': round(np.random.lognormal(14, 1.5)),
                'risk_tier': np.random.choice(['Low', 'Medium', 'High'], p=[0.5, 0.35, 0.15]),
            })
        return pd.DataFrame(records)

    def generate_all(self, output_dir: str = 'data') -> dict:
        """Generate all datasets."""
        os.makedirs(f'{output_dir}/raw', exist_ok=True)
        os.makedirs(f'{output_dir}/processed', exist_ok=True)

        transactions = self.generate_transactions()
        demand = self.generate_demand_data()
        suppliers = self.generate_supplier_risk_data()

        transactions.to_csv(f'{output_dir}/raw/transactions.csv', index=False)
        demand.to_csv(f'{output_dir}/raw/demand.csv', index=False)
        suppliers.to_csv(f'{output_dir}/raw/suppliers.csv', index=False)

        logger.info(f"\n{'='*60}")
        logger.info(f"SUPPLY CHAIN DATA GENERATION COMPLETE")
        logger.info(f"{'='*60}")
        logger.info(f"  Transactions: {len(transactions):,} records")
        logger.info(f"  Demand series: {len(demand):,} records")
        logger.info(f"  Suppliers: {len(suppliers)} records")
        logger.info(f"  Disruption rate: {transactions['is_disrupted'].mean():.1%}")
        logger.info(f"  On-time delivery: {transactions['on_time_delivery'].mean():.1%}")
        logger.info(f"  Total value: ${transactions['total_value_usd'].sum():,.0f}")

        return {'transactions': transactions, 'demand': demand, 'suppliers': suppliers}


if __name__ == '__main__':
    gen = SupplyChainDataGenerator(n_transactions=500000)
    data = gen.generate_all()
