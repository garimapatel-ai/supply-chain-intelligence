"""
Time Series Feature Engineering — lag features, rolling stats, seasonal decomposition,
and Fourier transforms for demand forecasting models.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TimeSeriesFeatureEngineer:
    """
    Generates 50+ time series features from raw demand data.
    Includes lags, rolling statistics, seasonal indicators, and trend components.
    """

    def __init__(self, target_col: str = 'demand',
                 date_col: str = 'date',
                 group_col: Optional[str] = 'product_id'):
        self.target_col = target_col
        self.date_col = date_col
        self.group_col = group_col

    def generate_lag_features(self, df: pd.DataFrame,
                               lags: List[int] = None) -> pd.DataFrame:
        """Generate lag features for the target column."""
        lags = lags or [1, 2, 3, 7, 14, 28, 56]
        df = df.sort_values(self.date_col)

        for lag in lags:
            if self.group_col and self.group_col in df.columns:
                df[f'{self.target_col}_lag_{lag}'] = df.groupby(self.group_col)[self.target_col].shift(lag)
            else:
                df[f'{self.target_col}_lag_{lag}'] = df[self.target_col].shift(lag)

        logger.debug(f"Generated {len(lags)} lag features")
        return df

    def generate_rolling_features(self, df: pd.DataFrame,
                                   windows: List[int] = None) -> pd.DataFrame:
        """Generate rolling mean, std, min, max features."""
        windows = windows or [7, 14, 28, 90]
        df = df.sort_values(self.date_col)

        for w in windows:
            if self.group_col and self.group_col in df.columns:
                grouped = df.groupby(self.group_col)[self.target_col]
                df[f'{self.target_col}_roll_mean_{w}'] = grouped.transform(lambda x: x.shift(1).rolling(w).mean())
                df[f'{self.target_col}_roll_std_{w}'] = grouped.transform(lambda x: x.shift(1).rolling(w).std())
                df[f'{self.target_col}_roll_max_{w}'] = grouped.transform(lambda x: x.shift(1).rolling(w).max())
                df[f'{self.target_col}_roll_min_{w}'] = grouped.transform(lambda x: x.shift(1).rolling(w).min())
            else:
                roll = df[self.target_col].shift(1).rolling(w)
                df[f'{self.target_col}_roll_mean_{w}'] = roll.mean()
                df[f'{self.target_col}_roll_std_{w}'] = roll.std()
                df[f'{self.target_col}_roll_max_{w}'] = roll.max()
                df[f'{self.target_col}_roll_min_{w}'] = roll.min()

        logger.debug(f"Generated {len(windows) * 4} rolling features")
        return df

    def generate_date_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract calendar and temporal features from date column."""
        df = df.copy()
        dt = pd.to_datetime(df[self.date_col])

        df['day_of_week'] = dt.dt.dayofweek
        df['day_of_month'] = dt.dt.day
        df['day_of_year'] = dt.dt.dayofyear
        df['week_of_year'] = dt.dt.isocalendar().week.astype(int)
        df['month'] = dt.dt.month
        df['quarter'] = dt.dt.quarter
        df['year'] = dt.dt.year
        df['is_weekend'] = (dt.dt.dayofweek >= 5).astype(int)
        df['is_month_start'] = dt.dt.is_month_start.astype(int)
        df['is_month_end'] = dt.dt.is_month_end.astype(int)
        df['is_quarter_end'] = dt.dt.is_quarter_end.astype(int)

        # Fourier features for seasonality
        for k in [1, 2, 3]:
            df[f'sin_week_{k}'] = np.sin(2 * np.pi * k * dt.dt.dayofyear / 365.25)
            df[f'cos_week_{k}'] = np.cos(2 * np.pi * k * dt.dt.dayofyear / 365.25)

        logger.debug("Generated 17 date/calendar features + 6 Fourier features")
        return df

    def generate_ewm_features(self, df: pd.DataFrame,
                               alphas: List[float] = None) -> pd.DataFrame:
        """Exponentially weighted moving averages — captures recent trends."""
        alphas = alphas or [0.1, 0.3, 0.5, 0.7]
        df = df.sort_values(self.date_col)

        for alpha in alphas:
            col_name = f'{self.target_col}_ewm_{str(alpha).replace(".", "")}'
            if self.group_col and self.group_col in df.columns:
                df[col_name] = df.groupby(self.group_col)[self.target_col].transform(
                    lambda x: x.shift(1).ewm(alpha=alpha).mean()
                )
            else:
                df[col_name] = df[self.target_col].shift(1).ewm(alpha=alpha).mean()

        return df

    def generate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate all time series features."""
        logger.info(f"Generating time series features for {len(df)} rows...")
        df = self.generate_date_features(df)
        df = self.generate_lag_features(df)
        df = self.generate_rolling_features(df)
        df = self.generate_ewm_features(df)
        new_features = [c for c in df.columns if c not in [self.target_col, self.date_col, self.group_col]]
        logger.info(f"Generated {len(new_features)} time series features")
        return df


class SeasonalDecomposer:
    """Decomposes time series into trend, seasonal, and residual components."""

    def decompose(self, series: pd.Series, period: int = 7) -> Dict[str, pd.Series]:
        """Simple moving average decomposition."""
        trend = series.rolling(window=period, center=True).mean()
        detrended = series / (trend + 1e-8)

        # Seasonal component: average by period position
        seasonal_indices = detrended.groupby(np.arange(len(detrended)) % period).transform('mean')
        residual = series / (trend * seasonal_indices + 1e-8)

        return {
            'original': series,
            'trend': trend,
            'seasonal': seasonal_indices,
            'residual': residual,
        }

    def compute_seasonality_strength(self, series: pd.Series, period: int = 7) -> float:
        """Compute seasonality strength metric (0=none, 1=strong)."""
        components = self.decompose(series, period)
        resid_var = components['residual'].dropna().var()
        seasonal_resid_var = (components['seasonal'] + components['residual']).dropna().var()
        if seasonal_resid_var == 0:
            return 0.0
        return round(float(max(0, 1 - resid_var / seasonal_resid_var)), 3)


if __name__ == '__main__':
    np.random.seed(42)
    n = 365 * 2
    dates = pd.date_range('2022-01-01', periods=n, freq='D')
    trend = np.linspace(100, 150, n)
    seasonal = 20 * np.sin(2 * np.pi * np.arange(n) / 7)
    noise = np.random.normal(0, 5, n)
    demand = trend + seasonal + noise

    df = pd.DataFrame({
        'date': dates,
        'product_id': 'PROD-001',
        'demand': np.maximum(0, demand)
    })

    engineer = TimeSeriesFeatureEngineer('demand', 'date', 'product_id')
    df_feat = engineer.generate_all(df)
    print(f"\nOriginal shape: {df.shape} → With features: {df_feat.shape}")
    print(f"New features: {[c for c in df_feat.columns if c not in df.columns][:10]}...")

    decomposer = SeasonalDecomposer()
    strength = decomposer.compute_seasonality_strength(df['demand'], period=7)
    print(f"\nWeekly seasonality strength: {strength}")
