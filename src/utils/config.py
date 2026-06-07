"""Central configuration for the Supply Chain Intelligence Platform."""

from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class DataConfig:
    n_products: int = 500
    n_suppliers: int = 200
    n_warehouses: int = 50
    n_days: int = 730
    n_transactions: int = 50_000_000
    data_dir: str = 'data'


@dataclass
class ForecastingConfig:
    horizon_days: int = 90
    history_days: int = 365
    n_lags: List[int] = field(default_factory=lambda: [1, 2, 3, 7, 14, 28, 56])
    rolling_windows: List[int] = field(default_factory=lambda: [7, 14, 28, 90])
    prophet_seasonality: str = 'auto'
    tft_hidden_size: int = 64
    tft_attention_head_size: int = 4
    nbeats_stacks: int = 30
    ensemble_weights: Dict[str, float] = field(default_factory=lambda: {
        'prophet': 0.2, 'nbeats': 0.35, 'tft': 0.45
    })


@dataclass
class DisruptionConfig:
    xgb_n_estimators: int = 300
    xgb_max_depth: int = 6
    lgbm_n_estimators: int = 300
    contamination: float = 0.05
    risk_threshold_high: float = 0.7
    risk_threshold_medium: float = 0.4
    alert_lead_time_days: int = 14


@dataclass
class OptimizationConfig:
    default_service_level: float = 0.95
    holding_cost_rate: float = 0.25
    ordering_cost: float = 50.0
    monte_carlo_simulations: int = 10_000
    planning_horizon_days: int = 90


@dataclass
class StreamingConfig:
    kafka_bootstrap: str = 'localhost:9092'
    topics: List[str] = field(default_factory=lambda: [
        'orders', 'shipments', 'inventory', 'iot-sensors',
        'supplier-updates', 'disruption-alerts'
    ])
    batch_size: int = 1000
    consumer_group: str = 'supply-chain-consumer'


@dataclass
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    forecasting: ForecastingConfig = field(default_factory=ForecastingConfig)
    disruption: DisruptionConfig = field(default_factory=DisruptionConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    mlflow_uri: str = 'mlruns'
    wandb_project: str = 'supply-chain-intelligence'
    seed: int = 42
    device: str = 'auto'


CONFIG = AppConfig()
