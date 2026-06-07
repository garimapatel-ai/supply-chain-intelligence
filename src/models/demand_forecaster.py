"""
Demand Forecasting Engine
Temporal Fusion Transformer + N-BEATS + Prophet Ensemble.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────
# N-BEATS Block
# ──────────────────────────────────────────
class NBeatsBlock(nn.Module):
    """N-BEATS basic block with fully connected stack."""

    def __init__(self, input_size: int, theta_size: int, hidden_dim: int = 256,
                 n_layers: int = 4):
        super().__init__()
        layers = [nn.Linear(input_size, hidden_dim), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        self.fc = nn.Sequential(*layers)

        self.theta_b = nn.Linear(hidden_dim, theta_size)  # Backcast
        self.theta_f = nn.Linear(hidden_dim, theta_size)  # Forecast

        self.backcast_fc = nn.Linear(theta_size, input_size)
        self.forecast_fc = nn.Linear(theta_size, input_size)

    def forward(self, x):
        h = self.fc(x)
        backcast = self.backcast_fc(self.theta_b(h))
        forecast = self.forecast_fc(self.theta_f(h))
        return backcast, forecast


class NBeatsModel(nn.Module):
    """N-BEATS: Neural Basis Expansion Analysis for Time Series."""

    def __init__(self, input_size: int = 30, forecast_size: int = 14,
                 n_stacks: int = 3, n_blocks: int = 3, hidden_dim: int = 256):
        super().__init__()
        self.input_size = input_size
        self.forecast_size = forecast_size

        self.blocks = nn.ModuleList()
        for _ in range(n_stacks):
            for _ in range(n_blocks):
                self.blocks.append(NBeatsBlock(input_size, hidden_dim // 4, hidden_dim))

        self.output_proj = nn.Linear(input_size, forecast_size)

    def forward(self, x):
        residual = x
        forecast = torch.zeros_like(x)

        for block in self.blocks:
            backcast, block_forecast = block(residual)
            residual = residual - backcast
            forecast = forecast + block_forecast

        return self.output_proj(forecast)


# ──────────────────────────────────────────
# Temporal Fusion Transformer (Simplified)
# ──────────────────────────────────────────
class GatedResidualNetwork(nn.Module):
    """GRN component of TFT."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.gate = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(output_dim)
        self.skip = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        h = self.dropout(h)
        gate = torch.sigmoid(self.gate(h))
        output = gate * self.fc2(h)
        return self.layer_norm(output + self.skip(x))


class TemporalFusionTransformer(nn.Module):
    """Simplified TFT for demand forecasting."""

    def __init__(self, input_dim: int = 7, hidden_dim: int = 128,
                 n_heads: int = 4, seq_len: int = 30, forecast_len: int = 14):
        super().__init__()
        self.seq_len = seq_len
        self.forecast_len = forecast_len

        # Variable selection
        self.var_selection = GatedResidualNetwork(input_dim, hidden_dim, hidden_dim)

        # Temporal processing
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers=2,
                           batch_first=True, dropout=0.1)

        # Multi-head attention for interpretable temporal patterns
        self.attention = nn.MultiheadAttention(hidden_dim, n_heads, batch_first=True, dropout=0.1)

        # Output
        self.grn_output = GatedResidualNetwork(hidden_dim, hidden_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # Variable selection
        selected = self.var_selection(x)

        # LSTM encoding
        lstm_out, _ = self.lstm(selected)

        # Self-attention
        attn_out, attn_weights = self.attention(lstm_out, lstm_out, lstm_out)

        # Output projection
        output = self.grn_output(attn_out + lstm_out)
        forecast = self.output_proj(output[:, -self.forecast_len:, :])

        return forecast.squeeze(-1)


# ──────────────────────────────────────────
# Prophet Wrapper
# ──────────────────────────────────────────
class ProphetForecaster:
    """Prophet wrapper for baseline forecasting."""

    def __init__(self):
        self.model = None

    def fit_predict(self, dates: pd.Series, values: pd.Series,
                    periods: int = 14) -> np.ndarray:
        """Fit Prophet and forecast."""
        try:
            from prophet import Prophet
            df = pd.DataFrame({'ds': dates, 'y': values})
            self.model = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                                daily_seasonality=False)
            self.model.fit(df)
            future = self.model.make_future_dataframe(periods=periods)
            forecast = self.model.predict(future)
            return forecast['yhat'].values[-periods:]
        except ImportError:
            # Simple exponential smoothing fallback
            alpha = 0.3
            vals = values.values
            smoothed = [vals[0]]
            for v in vals[1:]:
                smoothed.append(alpha * v + (1 - alpha) * smoothed[-1])
            trend = (smoothed[-1] - smoothed[-periods]) / max(periods, 1)
            return np.array([smoothed[-1] + trend * i for i in range(1, periods + 1)])


# ──────────────────────────────────────────
# Time Series Dataset
# ──────────────────────────────────────────
class DemandDataset(Dataset):
    """Dataset for demand time series forecasting."""

    def __init__(self, demand_df: pd.DataFrame, seq_len: int = 30, forecast_len: int = 14):
        self.seq_len = seq_len
        self.forecast_len = forecast_len
        self.samples = self._prepare(demand_df)

    def _prepare(self, df: pd.DataFrame) -> List[Tuple[np.ndarray, np.ndarray]]:
        samples = []
        for product_id, group in df.groupby('product_id'):
            group = group.sort_values('date')
            values = group['demand'].values.astype(np.float32)
            features = group[['demand', 'day_of_week', 'month', 'is_weekend',
                              'is_holiday_season']].values.astype(np.float32)

            # Normalize
            mean, std = values.mean(), values.std() + 1e-8
            features[:, 0] = (features[:, 0] - mean) / std

            # Add time index and trend
            time_idx = np.arange(len(features)).reshape(-1, 1) / len(features)
            features = np.hstack([features, time_idx, np.ones((len(features), 1)) * mean / 10000])

            for i in range(len(features) - self.seq_len - self.forecast_len):
                x = features[i:i + self.seq_len]
                y = values[i + self.seq_len:i + self.seq_len + self.forecast_len]
                y_norm = (y - mean) / std
                samples.append((x, y_norm))

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.FloatTensor(x), torch.FloatTensor(y)


# ──────────────────────────────────────────
# Ensemble Forecaster
# ──────────────────────────────────────────
class DemandForecaster:
    """Ensemble demand forecaster: TFT + N-BEATS + Prophet."""

    def __init__(self, seq_len: int = 30, forecast_len: int = 14):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.seq_len = seq_len
        self.forecast_len = forecast_len

        self.tft = TemporalFusionTransformer(
            input_dim=7, hidden_dim=128, seq_len=seq_len, forecast_len=forecast_len
        ).to(self.device)

        self.nbeats = NBeatsModel(
            input_size=seq_len, forecast_size=forecast_len
        ).to(self.device)

        self.prophet = ProphetForecaster()

        logger.info(f"TFT params: {sum(p.numel() for p in self.tft.parameters()):,}")
        logger.info(f"N-BEATS params: {sum(p.numel() for p in self.nbeats.parameters()):,}")

    def train(self, demand_df: pd.DataFrame, epochs: int = 30, batch_size: int = 64):
        """Train TFT and N-BEATS models."""
        logger.info("=" * 60)
        logger.info("TRAINING DEMAND FORECASTING ENSEMBLE")
        logger.info("=" * 60)

        dataset = DemandDataset(demand_df, self.seq_len, self.forecast_len)
        if len(dataset) == 0:
            logger.warning("No samples generated. Check data format.")
            return

        train_size = int(0.85 * len(dataset))
        val_size = len(dataset) - train_size
        train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

        train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_dl = DataLoader(val_ds, batch_size=batch_size)

        # Train TFT
        logger.info("\n--- Training Temporal Fusion Transformer ---")
        self._train_model(self.tft, train_dl, val_dl, epochs, "TFT")

        # Train N-BEATS
        logger.info("\n--- Training N-BEATS ---")
        nbeats_train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        nbeats_val_dl = DataLoader(val_ds, batch_size=batch_size)
        self._train_nbeats(nbeats_train_dl, nbeats_val_dl, epochs)

        logger.info("\n✅ Ensemble training complete!")

    def _train_model(self, model, train_dl, val_dl, epochs, name):
        """Train a single model."""
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
        criterion = nn.MSELoss()

        for epoch in range(epochs):
            model.train()
            train_loss = 0
            for x, y in train_dl:
                x, y = x.to(self.device), y.to(self.device)
                pred = model(x)
                if pred.shape != y.shape:
                    pred = pred[:, :y.shape[1]] if pred.dim() > 1 else pred
                loss = criterion(pred, y)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item()

            model.eval()
            val_loss = 0
            with torch.no_grad():
                for x, y in val_dl:
                    x, y = x.to(self.device), y.to(self.device)
                    pred = model(x)
                    if pred.shape != y.shape:
                        pred = pred[:, :y.shape[1]] if pred.dim() > 1 else pred
                    val_loss += criterion(pred, y).item()

            train_loss /= max(len(train_dl), 1)
            val_loss /= max(len(val_dl), 1)
            scheduler.step(val_loss)

            if (epoch + 1) % 5 == 0:
                logger.info(f"  {name} Epoch {epoch+1}/{epochs} | "
                           f"Train: {train_loss:.4f} | Val: {val_loss:.4f}")

    def _train_nbeats(self, train_dl, val_dl, epochs):
        """Train N-BEATS model using only demand values."""
        optimizer = torch.optim.Adam(self.nbeats.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        for epoch in range(epochs):
            self.nbeats.train()
            train_loss = 0
            for x, y in train_dl:
                x_demand = x[:, :, 0].to(self.device)  # Only demand column
                y = y.to(self.device)
                pred = self.nbeats(x_demand)
                loss = criterion(pred, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            if (epoch + 1) % 5 == 0:
                logger.info(f"  N-BEATS Epoch {epoch+1}/{epochs} | Loss: {train_loss/max(len(train_dl),1):.4f}")

    @torch.no_grad()
    def predict(self, history: np.ndarray) -> Dict[str, np.ndarray]:
        """Ensemble prediction from all models."""
        self.tft.eval()
        self.nbeats.eval()

        x_tensor = torch.FloatTensor(history).unsqueeze(0).to(self.device)

        tft_pred = self.tft(x_tensor).cpu().numpy()[0]
        nbeats_pred = self.nbeats(x_tensor[:, :, 0]).cpu().numpy()[0]

        # Weighted ensemble
        ensemble = 0.5 * tft_pred + 0.5 * nbeats_pred

        return {
            'tft': tft_pred,
            'nbeats': nbeats_pred,
            'ensemble': ensemble
        }


if __name__ == '__main__':
    try:
        demand = pd.read_csv('data/raw/demand.csv')
        demand['date'] = pd.to_datetime(demand['date'])
    except FileNotFoundError:
        from utils.data_generator import SupplyChainDataGenerator
        gen = SupplyChainDataGenerator(n_transactions=10000)
        data = gen.generate_all()
        demand = data['demand']

    forecaster = DemandForecaster(seq_len=30, forecast_len=14)
    forecaster.train(demand, epochs=15, batch_size=64)

    # Test prediction
    test_history = np.random.randn(30, 7).astype(np.float32)
    predictions = forecaster.predict(test_history)
    print(f"\nForecast (14 days):")
    print(f"  TFT:     {predictions['tft'][:5]}")
    print(f"  N-BEATS: {predictions['nbeats'][:5]}")
    print(f"  Ensemble:{predictions['ensemble'][:5]}")
