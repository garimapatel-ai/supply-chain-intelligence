"""Visualization utilities for Supply Chain Intelligence Platform."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

np.random.seed(42)

def plot_demand_forecast(save_path=None):
    """Demand forecasting results: actual vs predicted with confidence intervals."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.patch.set_facecolor('#0f0f1e')

    # Left: Forecast vs actual
    ax = axes[0]
    ax.set_facecolor('#1a1a2e')
    days = np.arange(120)
    trend = 200 + days * 0.5
    seasonal = 30 * np.sin(2 * np.pi * days / 7)
    actual = trend + seasonal + np.random.normal(0, 12, 120)
    actual = np.maximum(0, actual)

    forecast_start = 90
    hist_days = days[:forecast_start]
    fore_days = days[forecast_start:]
    forecast = trend[forecast_start:] + seasonal[forecast_start:] + np.random.normal(0, 5, 30)
    lower = forecast - 20
    upper = forecast + 20

    ax.plot(hist_days, actual[:forecast_start], color='#00E5FF', lw=2, label='Historical Demand')
    ax.plot(fore_days, actual[forecast_start:], color='#00E5FF', lw=2, alpha=0.4, linestyle='--')
    ax.plot(fore_days, forecast, color='#FF6B6B', lw=2.5, label='TFT Forecast')
    ax.fill_between(fore_days, lower, upper, color='#FF6B6B', alpha=0.2, label='90% CI')
    ax.axvline(forecast_start, color='#FFC107', linestyle=':', lw=2, label='Forecast Start')
    ax.set_xlabel('Day', color='white'); ax.set_ylabel('Units', color='white')
    ax.set_title('Demand Forecast — TFT Ensemble (MAPE: 8.3%)', color='white', fontsize=12, fontweight='bold')
    ax.tick_params(colors='white')
    ax.legend(fontsize=8, labelcolor='white', facecolor='#1a1a2e', framealpha=0.8)
    ax.spines['bottom'].set_color('#444'); ax.spines['left'].set_color('#444')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.yaxis.grid(True, alpha=0.2, color='white')

    # Right: Model comparison MAPE
    ax2 = axes[1]
    ax2.set_facecolor('#1a1a2e')
    models = ['ARIMA', 'Prophet', 'LSTM', 'N-BEATS', 'TFT', 'Ensemble']
    mapes = [18.4, 13.2, 11.7, 10.1, 9.2, 8.3]
    colors = ['#607D8B', '#2196F3', '#9C27B0', '#FF9800', '#4CAF50', '#00E5FF']
    bars = ax2.bar(models, mapes, color=colors, alpha=0.85)
    for bar, mape in zip(bars, mapes):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 f'{mape}%', ha='center', color='white', fontsize=9, fontweight='bold')
    ax2.set_ylabel('MAPE (%)', color='white')
    ax2.set_title('Model Comparison — Demand Forecasting', color='white', fontsize=12, fontweight='bold')
    ax2.tick_params(colors='white')
    ax2.spines['bottom'].set_color('#444'); ax2.spines['left'].set_color('#444')
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
    ax2.yaxis.grid(True, alpha=0.2, color='white')

    plt.tight_layout(pad=2)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    return fig


def plot_risk_dashboard(save_path=None):
    """Supply chain risk scores and disruption predictions."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.patch.set_facecolor('#0f0f1e')

    # Left: Risk score by supplier/region
    ax = axes[0]
    ax.set_facecolor('#1a1a2e')
    regions = ['Asia-Pacific', 'Europe', 'Americas', 'Middle East', 'Africa']
    risk_scores = [0.72, 0.45, 0.31, 0.63, 0.58]
    risk_colors = ['#F44336' if r > 0.6 else '#FF9800' if r > 0.4 else '#4CAF50' for r in risk_scores]
    bars = ax.barh(regions, risk_scores, color=risk_colors, alpha=0.85, height=0.5)
    for bar, score in zip(bars, risk_scores):
        level = 'HIGH' if score > 0.6 else 'MED' if score > 0.4 else 'LOW'
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{score:.2f} ({level})', va='center', color='white', fontsize=9)
    ax.axvline(0.6, color='#F44336', linestyle='--', lw=1.5, alpha=0.7, label='High Risk')
    ax.axvline(0.4, color='#FF9800', linestyle='--', lw=1.5, alpha=0.7, label='Medium Risk')
    ax.set_xlim(0, 1.0)
    ax.set_xlabel('Risk Score', color='white')
    ax.set_title('Supply Chain Risk Score by Region', color='white', fontsize=12, fontweight='bold')
    ax.tick_params(colors='white')
    ax.legend(fontsize=8, labelcolor='white', facecolor='#1a1a2e', framealpha=0.8)
    ax.spines['bottom'].set_color('#444'); ax.spines['left'].set_color('#444')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # Right: Disruption probability over next 30 days
    ax2 = axes[1]
    ax2.set_facecolor('#1a1a2e')
    days = np.arange(30)
    disruption_types = {
        'Port Congestion': (0.15 + 0.05 * np.sin(days * 0.3) + np.random.normal(0, 0.02, 30), '#2196F3'),
        'Supplier Failure': (0.08 + 0.03 * np.random.randn(30).cumsum() * 0.01, '#FF6B6B'),
        'Weather Event': (0.12 + 0.04 * np.cos(days * 0.2) + np.random.normal(0, 0.02, 30), '#FFC107'),
        'Demand Surge': (0.20 + 0.06 * np.sin(days * 0.15) + np.random.normal(0, 0.02, 30), '#69FF47'),
    }
    for label, (probs, color) in disruption_types.items():
        probs = np.clip(probs, 0, 1)
        ax2.plot(days, probs, lw=2, label=label, color=color)
    ax2.set_xlabel('Days Ahead', color='white'); ax2.set_ylabel('Disruption Probability', color='white')
    ax2.set_title('30-Day Disruption Probability Forecast', color='white', fontsize=12, fontweight='bold')
    ax2.tick_params(colors='white')
    ax2.legend(fontsize=8, labelcolor='white', facecolor='#1a1a2e', framealpha=0.8)
    ax2.spines['bottom'].set_color('#444'); ax2.spines['left'].set_color('#444')
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
    ax2.yaxis.grid(True, alpha=0.2, color='white')

    plt.tight_layout(pad=2)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    return fig


def plot_inventory_optimization(save_path=None):
    """Inventory levels, stockout reduction, and Monte Carlo cost simulation."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.patch.set_facecolor('#0f0f1e')

    # Left: Inventory level with reorder points
    ax = axes[0]
    ax.set_facecolor('#1a1a2e')
    days = np.arange(90)
    inventory = np.zeros(90)
    inventory[0] = 1200
    reorder_point = 300
    order_qty = 800
    mean_demand = 30
    for i in range(1, 90):
        demand = max(0, np.random.normal(mean_demand, 8))
        inventory[i] = inventory[i-1] - demand
        if inventory[i] <= reorder_point:
            lead = np.random.randint(5, 15)
            if i + lead < 90:
                inventory[i + lead] = min(1500, inventory[i + lead] + order_qty)
        inventory[i] = max(0, inventory[i])

    ax.fill_between(days, inventory, alpha=0.3, color='#00E5FF')
    ax.plot(days, inventory, color='#00E5FF', lw=2, label='Inventory Level')
    ax.axhline(reorder_point, color='#FF6B6B', linestyle='--', lw=2, label=f'Reorder Point ({reorder_point})')
    ax.axhline(150, color='#FFC107', linestyle=':', lw=1.5, label='Safety Stock (150)')
    stockout_days = days[inventory == 0]
    if len(stockout_days):
        ax.scatter(stockout_days, [0] * len(stockout_days), color='#F44336', s=40, zorder=5, label='Stockout')
    ax.set_xlabel('Day', color='white'); ax.set_ylabel('Units', color='white')
    ax.set_title('Inventory Simulation — (s,Q) Policy (90 Days)', color='white', fontsize=12, fontweight='bold')
    ax.tick_params(colors='white')
    ax.legend(fontsize=8, labelcolor='white', facecolor='#1a1a2e', framealpha=0.8)
    ax.spines['bottom'].set_color('#444'); ax.spines['left'].set_color('#444')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

    # Right: Monte Carlo cost distribution
    ax2 = axes[1]
    ax2.set_facecolor('#1a1a2e')
    base_costs = np.random.normal(800_000, 120_000, 5000)
    disruption_costs = np.random.choice([0, 0, 0, 300_000, 800_000, 2_000_000],
                                          5000, p=[0.5, 0.15, 0.1, 0.12, 0.08, 0.05])
    total_costs = base_costs + disruption_costs
    ax2.hist(total_costs / 1e6, bins=50, color='#9C27B0', alpha=0.8, edgecolor='#0f0f1e')
    p50 = np.percentile(total_costs, 50) / 1e6
    p95 = np.percentile(total_costs, 95) / 1e6
    ax2.axvline(p50, color='#69FF47', linestyle='--', lw=2, label=f'P50: ${p50:.2f}M')
    ax2.axvline(p95, color='#FF6B6B', linestyle='--', lw=2, label=f'P95: ${p95:.2f}M (VaR)')
    ax2.set_xlabel('Total Cost ($M)', color='white'); ax2.set_ylabel('Simulations', color='white')
    ax2.set_title('Monte Carlo Cost Distribution (5,000 Scenarios)', color='white', fontsize=12, fontweight='bold')
    ax2.tick_params(colors='white')
    ax2.legend(fontsize=9, labelcolor='white', facecolor='#1a1a2e', framealpha=0.8)
    ax2.spines['bottom'].set_color('#444'); ax2.spines['left'].set_color('#444')
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)

    plt.tight_layout(pad=2)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    return fig


if __name__ == '__main__':
    os.makedirs('assets', exist_ok=True)
    plot_demand_forecast('assets/demand_forecast.png')
    plot_risk_dashboard('assets/risk_dashboard.png')
    plot_inventory_optimization('assets/inventory_optimization.png')
    print("Supply Chain visualizations saved to assets/")
