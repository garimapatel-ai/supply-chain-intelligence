"""
Monte Carlo Simulation — risk scenario planning for supply chain disruptions.
Models demand uncertainty, lead time variability, and disruption probability.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ScenarioResult:
    scenario_name: str
    n_simulations: int
    metric: str
    mean: float
    std: float
    p5: float
    p25: float
    p50: float
    p75: float
    p95: float
    worst_case: float
    best_case: float
    var_95: float   # Value at Risk (95th percentile loss)


@dataclass
class DisruptionScenario:
    name: str
    probability: float
    demand_shock: float       # multiplier on normal demand
    lead_time_multiplier: float
    duration_days: int
    cost_impact_usd: float


DISRUPTION_SCENARIOS = [
    DisruptionScenario('Port Congestion', 0.15, 1.3, 1.8, 14, 500_000),
    DisruptionScenario('Geopolitical Disruption', 0.08, 0.7, 3.0, 30, 2_000_000),
    DisruptionScenario('Extreme Weather', 0.12, 0.5, 2.5, 7, 800_000),
    DisruptionScenario('Supplier Failure', 0.05, 0.3, 5.0, 45, 3_000_000),
    DisruptionScenario('Demand Surge', 0.20, 2.5, 1.2, 21, 300_000),
    DisruptionScenario('No Disruption', 0.40, 1.0, 1.0, 0, 0),
]


class MonteCarloSimulator:
    """
    Monte Carlo engine for supply chain risk quantification.
    Simulates inventory levels, costs, and service levels under uncertainty.
    """

    def __init__(self, n_simulations: int = 10_000, random_state: int = 42):
        self.n_sims = n_simulations
        self.rng = np.random.RandomState(random_state)
        self.results: List[ScenarioResult] = []
        logger.info(f"Monte Carlo simulator initialized: {n_simulations:,} simulations")

    def simulate_demand(self, mean_demand: float, cv: float = 0.2,
                        horizon_days: int = 90) -> np.ndarray:
        """
        Simulate daily demand trajectories.
        Returns (n_sims, horizon_days) array.
        """
        std = mean_demand * cv
        # Correlated daily demand using AR(1) process
        rho = 0.3   # autocorrelation
        noise = self.rng.normal(0, std, (self.n_sims, horizon_days))
        demand = np.zeros((self.n_sims, horizon_days))
        demand[:, 0] = mean_demand + noise[:, 0]
        for t in range(1, horizon_days):
            demand[:, t] = mean_demand + rho * (demand[:, t-1] - mean_demand) + noise[:, t]
        return np.maximum(0, demand)

    def simulate_lead_times(self, mean_lt: float, std_lt: float,
                             n_orders: int = 10) -> np.ndarray:
        """Simulate lead time distributions (log-normal)."""
        sigma = np.sqrt(np.log(1 + (std_lt / mean_lt) ** 2))
        mu = np.log(mean_lt) - sigma ** 2 / 2
        return self.rng.lognormal(mu, sigma, (self.n_sims, n_orders))

    def simulate_disruption_impact(self, base_cost: float = 1_000_000) -> np.ndarray:
        """Simulate cost impact under various disruption scenarios."""
        disruption_probs = [s.probability for s in DISRUPTION_SCENARIOS]
        disruption_costs = [s.cost_impact_usd for s in DISRUPTION_SCENARIOS]

        scenario_indices = self.rng.choice(
            len(DISRUPTION_SCENARIOS), size=self.n_sims, p=disruption_probs
        )
        base_costs = self.rng.normal(base_cost, base_cost * 0.1, self.n_sims)
        disruption_costs_sim = np.array([disruption_costs[i] for i in scenario_indices])
        total_costs = base_costs + disruption_costs_sim * self.rng.uniform(0.5, 1.5, self.n_sims)
        return total_costs

    def simulate_inventory_policy(self, initial_stock: float, reorder_point: float,
                                   order_qty: float, mean_demand: float,
                                   mean_lead_time: float, horizon_days: int = 90) -> Dict:
        """
        Simulate (s, Q) inventory policy over a planning horizon.
        Returns service level, avg inventory, and stockout risk.
        """
        demand_sims = self.simulate_demand(mean_demand, horizon_days=horizon_days)
        lt_sims = self.simulate_lead_times(mean_lead_time, mean_lead_time * 0.3, n_orders=20)

        stockouts = np.zeros(self.n_sims)
        avg_inventory = np.zeros(self.n_sims)
        total_orders = np.zeros(self.n_sims)

        for sim in range(self.n_sims):
            inventory = initial_stock
            in_transit = 0
            lt_idx = 0
            inv_history = []

            for day in range(horizon_days):
                inventory -= demand_sims[sim, day]
                inv_history.append(max(0, inventory))

                if inventory < 0:
                    stockouts[sim] += abs(inventory)
                    inventory = 0

                if inventory <= reorder_point and in_transit == 0:
                    in_transit = order_qty
                    lt = lt_sims[sim, lt_idx % 20]
                    lt_idx += 1
                    receive_day = day + int(lt)
                    if receive_day < horizon_days:
                        inventory += order_qty
                    total_orders[sim] += 1
                    in_transit = 0

            avg_inventory[sim] = np.mean(inv_history)

        service_level = 1 - (stockouts > 0).mean()
        return {
            'service_level': round(service_level, 4),
            'avg_inventory': round(avg_inventory.mean(), 1),
            'avg_orders': round(total_orders.mean(), 1),
            'stockout_risk': round((stockouts > 0).mean(), 4),
            'p95_stockout_units': round(np.percentile(stockouts, 95), 1),
        }

    def run_scenario_analysis(self, metric_name: str,
                               simulated_values: np.ndarray,
                               scenario_name: str = 'base') -> ScenarioResult:
        """Compute full distributional statistics for a simulated metric."""
        result = ScenarioResult(
            scenario_name=scenario_name,
            n_simulations=self.n_sims,
            metric=metric_name,
            mean=round(float(simulated_values.mean()), 2),
            std=round(float(simulated_values.std()), 2),
            p5=round(float(np.percentile(simulated_values, 5)), 2),
            p25=round(float(np.percentile(simulated_values, 25)), 2),
            p50=round(float(np.percentile(simulated_values, 50)), 2),
            p75=round(float(np.percentile(simulated_values, 75)), 2),
            p95=round(float(np.percentile(simulated_values, 95)), 2),
            worst_case=round(float(simulated_values.max()), 2),
            best_case=round(float(simulated_values.min()), 2),
            var_95=round(float(np.percentile(simulated_values, 95) - simulated_values.mean()), 2)
        )
        self.results.append(result)
        return result

    def full_risk_analysis(self, product_config: Dict) -> Dict:
        """Run complete Monte Carlo risk analysis for a product."""
        name = product_config.get('product_id', 'PROD-001')
        logger.info(f"Running Monte Carlo risk analysis for {name} ({self.n_sims:,} simulations)...")

        demand_sims = self.simulate_demand(
            product_config['mean_demand'], product_config.get('demand_cv', 0.25)
        )
        cost_sims = self.simulate_disruption_impact(product_config.get('base_cost', 500_000))
        inv_results = self.simulate_inventory_policy(
            initial_stock=product_config.get('initial_stock', 1000),
            reorder_point=product_config.get('reorder_point', 200),
            order_qty=product_config.get('order_qty', 500),
            mean_demand=product_config['mean_demand'],
            mean_lead_time=product_config.get('mean_lead_time', 14),
        )

        demand_scenario = self.run_scenario_analysis('daily_demand', demand_sims.mean(axis=1), name)
        cost_scenario = self.run_scenario_analysis('total_cost_usd', cost_sims, name)

        return {
            'product_id': name,
            'demand_risk': {'mean': demand_scenario.mean, 'p95': demand_scenario.p95, 'var_95': demand_scenario.var_95},
            'cost_risk': {'mean': cost_scenario.mean, 'p95': cost_scenario.p95, 'var_95': cost_scenario.var_95},
            'inventory_policy': inv_results,
            'n_simulations': self.n_sims,
        }


if __name__ == '__main__':
    sim = MonteCarloSimulator(n_simulations=5000)

    product = {
        'product_id': 'PROD-LAPTOP-X1',
        'mean_demand': 150,
        'demand_cv': 0.30,
        'base_cost': 800_000,
        'initial_stock': 2000,
        'reorder_point': 300,
        'order_qty': 800,
        'mean_lead_time': 21,
    }

    results = sim.full_risk_analysis(product)
    print(f"\nMonte Carlo Risk Analysis — {results['product_id']}")
    print(f"Demand: mean={results['demand_risk']['mean']:.1f}, P95={results['demand_risk']['p95']:.1f}")
    print(f"Cost: mean=${results['cost_risk']['mean']:,.0f}, P95=${results['cost_risk']['p95']:,.0f}")
    print(f"Inventory Policy: {results['inventory_policy']}")
