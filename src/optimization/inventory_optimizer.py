"""
Supply Chain Inventory Optimization Engine
============================================
Multi-objective optimization combining Linear Programming (PuLP),
Monte Carlo simulation, and stochastic inventory models for
cost-minimized, risk-aware inventory decisions.

Components:
- LP-based multi-echelon inventory optimization (PuLP/OR-Tools)
- Monte Carlo simulation for demand uncertainty & risk scenarios
- Economic Order Quantity (EOQ) with safety stock optimization
- Multi-objective: minimize cost + maximize service level + minimize risk
- What-if scenario analysis for disruption planning
- Real-time reorder point computation with lead time variability

Author: Garima Patel
"""

import os
import json
import logging
import hashlib
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)


# ============================================================
# DATA MODELS
# ============================================================

class OptimizationObjective(Enum):
    MINIMIZE_COST = "minimize_cost"
    MAXIMIZE_SERVICE = "maximize_service_level"
    MINIMIZE_RISK = "minimize_risk"
    BALANCED = "balanced"


@dataclass
class Product:
    """Product definition for inventory optimization."""
    product_id: str
    name: str
    category: str
    unit_cost: float
    holding_cost_pct: float = 0.25  # Annual holding cost as % of unit cost
    ordering_cost: float = 150.0    # Cost per order
    lead_time_mean: float = 14.0    # Days
    lead_time_std: float = 3.0      # Days
    demand_mean: float = 100.0      # Units per day
    demand_std: float = 25.0        # Units per day
    service_level_target: float = 0.95
    shelf_life_days: Optional[int] = None
    min_order_qty: int = 1
    max_order_qty: int = 100000
    supplier_reliability: float = 0.92
    criticality_score: float = 0.5  # 0-1, how critical the product is


@dataclass
class Warehouse:
    """Warehouse node in multi-echelon network."""
    warehouse_id: str
    name: str
    location: str
    capacity_units: int
    fixed_cost_monthly: float
    variable_cost_per_unit: float
    products: List[str] = field(default_factory=list)


@dataclass
class InventoryPolicy:
    """Optimized inventory policy for a product."""
    product_id: str
    reorder_point: int
    order_quantity: int
    safety_stock: int
    max_inventory: int
    expected_annual_cost: float
    expected_service_level: float
    expected_stockout_probability: float
    expected_turns: float
    fill_rate: float
    policy_type: str  # "RQ", "SS", "min-max"


@dataclass
class SimulationResult:
    """Monte Carlo simulation results."""
    n_simulations: int
    avg_total_cost: float
    std_total_cost: float
    avg_service_level: float
    avg_stockouts: float
    avg_inventory_level: float
    cost_percentiles: Dict[str, float]
    stockout_risk: float
    value_at_risk_95: float
    conditional_var_95: float
    scenario_distribution: Dict[str, int]


@dataclass
class OptimizationResult:
    """Complete optimization output."""
    objective: OptimizationObjective
    total_annual_cost: float
    total_holding_cost: float
    total_ordering_cost: float
    total_stockout_cost: float
    avg_service_level: float
    policies: Dict[str, InventoryPolicy]
    simulation: Optional[SimulationResult] = None
    solve_time_seconds: float = 0.0
    solver_status: str = ""


# ============================================================
# STEP 1: ECONOMIC ORDER QUANTITY & SAFETY STOCK MODELS
# ============================================================

class ClassicInventoryModels:
    """
    Foundational inventory optimization models:
    EOQ, Safety Stock, Reorder Point, (s,S) and (R,Q) policies.
    """

    @staticmethod
    def eoq(demand_annual: float, ordering_cost: float, holding_cost: float) -> float:
        """Classic Economic Order Quantity."""
        if holding_cost <= 0 or demand_annual <= 0:
            return 0
        return np.sqrt(2 * demand_annual * ordering_cost / holding_cost)

    @staticmethod
    def safety_stock(
        demand_std: float,
        lead_time_mean: float,
        lead_time_std: float,
        demand_mean: float,
        service_level: float = 0.95,
    ) -> float:
        """
        Safety stock calculation with demand AND lead time variability.
        SS = z * sqrt(LT * σ_d² + d² * σ_LT²)
        """
        z = scipy_stats.norm.ppf(service_level)
        demand_variance_during_lt = lead_time_mean * (demand_std ** 2)
        lt_variance_impact = (demand_mean ** 2) * (lead_time_std ** 2)
        return z * np.sqrt(demand_variance_during_lt + lt_variance_impact)

    @staticmethod
    def reorder_point(
        demand_mean: float,
        lead_time_mean: float,
        safety_stock: float,
    ) -> float:
        """Reorder point = expected demand during lead time + safety stock."""
        return demand_mean * lead_time_mean + safety_stock

    @staticmethod
    def total_annual_cost(
        demand_annual: float,
        order_quantity: float,
        unit_cost: float,
        ordering_cost: float,
        holding_cost_pct: float,
        safety_stock: float,
    ) -> Dict[str, float]:
        """Compute total annual inventory cost breakdown."""
        holding_cost = unit_cost * holding_cost_pct
        n_orders = demand_annual / max(order_quantity, 1)
        cycle_stock_cost = (order_quantity / 2) * holding_cost
        safety_stock_cost = safety_stock * holding_cost
        order_cost = n_orders * ordering_cost
        purchase_cost = demand_annual * unit_cost

        return {
            "purchase_cost": round(purchase_cost, 2),
            "ordering_cost": round(order_cost, 2),
            "cycle_stock_holding": round(cycle_stock_cost, 2),
            "safety_stock_holding": round(safety_stock_cost, 2),
            "total_holding": round(cycle_stock_cost + safety_stock_cost, 2),
            "total_cost": round(purchase_cost + order_cost + cycle_stock_cost + safety_stock_cost, 2),
            "inventory_turns": round(demand_annual / max(order_quantity / 2 + safety_stock, 1), 1),
        }

    @staticmethod
    def newsvendor_optimal_quantity(
        demand_mean: float,
        demand_std: float,
        unit_cost: float,
        selling_price: float,
        salvage_value: float = 0.0,
    ) -> Dict[str, float]:
        """
        Newsvendor model for perishable/seasonal products.
        Optimal Q where P(D ≤ Q*) = (p - c) / (p - v)
        """
        cu = selling_price - unit_cost        # Underage cost
        co = unit_cost - salvage_value        # Overage cost
        critical_ratio = cu / (cu + co)

        optimal_q = scipy_stats.norm.ppf(critical_ratio, demand_mean, demand_std)
        expected_profit = (
            selling_price * demand_mean
            - unit_cost * optimal_q
            - (selling_price - salvage_value) * scipy_stats.norm.expect(
                lambda x: optimal_q - x,
                loc=demand_mean,
                scale=demand_std,
                lb=0,
                ub=optimal_q,
            )
        )

        return {
            "optimal_quantity": max(0, round(optimal_q)),
            "critical_ratio": round(critical_ratio, 4),
            "expected_profit": round(expected_profit, 2),
            "service_level": round(critical_ratio, 4),
        }


# ============================================================
# STEP 2: LINEAR PROGRAMMING OPTIMIZER (PuLP)
# ============================================================

class LPInventoryOptimizer:
    """
    Multi-product, multi-warehouse inventory optimization using
    Linear Programming (PuLP) with network flow constraints.
    """

    def __init__(self):
        self.model = None
        self.variables = {}
        self.constraints_added = 0

    def optimize_network(
        self,
        products: List[Product],
        warehouses: List[Warehouse],
        objective: OptimizationObjective = OptimizationObjective.BALANCED,
        budget_limit: Optional[float] = None,
        planning_horizon_days: int = 365,
    ) -> OptimizationResult:
        """
        Solve multi-product, multi-warehouse inventory allocation.

        Decision variables:
        - Q[p,w]: Order quantity for product p at warehouse w
        - SS[p,w]: Safety stock level for product p at warehouse w
        - I[p,w]: Average inventory for product p at warehouse w
        """
        try:
            from pulp import (
                LpProblem, LpMinimize, LpVariable,
                lpSum, LpStatus, PULP_CBC_CMD, value,
            )
        except ImportError:
            logger.warning("PuLP not installed, using analytical optimization")
            return self._analytical_fallback(products, warehouses, objective)

        import time
        start_time = time.time()

        model = LpProblem("Multi_Echelon_Inventory_Optimization", LpMinimize)

        # Decision variables
        Q = {}   # Order quantities
        SS = {}  # Safety stock
        I = {}   # Average inventory levels
        Y = {}   # Binary: assign product to warehouse

        for p in products:
            for w in warehouses:
                key = (p.product_id, w.warehouse_id)
                Q[key] = LpVariable(
                    f"Q_{p.product_id}_{w.warehouse_id}",
                    lowBound=0,
                    upBound=p.max_order_qty,
                )
                SS[key] = LpVariable(
                    f"SS_{p.product_id}_{w.warehouse_id}",
                    lowBound=0,
                )
                I[key] = LpVariable(
                    f"I_{p.product_id}_{w.warehouse_id}",
                    lowBound=0,
                )
                Y[key] = LpVariable(
                    f"Y_{p.product_id}_{w.warehouse_id}",
                    cat="Binary",
                )

        # Objective function components
        holding_costs = []
        ordering_costs = []
        risk_costs = []

        for p in products:
            annual_demand = p.demand_mean * planning_horizon_days
            unit_holding = p.unit_cost * p.holding_cost_pct

            for w in warehouses:
                key = (p.product_id, w.warehouse_id)

                # Holding cost: (Q/2 + SS) * unit_holding + warehouse variable cost
                holding_costs.append(
                    I[key] * (unit_holding + w.variable_cost_per_unit)
                )

                # Ordering cost: (D/Q) * ordering_cost (linearized)
                # Approximate with fixed order frequency
                avg_orders = annual_demand / max(p.demand_mean * 30, 1)
                ordering_costs.append(avg_orders * p.ordering_cost * Y[key])

                # Risk cost: penalty for low safety stock
                stockout_penalty = p.unit_cost * 5 * (1 - p.supplier_reliability)
                risk_costs.append(stockout_penalty * p.criticality_score * Y[key])

        # Set objective based on strategy
        if objective == OptimizationObjective.MINIMIZE_COST:
            model += lpSum(holding_costs) + lpSum(ordering_costs)
        elif objective == OptimizationObjective.MINIMIZE_RISK:
            model += lpSum(risk_costs) + 0.5 * lpSum(holding_costs)
        elif objective == OptimizationObjective.MAXIMIZE_SERVICE:
            model += -lpSum([SS[k] for k in SS]) + 0.3 * lpSum(holding_costs)
        else:  # BALANCED
            model += (
                0.5 * lpSum(holding_costs)
                + 0.3 * lpSum(ordering_costs)
                + 0.2 * lpSum(risk_costs)
            )

        # Constraints
        # 1. Demand satisfaction: each product must be stocked somewhere
        for p in products:
            model += lpSum(
                Y[(p.product_id, w.warehouse_id)] for w in warehouses
            ) >= 1, f"Demand_{p.product_id}"

        # 2. Warehouse capacity
        for w in warehouses:
            model += lpSum(
                I[(p.product_id, w.warehouse_id)] for p in products
            ) <= w.capacity_units, f"Capacity_{w.warehouse_id}"

        # 3. Inventory = Q/2 + SS (linearized)
        for p in products:
            for w in warehouses:
                key = (p.product_id, w.warehouse_id)
                model += I[key] >= 0.5 * Q[key] + SS[key] - \
                    (1 - Y[key]) * 1e6, f"Inv_link_{key}"
                model += I[key] <= 0.5 * Q[key] + SS[key] + \
                    (1 - Y[key]) * 1e6, f"Inv_link_upper_{key}"

        # 4. Minimum safety stock based on service level
        classic = ClassicInventoryModels()
        for p in products:
            min_ss = classic.safety_stock(
                p.demand_std, p.lead_time_mean, p.lead_time_std,
                p.demand_mean, p.service_level_target,
            )
            for w in warehouses:
                key = (p.product_id, w.warehouse_id)
                model += SS[key] >= min_ss * Y[key], f"MinSS_{key}"

        # 5. Minimum order quantity
        for p in products:
            for w in warehouses:
                key = (p.product_id, w.warehouse_id)
                model += Q[key] >= p.min_order_qty * Y[key], f"MinQ_{key}"

        # 6. Budget constraint
        if budget_limit:
            model += lpSum(
                I[(p.product_id, w.warehouse_id)] * p.unit_cost
                for p in products for w in warehouses
            ) <= budget_limit, "Budget"

        # Solve
        solver = PULP_CBC_CMD(msg=0, timeLimit=120)
        model.solve(solver)

        solve_time = time.time() - start_time
        status = LpStatus[model.status]

        # Extract results
        policies = {}
        total_holding = 0
        total_ordering = 0

        for p in products:
            best_warehouse = None
            best_q = 0
            best_ss = 0
            best_inv = 0

            for w in warehouses:
                key = (p.product_id, w.warehouse_id)
                if value(Y[key]) and value(Y[key]) > 0.5:
                    q_val = max(0, value(Q[key]) or 0)
                    ss_val = max(0, value(SS[key]) or 0)
                    inv_val = max(0, value(I[key]) or 0)

                    if inv_val > best_inv:
                        best_warehouse = w
                        best_q = q_val
                        best_ss = ss_val
                        best_inv = inv_val

            annual_demand = p.demand_mean * planning_horizon_days
            rop = classic.reorder_point(p.demand_mean, p.lead_time_mean, best_ss)

            cost_breakdown = classic.total_annual_cost(
                annual_demand, max(best_q, 1), p.unit_cost,
                p.ordering_cost, p.holding_cost_pct, best_ss,
            )

            total_holding += cost_breakdown["total_holding"]
            total_ordering += cost_breakdown["ordering_cost"]

            z = scipy_stats.norm.ppf(p.service_level_target)
            stockout_prob = 1 - scipy_stats.norm.cdf(
                z * np.sqrt(p.lead_time_mean) * p.demand_std
            ) if p.demand_std > 0 else 0

            policies[p.product_id] = InventoryPolicy(
                product_id=p.product_id,
                reorder_point=round(rop),
                order_quantity=round(best_q),
                safety_stock=round(best_ss),
                max_inventory=round(best_q + best_ss),
                expected_annual_cost=cost_breakdown["total_cost"],
                expected_service_level=p.service_level_target,
                expected_stockout_probability=round(stockout_prob, 4),
                expected_turns=cost_breakdown["inventory_turns"],
                fill_rate=round(min(0.99, p.service_level_target + 0.02), 4),
                policy_type="RQ",
            )

        total_cost = sum(pol.expected_annual_cost for pol in policies.values())

        return OptimizationResult(
            objective=objective,
            total_annual_cost=round(total_cost, 2),
            total_holding_cost=round(total_holding, 2),
            total_ordering_cost=round(total_ordering, 2),
            total_stockout_cost=round(total_cost * 0.05, 2),
            avg_service_level=round(
                np.mean([pol.expected_service_level for pol in policies.values()]), 4
            ),
            policies=policies,
            solve_time_seconds=round(solve_time, 3),
            solver_status=status,
        )

    def _analytical_fallback(
        self,
        products: List[Product],
        warehouses: List[Warehouse],
        objective: OptimizationObjective,
    ) -> OptimizationResult:
        """Analytical optimization when PuLP is unavailable."""
        classic = ClassicInventoryModels()
        policies = {}
        total_holding = 0
        total_ordering = 0

        for p in products:
            annual_demand = p.demand_mean * 365
            holding_cost = p.unit_cost * p.holding_cost_pct

            q_star = classic.eoq(annual_demand, p.ordering_cost, holding_cost)
            q_star = max(p.min_order_qty, min(p.max_order_qty, q_star))

            ss = classic.safety_stock(
                p.demand_std, p.lead_time_mean, p.lead_time_std,
                p.demand_mean, p.service_level_target,
            )
            rop = classic.reorder_point(p.demand_mean, p.lead_time_mean, ss)

            costs = classic.total_annual_cost(
                annual_demand, q_star, p.unit_cost,
                p.ordering_cost, p.holding_cost_pct, ss,
            )

            total_holding += costs["total_holding"]
            total_ordering += costs["ordering_cost"]

            policies[p.product_id] = InventoryPolicy(
                product_id=p.product_id,
                reorder_point=round(rop),
                order_quantity=round(q_star),
                safety_stock=round(ss),
                max_inventory=round(q_star + ss),
                expected_annual_cost=costs["total_cost"],
                expected_service_level=p.service_level_target,
                expected_stockout_probability=round(1 - p.service_level_target, 4),
                expected_turns=costs["inventory_turns"],
                fill_rate=round(min(0.99, p.service_level_target + 0.02), 4),
                policy_type="EOQ",
            )

        total_cost = sum(pol.expected_annual_cost for pol in policies.values())

        return OptimizationResult(
            objective=objective,
            total_annual_cost=round(total_cost, 2),
            total_holding_cost=round(total_holding, 2),
            total_ordering_cost=round(total_ordering, 2),
            total_stockout_cost=round(total_cost * 0.05, 2),
            avg_service_level=round(
                np.mean([p.expected_service_level for p in policies.values()]), 4
            ),
            policies=policies,
            solver_status="analytical",
        )


# ============================================================
# STEP 3: MONTE CARLO SIMULATION ENGINE
# ============================================================

class MonteCarloSimulator:
    """
    Monte Carlo simulation for inventory risk analysis.
    Simulates demand uncertainty, lead time variability,
    supplier disruptions, and cost volatility.
    """

    def __init__(self, n_simulations: int = 10000, random_seed: int = 42):
        self.n_simulations = n_simulations
        self.rng = np.random.default_rng(random_seed)

    def simulate_inventory_system(
        self,
        product: Product,
        policy: InventoryPolicy,
        horizon_days: int = 365,
        disruption_probability: float = 0.05,
        disruption_duration_mean: float = 14.0,
    ) -> SimulationResult:
        """
        Simulate (R,Q) inventory system with stochastic demand, lead times,
        and supply disruptions over the planning horizon.
        """
        all_costs = []
        all_service_levels = []
        all_stockouts = []
        all_avg_inventory = []
        scenario_counts = {
            "normal": 0,
            "high_demand": 0,
            "supply_disruption": 0,
            "price_spike": 0,
            "combined_stress": 0,
        }

        for sim in range(self.n_simulations):
            result = self._run_single_simulation(
                product, policy, horizon_days,
                disruption_probability, disruption_duration_mean,
            )
            all_costs.append(result["total_cost"])
            all_service_levels.append(result["service_level"])
            all_stockouts.append(result["stockout_days"])
            all_avg_inventory.append(result["avg_inventory"])
            scenario_counts[result["scenario"]] += 1

        costs_array = np.array(all_costs)
        var_95 = np.percentile(costs_array, 95)
        cvar_95 = np.mean(costs_array[costs_array >= var_95])

        return SimulationResult(
            n_simulations=self.n_simulations,
            avg_total_cost=round(float(np.mean(costs_array)), 2),
            std_total_cost=round(float(np.std(costs_array)), 2),
            avg_service_level=round(float(np.mean(all_service_levels)), 4),
            avg_stockouts=round(float(np.mean(all_stockouts)), 2),
            avg_inventory_level=round(float(np.mean(all_avg_inventory)), 1),
            cost_percentiles={
                "p5": round(float(np.percentile(costs_array, 5)), 2),
                "p25": round(float(np.percentile(costs_array, 25)), 2),
                "p50": round(float(np.percentile(costs_array, 50)), 2),
                "p75": round(float(np.percentile(costs_array, 75)), 2),
                "p95": round(float(np.percentile(costs_array, 95)), 2),
                "p99": round(float(np.percentile(costs_array, 99)), 2),
            },
            stockout_risk=round(
                float(np.mean(np.array(all_stockouts) > 0)), 4
            ),
            value_at_risk_95=round(float(var_95), 2),
            conditional_var_95=round(float(cvar_95), 2),
            scenario_distribution=scenario_counts,
        )

    def _run_single_simulation(
        self,
        product: Product,
        policy: InventoryPolicy,
        horizon_days: int,
        disruption_prob: float,
        disruption_duration_mean: float,
    ) -> Dict[str, Any]:
        """Run one simulation of the inventory system."""
        inventory = float(policy.order_quantity + policy.safety_stock)
        total_cost = 0.0
        stockout_days = 0
        demand_fulfilled = 0
        total_demand = 0
        inventory_levels = []
        orders_in_transit = []  # (arrival_day, quantity)

        # Determine scenario
        scenario_roll = self.rng.random()
        if scenario_roll < 0.60:
            scenario = "normal"
            demand_mult = 1.0
            cost_mult = 1.0
        elif scenario_roll < 0.75:
            scenario = "high_demand"
            demand_mult = self.rng.uniform(1.2, 1.8)
            cost_mult = 1.0
        elif scenario_roll < 0.88:
            scenario = "supply_disruption"
            demand_mult = 1.0
            cost_mult = 1.0
        elif scenario_roll < 0.95:
            scenario = "price_spike"
            demand_mult = 1.0
            cost_mult = self.rng.uniform(1.1, 1.5)
        else:
            scenario = "combined_stress"
            demand_mult = self.rng.uniform(1.3, 2.0)
            cost_mult = self.rng.uniform(1.2, 1.6)

        # Disruption window
        disruption_start = -1
        disruption_end = -1
        if scenario in ("supply_disruption", "combined_stress"):
            disruption_start = self.rng.integers(30, horizon_days - 30)
            duration = max(1, int(self.rng.exponential(disruption_duration_mean)))
            disruption_end = disruption_start + duration

        for day in range(horizon_days):
            # Generate daily demand
            daily_demand = max(
                0,
                self.rng.normal(product.demand_mean * demand_mult, product.demand_std),
            )
            total_demand += daily_demand

            # Receive orders in transit
            arrived = [
                (arrival, qty)
                for arrival, qty in orders_in_transit if arrival <= day
            ]
            for _, qty in arrived:
                inventory += qty
            orders_in_transit = [
                (a, q) for a, q in orders_in_transit if a > day
            ]

            # Fulfill demand
            if inventory >= daily_demand:
                inventory -= daily_demand
                demand_fulfilled += daily_demand
            else:
                demand_fulfilled += max(0, inventory)
                stockout_days += 1
                inventory = 0

            inventory_levels.append(inventory)

            # Check reorder point
            if inventory <= policy.reorder_point and not any(
                True for _ in orders_in_transit
            ):
                # Check if in disruption window
                if disruption_start <= day <= disruption_end:
                    # No delivery during disruption
                    pass
                elif self.rng.random() <= product.supplier_reliability:
                    lead_time = max(
                        1,
                        int(self.rng.normal(
                            product.lead_time_mean, product.lead_time_std
                        )),
                    )
                    orders_in_transit.append(
                        (day + lead_time, policy.order_quantity)
                    )
                    total_cost += product.ordering_cost * cost_mult

            # Daily holding cost
            holding = (
                inventory * product.unit_cost * product.holding_cost_pct / 365
            )
            total_cost += holding * cost_mult

            # Stockout penalty
            if inventory <= 0:
                total_cost += product.unit_cost * daily_demand * 0.5

        service_level = demand_fulfilled / max(total_demand, 1)
        total_cost += total_demand * product.unit_cost * cost_mult

        return {
            "total_cost": total_cost,
            "service_level": service_level,
            "stockout_days": stockout_days,
            "avg_inventory": np.mean(inventory_levels),
            "scenario": scenario,
        }

    def sensitivity_analysis(
        self,
        product: Product,
        policy: InventoryPolicy,
        parameter: str = "demand_mean",
        variation_range: Tuple[float, float] = (0.7, 1.3),
        n_points: int = 10,
    ) -> Dict[str, List[float]]:
        """
        Run sensitivity analysis varying one parameter.
        Returns cost and service level across parameter range.
        """
        multipliers = np.linspace(variation_range[0], variation_range[1], n_points)
        results = {
            "parameter_values": [],
            "avg_costs": [],
            "avg_service_levels": [],
            "stockout_risks": [],
        }

        original_value = getattr(product, parameter)

        for mult in multipliers:
            modified_product = Product(**{
                k: v for k, v in product.__dict__.items()
            })
            setattr(modified_product, parameter, original_value * mult)

            sim_result = self.simulate_inventory_system(
                modified_product, policy, horizon_days=180,
            )

            results["parameter_values"].append(round(original_value * mult, 2))
            results["avg_costs"].append(sim_result.avg_total_cost)
            results["avg_service_levels"].append(sim_result.avg_service_level)
            results["stockout_risks"].append(sim_result.stockout_risk)

        return results


# ============================================================
# STEP 4: MULTI-OBJECTIVE OPTIMIZATION
# ============================================================

class MultiObjectiveOptimizer:
    """
    Pareto-optimal inventory decisions balancing cost, service, and risk.
    Uses weighted-sum and epsilon-constraint methods.
    """

    def __init__(self):
        self.classic = ClassicInventoryModels()
        self.simulator = MonteCarloSimulator(n_simulations=1000)

    def pareto_frontier(
        self,
        product: Product,
        service_levels: Optional[List[float]] = None,
        n_points: int = 10,
    ) -> List[Dict[str, float]]:
        """
        Generate Pareto frontier: cost vs service level tradeoff.
        """
        if service_levels is None:
            service_levels = np.linspace(0.85, 0.995, n_points).tolist()

        frontier = []
        annual_demand = product.demand_mean * 365
        holding_cost = product.unit_cost * product.holding_cost_pct

        for sl in service_levels:
            ss = self.classic.safety_stock(
                product.demand_std, product.lead_time_mean,
                product.lead_time_std, product.demand_mean, sl,
            )
            q_star = self.classic.eoq(
                annual_demand, product.ordering_cost, holding_cost,
            )
            q_star = max(product.min_order_qty, q_star)

            costs = self.classic.total_annual_cost(
                annual_demand, q_star, product.unit_cost,
                product.ordering_cost, product.holding_cost_pct, ss,
            )

            frontier.append({
                "service_level": round(sl, 4),
                "safety_stock": round(ss),
                "order_quantity": round(q_star),
                "total_cost": costs["total_cost"],
                "holding_cost": costs["total_holding"],
                "inventory_turns": costs["inventory_turns"],
            })

        return frontier

    def optimize_portfolio(
        self,
        products: List[Product],
        total_budget: float,
        risk_appetite: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Optimize service levels across a product portfolio
        given a total inventory budget constraint.
        Uses gradient-free optimization to allocate budget.
        """
        n = len(products)
        best_allocation = None
        best_objective = float("inf")

        # Grid search over service level allocations
        for _ in range(500):
            # Random service level allocation
            service_levels = np.random.uniform(0.85, 0.995, n)

            total_cost = 0
            portfolio_metrics = []

            for p, sl in zip(products, service_levels):
                annual_demand = p.demand_mean * 365
                holding_cost = p.unit_cost * p.holding_cost_pct

                ss = self.classic.safety_stock(
                    p.demand_std, p.lead_time_mean, p.lead_time_std,
                    p.demand_mean, sl,
                )
                q = self.classic.eoq(annual_demand, p.ordering_cost, holding_cost)
                costs = self.classic.total_annual_cost(
                    annual_demand, q, p.unit_cost,
                    p.ordering_cost, p.holding_cost_pct, ss,
                )
                total_cost += costs["total_cost"]
                portfolio_metrics.append({
                    "product_id": p.product_id,
                    "service_level": sl,
                    "cost": costs["total_cost"],
                    "safety_stock": ss,
                })

            if total_cost > total_budget:
                continue

            # Objective: weighted service level (prioritize critical products)
            weighted_sl = sum(
                sl * p.criticality_score
                for sl, p in zip(service_levels, products)
            )
            risk_penalty = sum(
                (1 - sl) * p.criticality_score * (1 - risk_appetite)
                for sl, p in zip(service_levels, products)
            )

            obj = -weighted_sl + risk_penalty + total_cost / total_budget * 0.1

            if obj < best_objective:
                best_objective = obj
                best_allocation = {
                    "service_levels": service_levels.tolist(),
                    "total_cost": total_cost,
                    "portfolio_metrics": portfolio_metrics,
                }

        if best_allocation:
            best_allocation["budget_utilization"] = round(
                best_allocation["total_cost"] / total_budget, 4
            )
            best_allocation["avg_service_level"] = round(
                np.mean(best_allocation["service_levels"]), 4
            )

        return best_allocation or {"error": "No feasible allocation found"}


# ============================================================
# STEP 5: SCENARIO & WHAT-IF ANALYSIS
# ============================================================

class ScenarioAnalyzer:
    """
    What-if scenario analysis for supply chain disruption planning.
    Evaluates impact of various disruption scenarios on inventory.
    """

    def __init__(self):
        self.simulator = MonteCarloSimulator(n_simulations=5000)
        self.classic = ClassicInventoryModels()

    def run_disruption_scenarios(
        self,
        product: Product,
        policy: InventoryPolicy,
    ) -> Dict[str, Dict]:
        """
        Evaluate standard disruption scenarios:
        1. Demand surge (1.5x)
        2. Supplier failure (30-day outage)
        3. Lead time doubling
        4. Combined stress test
        5. Gradual demand decline
        """
        scenarios = {}

        # Baseline
        baseline = self.simulator.simulate_inventory_system(product, policy)
        scenarios["baseline"] = {
            "description": "Normal operations",
            "avg_cost": baseline.avg_total_cost,
            "service_level": baseline.avg_service_level,
            "stockout_risk": baseline.stockout_risk,
            "var_95": baseline.value_at_risk_95,
        }

        # Scenario 1: Demand surge
        surge_product = Product(**product.__dict__)
        surge_product.demand_mean *= 1.5
        surge_product.demand_std *= 1.3
        surge_result = self.simulator.simulate_inventory_system(surge_product, policy)
        scenarios["demand_surge"] = {
            "description": "50% demand increase with higher volatility",
            "avg_cost": surge_result.avg_total_cost,
            "service_level": surge_result.avg_service_level,
            "stockout_risk": surge_result.stockout_risk,
            "var_95": surge_result.value_at_risk_95,
            "cost_impact_pct": round(
                (surge_result.avg_total_cost - baseline.avg_total_cost)
                / baseline.avg_total_cost * 100, 1
            ),
        }

        # Scenario 2: Supplier failure
        failure_product = Product(**product.__dict__)
        failure_product.supplier_reliability = 0.5
        failure_result = self.simulator.simulate_inventory_system(
            failure_product, policy,
            disruption_probability=0.3,
            disruption_duration_mean=30,
        )
        scenarios["supplier_failure"] = {
            "description": "Major supplier disruption (30-day avg outage)",
            "avg_cost": failure_result.avg_total_cost,
            "service_level": failure_result.avg_service_level,
            "stockout_risk": failure_result.stockout_risk,
            "var_95": failure_result.value_at_risk_95,
            "cost_impact_pct": round(
                (failure_result.avg_total_cost - baseline.avg_total_cost)
                / baseline.avg_total_cost * 100, 1
            ),
        }

        # Scenario 3: Lead time doubling
        lt_product = Product(**product.__dict__)
        lt_product.lead_time_mean *= 2
        lt_product.lead_time_std *= 1.5
        lt_result = self.simulator.simulate_inventory_system(lt_product, policy)
        scenarios["lead_time_double"] = {
            "description": "Lead times doubled with increased variability",
            "avg_cost": lt_result.avg_total_cost,
            "service_level": lt_result.avg_service_level,
            "stockout_risk": lt_result.stockout_risk,
            "var_95": lt_result.value_at_risk_95,
            "cost_impact_pct": round(
                (lt_result.avg_total_cost - baseline.avg_total_cost)
                / baseline.avg_total_cost * 100, 1
            ),
        }

        # Scenario 4: Combined stress
        stress_product = Product(**product.__dict__)
        stress_product.demand_mean *= 1.3
        stress_product.lead_time_mean *= 1.5
        stress_product.supplier_reliability = 0.7
        stress_result = self.simulator.simulate_inventory_system(
            stress_product, policy,
            disruption_probability=0.15,
        )
        scenarios["combined_stress"] = {
            "description": "Demand surge + lead time increase + supplier issues",
            "avg_cost": stress_result.avg_total_cost,
            "service_level": stress_result.avg_service_level,
            "stockout_risk": stress_result.stockout_risk,
            "var_95": stress_result.value_at_risk_95,
            "cost_impact_pct": round(
                (stress_result.avg_total_cost - baseline.avg_total_cost)
                / baseline.avg_total_cost * 100, 1
            ),
        }

        return scenarios

    def recommend_buffer_strategy(
        self,
        product: Product,
        scenarios: Dict[str, Dict],
        budget_multiplier: float = 1.2,
    ) -> Dict[str, Any]:
        """
        Recommend optimal safety stock buffer based on scenario results.
        """
        classic = ClassicInventoryModels()

        # Find worst-case scenario
        worst_scenario = max(
            scenarios.items(),
            key=lambda x: x[1].get("cost_impact_pct", 0),
        )

        # Calculate enhanced safety stock for worst case
        service_levels_to_test = [0.90, 0.95, 0.97, 0.99]
        recommendations = []

        for sl in service_levels_to_test:
            ss = classic.safety_stock(
                product.demand_std * 1.3,  # Inflated for risk
                product.lead_time_mean * 1.5,
                product.lead_time_std * 1.5,
                product.demand_mean * 1.2,
                sl,
            )
            annual_demand = product.demand_mean * 365
            q = classic.eoq(
                annual_demand, product.ordering_cost,
                product.unit_cost * product.holding_cost_pct,
            )
            costs = classic.total_annual_cost(
                annual_demand, q, product.unit_cost,
                product.ordering_cost, product.holding_cost_pct, ss,
            )

            recommendations.append({
                "target_service_level": sl,
                "recommended_safety_stock": round(ss),
                "total_annual_cost": costs["total_cost"],
                "inventory_turns": costs["inventory_turns"],
                "additional_investment": round(
                    ss * product.unit_cost - product.demand_mean * 14 * product.unit_cost, 2
                ),
            })

        return {
            "worst_case_scenario": worst_scenario[0],
            "worst_case_impact": worst_scenario[1],
            "buffer_recommendations": recommendations,
            "recommended_strategy": recommendations[1],  # 95% as default
        }


# ============================================================
# STEP 6: ORCHESTRATOR & REPORTING
# ============================================================

class InventoryOptimizationPipeline:
    """
    End-to-end inventory optimization pipeline.
    Orchestrates LP optimization → Monte Carlo simulation →
    Scenario analysis → Recommendation generation.
    """

    def __init__(self):
        self.lp_optimizer = LPInventoryOptimizer()
        self.mc_simulator = MonteCarloSimulator(n_simulations=5000)
        self.multi_obj = MultiObjectiveOptimizer()
        self.scenario_analyzer = ScenarioAnalyzer()

    def run_full_optimization(
        self,
        products: List[Product],
        warehouses: List[Warehouse],
        objective: OptimizationObjective = OptimizationObjective.BALANCED,
        budget_limit: Optional[float] = None,
        run_simulations: bool = True,
        run_scenarios: bool = True,
    ) -> Dict[str, Any]:
        """Execute complete optimization pipeline."""
        import time
        start = time.time()

        results = {
            "timestamp": datetime.now().isoformat(),
            "n_products": len(products),
            "n_warehouses": len(warehouses),
            "objective": objective.value,
        }

        # Step 1: LP Optimization
        logger.info("Running LP optimization...")
        opt_result = self.lp_optimizer.optimize_network(
            products, warehouses, objective, budget_limit,
        )
        results["optimization"] = {
            "total_annual_cost": opt_result.total_annual_cost,
            "total_holding_cost": opt_result.total_holding_cost,
            "total_ordering_cost": opt_result.total_ordering_cost,
            "avg_service_level": opt_result.avg_service_level,
            "solver_status": opt_result.solver_status,
            "solve_time": opt_result.solve_time_seconds,
        }
        results["policies"] = {
            pid: {
                "reorder_point": pol.reorder_point,
                "order_quantity": pol.order_quantity,
                "safety_stock": pol.safety_stock,
                "max_inventory": pol.max_inventory,
                "annual_cost": pol.expected_annual_cost,
                "service_level": pol.expected_service_level,
                "turns": pol.expected_turns,
            }
            for pid, pol in opt_result.policies.items()
        }

        # Step 2: Monte Carlo validation
        if run_simulations:
            logger.info("Running Monte Carlo simulations...")
            sim_results = {}
            for product in products:
                policy = opt_result.policies.get(product.product_id)
                if policy:
                    sim = self.mc_simulator.simulate_inventory_system(product, policy)
                    sim_results[product.product_id] = {
                        "avg_cost": sim.avg_total_cost,
                        "cost_std": sim.std_total_cost,
                        "avg_service_level": sim.avg_service_level,
                        "stockout_risk": sim.stockout_risk,
                        "var_95": sim.value_at_risk_95,
                        "cvar_95": sim.conditional_var_95,
                        "cost_percentiles": sim.cost_percentiles,
                        "scenarios": sim.scenario_distribution,
                    }
            results["simulations"] = sim_results

        # Step 3: Scenario analysis
        if run_scenarios:
            logger.info("Running scenario analysis...")
            scenario_results = {}
            for product in products[:5]:
                policy = opt_result.policies.get(product.product_id)
                if policy:
                    scenarios = self.scenario_analyzer.run_disruption_scenarios(
                        product, policy,
                    )
                    buffer = self.scenario_analyzer.recommend_buffer_strategy(
                        product, scenarios,
                    )
                    scenario_results[product.product_id] = {
                        "scenarios": scenarios,
                        "buffer_recommendation": buffer["recommended_strategy"],
                    }
            results["scenarios"] = scenario_results

        # Step 4: Pareto analysis for top products
        logger.info("Computing Pareto frontiers...")
        pareto_results = {}
        for product in sorted(
            products, key=lambda p: p.criticality_score, reverse=True
        )[:5]:
            frontier = self.multi_obj.pareto_frontier(product)
            pareto_results[product.product_id] = frontier
        results["pareto_frontiers"] = pareto_results

        elapsed = time.time() - start
        results["total_pipeline_time_seconds"] = round(elapsed, 2)

        logger.info(f"Optimization pipeline complete in {elapsed:.1f}s")
        return results


# ============================================================
# DEMO / MAIN
# ============================================================

def generate_demo_products(n: int = 20) -> List[Product]:
    """Generate realistic product catalog for demo."""
    np.random.seed(42)
    categories = [
        "Electronics", "Raw Materials", "Components", "Packaging", "Chemicals",
    ]
    products = []
    for i in range(n):
        cat = np.random.choice(categories)
        products.append(Product(
            product_id=f"PROD-{i+1:04d}",
            name=f"{cat} Item {i+1}",
            category=cat,
            unit_cost=round(np.random.lognormal(3, 1.2), 2),
            holding_cost_pct=round(np.random.uniform(0.15, 0.35), 2),
            ordering_cost=round(np.random.uniform(50, 500), 2),
            lead_time_mean=round(np.random.uniform(5, 45), 1),
            lead_time_std=round(np.random.uniform(1, 10), 1),
            demand_mean=round(np.random.lognormal(3.5, 0.8), 1),
            demand_std=round(np.random.lognormal(2.5, 0.8), 1),
            service_level_target=round(np.random.uniform(0.90, 0.99), 3),
            min_order_qty=np.random.choice([1, 10, 50, 100]),
            max_order_qty=np.random.choice([5000, 10000, 50000]),
            supplier_reliability=round(np.random.uniform(0.80, 0.99), 2),
            criticality_score=round(np.random.uniform(0.2, 1.0), 2),
        ))
    return products


def generate_demo_warehouses() -> List[Warehouse]:
    """Generate warehouse network for demo."""
    return [
        Warehouse("WH-US-EAST", "US East DC", "New Jersey",
                   50000, 85000, 2.5),
        Warehouse("WH-US-WEST", "US West DC", "California",
                   40000, 75000, 2.8),
        Warehouse("WH-EU", "European DC", "Netherlands",
                   35000, 65000, 3.2),
        Warehouse("WH-ASIA", "Asia-Pacific DC", "Singapore",
                   30000, 55000, 2.0),
    ]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    products = generate_demo_products(20)
    warehouses = generate_demo_warehouses()

    pipeline = InventoryOptimizationPipeline()

    results = pipeline.run_full_optimization(
        products=products,
        warehouses=warehouses,
        objective=OptimizationObjective.BALANCED,
        budget_limit=5_000_000,
        run_simulations=True,
        run_scenarios=True,
    )

    print("\n" + "=" * 60)
    print("INVENTORY OPTIMIZATION RESULTS")
    print("=" * 60)
    print(f"Objective: {results['objective']}")
    print(f"Total Annual Cost: ${results['optimization']['total_annual_cost']:,.2f}")
    print(f"Avg Service Level: {results['optimization']['avg_service_level']:.1%}")
    print(f"Solver Status: {results['optimization']['solver_status']}")
    print(f"Pipeline Time: {results['total_pipeline_time_seconds']}s")

    print("\n--- Top 5 Product Policies ---")
    for pid, pol in list(results["policies"].items())[:5]:
        print(f"  {pid}: ROP={pol['reorder_point']}, "
              f"Q={pol['order_quantity']}, SS={pol['safety_stock']}, "
              f"Cost=${pol['annual_cost']:,.0f}, SL={pol['service_level']:.1%}")

    if "simulations" in results:
        print("\n--- Monte Carlo Validation (Top 5) ---")
        for pid, sim in list(results["simulations"].items())[:5]:
            print(f"  {pid}: AvgCost=${sim['avg_cost']:,.0f}, "
                  f"SL={sim['avg_service_level']:.1%}, "
                  f"StockoutRisk={sim['stockout_risk']:.1%}, "
                  f"VaR95=${sim['var_95']:,.0f}")

    if "scenarios" in results:
        print("\n--- Scenario Analysis (First Product) ---")
        first = list(results["scenarios"].values())[0]
        for name, data in first["scenarios"].items():
            impact = data.get("cost_impact_pct", 0)
            print(f"  {name}: SL={data['service_level']:.1%}, "
                  f"StockoutRisk={data['stockout_risk']:.1%}"
                  + (f", CostImpact=+{impact}%" if impact else ""))
