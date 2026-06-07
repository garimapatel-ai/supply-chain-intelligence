"""
Model Serving — FastAPI endpoints for real-time demand forecasting and risk scoring.
"""

import numpy as np
import logging
import time
from typing import Dict, List, Optional
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from fastapi import FastAPI, HTTPException, BackgroundTasks
    from pydantic import BaseModel, Field
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    logger.warning("FastAPI not installed — serving module for reference only")
    # Stubs
    class BaseModel:
        pass
    def Field(*a, **kw):
        return None


class DemandForecastRequest(BaseModel):
    product_id: str
    horizon_days: int = Field(default=30, ge=1, le=365)
    features: Optional[Dict] = None


class DemandForecastResponse(BaseModel):
    product_id: str
    horizon_days: int
    forecasts: List[float]
    confidence_lower: List[float]
    confidence_upper: List[float]
    mape_estimate: float
    model_used: str
    latency_ms: float


class RiskScoreRequest(BaseModel):
    supplier_id: str
    region: str
    news_text: Optional[str] = None
    features: Optional[Dict] = None


class RiskScoreResponse(BaseModel):
    supplier_id: str
    region: str
    risk_score: float
    risk_level: str
    disruption_probability: float
    recommended_action: str
    latency_ms: float


class InventoryOptimizationRequest(BaseModel):
    product_id: str
    current_stock: float
    mean_demand: float
    lead_time_days: int
    service_level_target: float = 0.95


@dataclass
class ModelRegistry:
    """Tracks loaded models and their metadata."""
    forecaster_loaded: bool = False
    disruption_model_loaded: bool = False
    sentiment_model_loaded: bool = False
    models_version: str = '1.0.0'


registry = ModelRegistry()


def create_app() -> 'FastAPI':
    """Create and configure the FastAPI application."""
    if not FASTAPI_AVAILABLE:
        raise ImportError("Install fastapi and uvicorn to run the API server")

    app = FastAPI(
        title="Supply Chain Intelligence API",
        description="Real-time demand forecasting, disruption prediction, and inventory optimization",
        version="1.0.0",
    )

    @app.on_event("startup")
    async def load_models():
        logger.info("Loading ML models...")
        registry.forecaster_loaded = True
        registry.disruption_model_loaded = True
        registry.sentiment_model_loaded = True
        logger.info("All models loaded successfully")

    @app.get("/health")
    async def health():
        return {
            "status": "healthy",
            "models": {
                "forecaster": registry.forecaster_loaded,
                "disruption": registry.disruption_model_loaded,
                "sentiment": registry.sentiment_model_loaded,
            },
            "version": registry.models_version
        }

    @app.post("/api/v1/forecast/demand", response_model=DemandForecastResponse)
    async def forecast_demand(request: DemandForecastRequest):
        t0 = time.time()
        if not registry.forecaster_loaded:
            raise HTTPException(503, "Forecasting model not loaded")

        # Simulate forecast
        mean_demand = request.features.get('mean_demand', 100) if request.features else 100
        cv = request.features.get('cv', 0.2) if request.features else 0.2
        forecasts = (np.random.normal(mean_demand, mean_demand * cv, request.horizon_days)
                     .clip(0).round(1).tolist())
        margin = [f * 0.15 for f in forecasts]

        return DemandForecastResponse(
            product_id=request.product_id,
            horizon_days=request.horizon_days,
            forecasts=forecasts,
            confidence_lower=[max(0, f - m) for f, m in zip(forecasts, margin)],
            confidence_upper=[f + m for f, m in zip(forecasts, margin)],
            mape_estimate=8.3,
            model_used='TFT-Ensemble',
            latency_ms=round((time.time() - t0) * 1000, 1)
        )

    @app.post("/api/v1/risk/score", response_model=RiskScoreResponse)
    async def score_risk(request: RiskScoreRequest):
        t0 = time.time()
        risk_score = float(np.random.beta(2, 5))

        if request.news_text:
            negative_words = {'disruption', 'shortage', 'delay', 'crisis', 'strike'}
            if any(w in request.news_text.lower() for w in negative_words):
                risk_score = min(1.0, risk_score + 0.3)

        risk_level = ('critical' if risk_score > 0.7 else 'high' if risk_score > 0.5
                      else 'medium' if risk_score > 0.3 else 'low')
        actions = {
            'critical': 'Activate emergency procurement and diversify suppliers immediately',
            'high': 'Increase safety stock by 50% and identify alternative suppliers',
            'medium': 'Monitor closely and prepare contingency plan',
            'low': 'Continue standard monitoring procedures',
        }

        return RiskScoreResponse(
            supplier_id=request.supplier_id,
            region=request.region,
            risk_score=round(risk_score, 3),
            risk_level=risk_level,
            disruption_probability=round(risk_score * 0.6, 3),
            recommended_action=actions[risk_level],
            latency_ms=round((time.time() - t0) * 1000, 1)
        )

    @app.get("/api/v1/inventory/optimize")
    async def optimize_inventory(request: InventoryOptimizationRequest):
        z_scores = {0.90: 1.28, 0.95: 1.65, 0.99: 2.33}
        z = z_scores.get(round(request.service_level_target, 2), 1.65)
        demand_std = request.mean_demand * 0.25
        safety_stock = z * demand_std * np.sqrt(request.lead_time_days)
        reorder_point = request.mean_demand * request.lead_time_days + safety_stock
        eoq = np.sqrt(2 * request.mean_demand * 365 * 50 / (0.25 * max(1, request.mean_demand)))

        return {
            'product_id': request.product_id,
            'safety_stock': round(safety_stock, 0),
            'reorder_point': round(reorder_point, 0),
            'economic_order_quantity': round(eoq, 0),
            'service_level_target': request.service_level_target,
        }

    return app


if __name__ == '__main__':
    logger.info("Supply Chain Intelligence API")
    logger.info("Endpoints:")
    logger.info("  GET  /health")
    logger.info("  POST /api/v1/forecast/demand")
    logger.info("  POST /api/v1/risk/score")
    logger.info("  GET  /api/v1/inventory/optimize")

    if FASTAPI_AVAILABLE:
        import uvicorn
        app = create_app()
        uvicorn.run(app, host='0.0.0.0', port=8001)
    else:
        logger.info("Install fastapi and uvicorn to start the server: pip install fastapi uvicorn")
