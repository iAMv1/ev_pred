"""
FastAPI application for car and EV price prediction.
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from datetime import datetime
import pandas as pd
import numpy as np
from typing import List
from loguru import logger
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from src.api.schemas import (
    CarPredictionRequest, CarPredictionResponse,
    EVPredictionRequest, EVPredictionResponse,
    BatchPredictionRequest, BatchPredictionResponse,
    HealthCheckResponse, ModelInfoResponse, ErrorResponse
)
from src.models.trainer import CarPriceModelTrainer
from src.models.ev_predictor import EVPricePredictor, is_electric_vehicle
from src.data.preprocessing import CarDataPreprocessor

# Configure logging
logger.remove()
logger.add(sys.stdout, format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}", level="INFO")

# Initialize FastAPI app
app = FastAPI(
    title="EV & Car Price Prediction API",
    description="Advanced ML-powered API for predicting car and EV prices with battery health modeling",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models
model_trainer = None
ev_predictor = None
preprocessor = None

# Premium brands list
PREMIUM_BRANDS = ['BMW', 'Mercedes', 'Audi', 'Jaguar', 'Land', 'Volvo', 'Lexus', 'Porsche', 'Tesla', 'Mini']


@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    global model_trainer, ev_predictor, preprocessor

    logger.info("Starting up API server...")

    try:
        # Initialize preprocessor
        preprocessor = CarDataPreprocessor()

        # Initialize EV predictor
        ev_predictor = EVPricePredictor()

        # Initialize model trainer
        model_trainer = CarPriceModelTrainer()

        # Try to load pre-trained models
        try:
            model_trainer.load_models('models/')
            logger.info("Pre-trained models loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load pre-trained models: {e}")
            logger.info("Models will need to be trained before predictions")

        logger.info("API server started successfully")

    except Exception as e:
        logger.error(f"Error during startup: {e}")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "timestamp": datetime.now().isoformat()
        }
    )


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint"""
    return {
        "message": "EV & Car Price Prediction API",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health",
        "web_interface": "/index.html"
    }


@app.get("/index.html", tags=["Web Interface"])
async def serve_web_interface():
    """Serve the web interface"""
    return FileResponse("src/web/index.html")


@app.get("/style.css", tags=["Web Interface"])
async def serve_css():
    """Serve CSS file"""
    return FileResponse("src/web/style.css")


@app.get("/script.js", tags=["Web Interface"])
async def serve_js():
    """Serve JavaScript file"""
    return FileResponse("src/web/script.js")


@app.get("/health", response_model=HealthCheckResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return HealthCheckResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        version="2.0.0",
        models_loaded=model_trainer is not None and model_trainer.best_model is not None
    )


@app.get("/models", response_model=ModelInfoResponse, tags=["Models"])
async def get_model_info():
    """Get information about available models"""
    if not model_trainer:
        raise HTTPException(status_code=503, detail="Model trainer not initialized")

    available_models = list(model_trainer.models.keys()) if model_trainer.models else []
    best_model = model_trainer.best_model_name or "None"
    feature_count = len(model_trainer.feature_names) if model_trainer.feature_names else 0

    return ModelInfoResponse(
        available_models=available_models,
        best_model=best_model,
        model_metrics=None,  # Can add metrics if available
        feature_count=feature_count
    )


@app.post("/predict", response_model=CarPredictionResponse, tags=["Prediction"])
async def predict_car_price(request: CarPredictionRequest):
    """
    Predict car price based on features.

    This endpoint predicts the price of a regular (non-EV) car or provides
    a basic prediction for EVs without battery health adjustment.
    """
    if not model_trainer or not model_trainer.best_model:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train or load a model first."
        )

    try:
        # Create dataframe from request
        car_data = pd.DataFrame([{
            'name': request.name,
            'company': request.company,
            'year': request.year,
            'kms_driven': request.kms_driven,
            'fuel_type': request.fuel_type
        }])

        # Preprocess
        X, _ = preprocessor.full_pipeline(car_data)

        # Check if EV
        is_ev = is_electric_vehicle(request.name, request.company, request.fuel_type)
        is_premium = request.company in PREMIUM_BRANDS

        # Predict
        prediction = model_trainer.predict(X)[0]

        # Calculate car age
        car_age = datetime.now().year - request.year

        logger.info(f"Predicted price: ${prediction:,.2f} for {request.company} {request.name}")

        return CarPredictionResponse(
            predicted_price=float(prediction),
            car_age=car_age,
            is_ev=is_ev,
            is_premium_brand=is_premium,
            model_used=model_trainer.best_model_name,
            confidence_score=None  # Can add confidence interval if needed
        )

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=400, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/ev", response_model=EVPredictionResponse, tags=["Prediction", "EV"])
async def predict_ev_price(request: EVPredictionRequest):
    """
    Predict EV price with battery health adjustment.

    This endpoint provides EV-specific predictions that account for battery
    degradation based on age, charging patterns, and climate conditions.
    """
    if not model_trainer or not model_trainer.best_model:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train or load a model first."
        )

    if not ev_predictor:
        raise HTTPException(status_code=503, detail="EV predictor not initialized")

    try:
        # Create dataframe from request
        car_data = pd.DataFrame([{
            'name': request.name,
            'company': request.company,
            'year': request.year,
            'kms_driven': request.kms_driven,
            'fuel_type': request.fuel_type
        }])

        # Preprocess
        X, _ = preprocessor.full_pipeline(car_data)

        # Get base prediction
        base_prediction = model_trainer.predict(X)[0]

        # Calculate car age
        car_age = datetime.now().year - request.year

        # Calculate battery health
        battery_health = ev_predictor.calculate_battery_health(
            car_age=car_age,
            fast_charging_percentage=request.fast_charging_percentage,
            climate=request.climate
        )

        # Adjust price for battery health
        price_adjustment = ev_predictor.adjust_price_for_battery_health(
            base_price=base_prediction,
            battery_health=battery_health
        )

        is_premium = request.company in PREMIUM_BRANDS

        logger.info(
            f"EV Predicted price: ${price_adjustment['adjusted_price']:,.2f} "
            f"(battery health: {battery_health['battery_health_pct']:.1f}%) "
            f"for {request.company} {request.name}"
        )

        return EVPredictionResponse(
            predicted_price=float(base_prediction),
            adjusted_price=float(price_adjustment['adjusted_price']),
            price_reduction=float(price_adjustment['price_reduction']),
            car_age=car_age,
            is_ev=True,
            is_premium_brand=is_premium,
            model_used=model_trainer.best_model_name,
            confidence_score=None,
            battery_health=battery_health
        )

    except Exception as e:
        logger.error(f"EV prediction error: {e}")
        raise HTTPException(status_code=400, detail=f"EV prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict prices for multiple cars in batch.

    This endpoint allows you to predict prices for multiple cars at once,
    improving efficiency for bulk operations.
    """
    if not model_trainer or not model_trainer.best_model:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train or load a model first."
        )

    try:
        predictions = []

        for car_request in request.cars:
            # Create dataframe
            car_data = pd.DataFrame([{
                'name': car_request.name,
                'company': car_request.company,
                'year': car_request.year,
                'kms_driven': car_request.kms_driven,
                'fuel_type': car_request.fuel_type
            }])

            # Preprocess
            X, _ = preprocessor.full_pipeline(car_data)

            # Predict
            prediction = model_trainer.predict(X)[0]

            # Calculate details
            car_age = datetime.now().year - car_request.year
            is_ev = is_electric_vehicle(car_request.name, car_request.company, car_request.fuel_type)
            is_premium = car_request.company in PREMIUM_BRANDS

            predictions.append(CarPredictionResponse(
                predicted_price=float(prediction),
                car_age=car_age,
                is_ev=is_ev,
                is_premium_brand=is_premium,
                model_used=model_trainer.best_model_name,
                confidence_score=None
            ))

        # Calculate statistics
        avg_price = sum(p.predicted_price for p in predictions) / len(predictions)

        logger.info(f"Batch prediction completed for {len(predictions)} cars")

        return BatchPredictionResponse(
            predictions=predictions,
            total_count=len(predictions),
            average_price=avg_price
        )

    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
