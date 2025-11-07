"""
Pydantic schemas for API request/response validation.
"""

from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict
from datetime import datetime


class CarPredictionRequest(BaseModel):
    """Request schema for single car price prediction"""
    name: str = Field(..., description="Car model name", example="Maruti Suzuki Swift")
    company: str = Field(..., description="Car manufacturer", example="Maruti")
    year: int = Field(..., ge=1990, le=2030, description="Manufacturing year", example=2018)
    kms_driven: int = Field(..., ge=0, le=500000, description="Kilometers driven", example=45000)
    fuel_type: str = Field(..., description="Fuel type", example="Petrol")

    @validator('fuel_type')
    def validate_fuel_type(cls, v):
        """Validate fuel type"""
        allowed = ['Petrol', 'Diesel', 'LPG', 'CNG', 'Electric']
        if v not in allowed:
            raise ValueError(f'fuel_type must be one of {allowed}')
        return v

    class Config:
        schema_extra = {
            "example": {
                "name": "Maruti Suzuki Swift",
                "company": "Maruti",
                "year": 2018,
                "kms_driven": 45000,
                "fuel_type": "Petrol"
            }
        }


class EVPredictionRequest(CarPredictionRequest):
    """Request schema for EV-specific prediction with battery health"""
    battery_capacity_kwh: Optional[float] = Field(60, ge=20, le=200, description="Battery capacity in kWh")
    fast_charging_percentage: Optional[float] = Field(30, ge=0, le=100, description="Fast charging percentage")
    climate: Optional[str] = Field("moderate", description="Climate zone")

    @validator('climate')
    def validate_climate(cls, v):
        """Validate climate"""
        allowed = ['hot', 'cold', 'moderate']
        if v.lower() not in allowed:
            raise ValueError(f'climate must be one of {allowed}')
        return v.lower()

    class Config:
        schema_extra = {
            "example": {
                "name": "Tesla Model 3",
                "company": "Tesla",
                "year": 2020,
                "kms_driven": 35000,
                "fuel_type": "Electric",
                "battery_capacity_kwh": 75,
                "fast_charging_percentage": 40,
                "climate": "moderate"
            }
        }


class CarPredictionResponse(BaseModel):
    """Response schema for car price prediction"""
    predicted_price: float = Field(..., description="Predicted price")
    car_age: int = Field(..., description="Age of car in years")
    is_ev: bool = Field(..., description="Whether car is electric")
    is_premium_brand: bool = Field(..., description="Whether brand is premium")
    model_used: str = Field(..., description="Model used for prediction")
    confidence_score: Optional[float] = Field(None, description="Prediction confidence")

    class Config:
        schema_extra = {
            "example": {
                "predicted_price": 450000,
                "car_age": 7,
                "is_ev": False,
                "is_premium_brand": False,
                "model_used": "xgboost",
                "confidence_score": 0.92
            }
        }


class EVPredictionResponse(CarPredictionResponse):
    """Response schema for EV-specific prediction"""
    battery_health: Dict[str, float] = Field(..., description="Battery health metrics")
    adjusted_price: float = Field(..., description="Price adjusted for battery health")
    price_reduction: float = Field(..., description="Reduction due to battery degradation")

    class Config:
        schema_extra = {
            "example": {
                "predicted_price": 2500000,
                "adjusted_price": 2200000,
                "price_reduction": 300000,
                "car_age": 5,
                "is_ev": True,
                "is_premium_brand": True,
                "model_used": "xgboost",
                "confidence_score": 0.94,
                "battery_health": {
                    "battery_health_pct": 91.0,
                    "remaining_capacity_kwh": 68.25,
                    "replacement_cost": 11250,
                    "battery_value": 10237.5
                }
            }
        }


class BatchPredictionRequest(BaseModel):
    """Request schema for batch predictions"""
    cars: List[CarPredictionRequest] = Field(..., description="List of cars to predict")

    class Config:
        schema_extra = {
            "example": {
                "cars": [
                    {
                        "name": "Maruti Suzuki Swift",
                        "company": "Maruti",
                        "year": 2018,
                        "kms_driven": 45000,
                        "fuel_type": "Petrol"
                    },
                    {
                        "name": "Honda City",
                        "company": "Honda",
                        "year": 2016,
                        "kms_driven": 65000,
                        "fuel_type": "Diesel"
                    }
                ]
            }
        }


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions"""
    predictions: List[CarPredictionResponse] = Field(..., description="List of predictions")
    total_count: int = Field(..., description="Total number of predictions")
    average_price: float = Field(..., description="Average predicted price")


class HealthCheckResponse(BaseModel):
    """Response schema for health check"""
    status: str = Field(..., description="Service status")
    timestamp: str = Field(..., description="Current timestamp")
    version: str = Field(..., description="API version")
    models_loaded: bool = Field(..., description="Whether models are loaded")


class ModelInfoResponse(BaseModel):
    """Response schema for model information"""
    available_models: List[str] = Field(..., description="List of available models")
    best_model: str = Field(..., description="Currently selected best model")
    model_metrics: Optional[Dict[str, float]] = Field(None, description="Model performance metrics")
    feature_count: int = Field(..., description="Number of features used")


class ErrorResponse(BaseModel):
    """Response schema for errors"""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: str = Field(..., description="Error timestamp")
