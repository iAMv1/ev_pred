# 📚 API Guide

Complete guide to using the EV & Car Price Prediction API.

## Base URL

```
http://localhost:8000
```

## Endpoints

### 1. Health Check

Check if the API is running and models are loaded.

**Endpoint:** `GET /health`

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2025-11-07T10:30:00",
  "version": "2.0.0",
  "models_loaded": true
}
```

---

### 2. Get Model Information

Retrieve information about available models.

**Endpoint:** `GET /models`

**Response:**
```json
{
  "available_models": ["random_forest", "xgboost", "lightgbm", "catboost", "ensemble"],
  "best_model": "xgboost",
  "model_metrics": null,
  "feature_count": 25
}
```

---

### 3. Predict Car Price

Predict price for a regular car.

**Endpoint:** `POST /predict`

**Request Body:**
```json
{
  "name": "Maruti Suzuki Swift",
  "company": "Maruti",
  "year": 2018,
  "kms_driven": 45000,
  "fuel_type": "Petrol"
}
```

**Validation Rules:**
- `year`: Between 1990 and 2030
- `kms_driven`: Between 0 and 500,000
- `fuel_type`: One of ["Petrol", "Diesel", "LPG", "CNG", "Electric"]

**Response:**
```json
{
  "predicted_price": 450000,
  "car_age": 7,
  "is_ev": false,
  "is_premium_brand": false,
  "model_used": "xgboost",
  "confidence_score": null
}
```

---

### 4. Predict EV Price with Battery Health

Predict EV price considering battery degradation.

**Endpoint:** `POST /predict/ev`

**Request Body:**
```json
{
  "name": "Tesla Model 3",
  "company": "Tesla",
  "year": 2020,
  "kms_driven": 35000,
  "fuel_type": "Electric",
  "battery_capacity_kwh": 75,
  "fast_charging_percentage": 40,
  "climate": "moderate"
}
```

**Additional Fields:**
- `battery_capacity_kwh` (optional): Default 60, range 20-200
- `fast_charging_percentage` (optional): Default 30, range 0-100
- `climate` (optional): One of ["hot", "cold", "moderate"], default "moderate"

**Response:**
```json
{
  "predicted_price": 2500000,
  "adjusted_price": 2200000,
  "price_reduction": 300000,
  "car_age": 5,
  "is_ev": true,
  "is_premium_brand": true,
  "model_used": "xgboost",
  "confidence_score": null,
  "battery_health": {
    "battery_health_pct": 91.0,
    "remaining_capacity_kwh": 68.25,
    "replacement_cost": 11250,
    "battery_value": 10237.5,
    "degradation_rate": 0.09
  }
}
```

---

### 5. Batch Prediction

Predict prices for multiple cars at once.

**Endpoint:** `POST /predict/batch`

**Request Body:**
```json
{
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
```

**Response:**
```json
{
  "predictions": [
    {
      "predicted_price": 450000,
      "car_age": 7,
      "is_ev": false,
      "is_premium_brand": false,
      "model_used": "xgboost",
      "confidence_score": null
    },
    {
      "predicted_price": 520000,
      "car_age": 9,
      "is_ev": false,
      "is_premium_brand": false,
      "model_used": "xgboost",
      "confidence_score": null
    }
  ],
  "total_count": 2,
  "average_price": 485000
}
```

---

## Error Handling

All endpoints return appropriate HTTP status codes:

- `200 OK`: Successful request
- `400 Bad Request`: Invalid input data
- `422 Unprocessable Entity`: Validation error
- `500 Internal Server Error`: Server error
- `503 Service Unavailable`: Model not loaded

**Error Response Format:**
```json
{
  "error": "Prediction failed",
  "detail": "Model not loaded. Please train or load a model first.",
  "timestamp": "2025-11-07T10:30:00"
}
```

---

## Python Client Example

```python
import requests

# Base URL
BASE_URL = "http://localhost:8000"

# Regular car prediction
def predict_car_price(car_data):
    response = requests.post(
        f"{BASE_URL}/predict",
        json=car_data
    )
    return response.json()

# EV prediction
def predict_ev_price(ev_data):
    response = requests.post(
        f"{BASE_URL}/predict/ev",
        json=ev_data
    )
    return response.json()

# Example usage
car = {
    "name": "Maruti Suzuki Swift",
    "company": "Maruti",
    "year": 2018,
    "kms_driven": 45000,
    "fuel_type": "Petrol"
}

result = predict_car_price(car)
print(f"Predicted Price: ₹{result['predicted_price']:,}")
```

---

## JavaScript/Node.js Example

```javascript
const axios = require('axios');

const BASE_URL = 'http://localhost:8000';

async function predictCarPrice(carData) {
    try {
        const response = await axios.post(`${BASE_URL}/predict`, carData);
        return response.data;
    } catch (error) {
        console.error('Prediction failed:', error.message);
        throw error;
    }
}

// Example usage
const car = {
    name: "Maruti Suzuki Swift",
    company: "Maruti",
    year: 2018,
    kms_driven: 45000,
    fuel_type: "Petrol"
};

predictCarPrice(car)
    .then(result => {
        console.log(`Predicted Price: ₹${result.predicted_price.toLocaleString()}`);
    });
```

---

## Rate Limiting

Currently, there are no rate limits. For production deployment, consider implementing:
- Rate limiting per IP
- API key authentication
- Request throttling

---

## Interactive Documentation

FastAPI provides interactive API documentation:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

Both provide:
- Interactive API testing
- Request/response examples
- Schema validation
- Authentication testing (when implemented)
