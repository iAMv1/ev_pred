# ⚡ Quick Start Guide

Get up and running with the EV & Car Price Prediction System in 5 minutes!

## Prerequisites

- Python 3.10 or higher
- pip package manager
- 2GB free disk space

## Step 1: Clone & Setup (1 minute)

```bash
# Clone repository
git clone <repository-url>
cd ev_pred

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Step 2: Train Models (5-10 minutes)

```bash
python train_models.py
```

**What happens:**
- Loads and cleans car price data
- Engineers 20+ advanced features
- Trains 5 ML models (RF, XGBoost, LightGBM, CatBoost, Ensemble)
- Saves best model to `models/`

**Expected output:**
```
==================================================================
EV & CAR PRICE PREDICTION MODEL TRAINING
==================================================================

[1/6] Loading training data...
Loaded cleaned data: (816, 6)

[2/6] Preprocessing and engineering features...
Features engineered. Shape: (816, 25)

[3/6] Splitting data into train and validation sets...
Training set: (693, 25)
Validation set: (123, 25)

[4/6] Training multiple ML models...

XGBOOST:
  Train R²: 0.9856
  Val R²:   0.9512
  MAE:      ₹25,234.56
  RMSE:     ₹35,123.45

[5/6] Building ensemble model...
Ensemble - Train R²: 0.9912, Val R²: 0.9623

[6/6] Saving trained models...

TRAINING COMPLETE!
Best Model: xgboost
```

## Step 3: Start API Server (30 seconds)

```bash
uvicorn src.api.main:app --reload
```

**Output:**
```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete.
```

## Step 4: Access the Application

### Option A: Web Interface (Recommended)

1. Open browser: http://localhost:8000/index.html
2. Fill in car details
3. Click "Predict Price"
4. Get instant results!

### Option B: API Documentation

- **Interactive Docs**: http://localhost:8000/docs
- Try out endpoints directly in the browser

### Option C: Command Line (curl)

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Maruti Suzuki Swift",
    "company": "Maruti",
    "year": 2018,
    "kms_driven": 45000,
    "fuel_type": "Petrol"
  }'
```

### Option D: Python Code

```python
import requests

response = requests.post(
    "http://localhost:8000/predict",
    json={
        "name": "Maruti Suzuki Swift",
        "company": "Maruti",
        "year": 2018,
        "kms_driven": 45000,
        "fuel_type": "Petrol"
    }
)

result = response.json()
print(f"Predicted Price: ₹{result['predicted_price']:,}")
# Output: Predicted Price: ₹450,000
```

## Test EV-Specific Prediction

```bash
curl -X POST "http://localhost:8000/predict/ev" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Tesla Model 3",
    "company": "Tesla",
    "year": 2020,
    "kms_driven": 35000,
    "fuel_type": "Electric",
    "battery_capacity_kwh": 75,
    "fast_charging_percentage": 40,
    "climate": "moderate"
  }'
```

## Docker Quick Start (Alternative)

If you prefer Docker:

```bash
# Build and run
docker-compose up --build

# Access at http://localhost:8000
```

## Troubleshooting

### Issue: "Model not loaded" error

**Solution:** Make sure you ran `python train_models.py` first.

### Issue: Port 8000 already in use

**Solution:**
```bash
# Kill process on port 8000
# Windows:
netstat -ano | findstr :8000
taskkill /PID <PID> /F

# Mac/Linux:
lsof -ti:8000 | xargs kill -9
```

Or use a different port:
```bash
uvicorn src.api.main:app --port 8001
```

### Issue: Import errors

**Solution:** Make sure virtual environment is activated and dependencies installed:
```bash
pip install -r requirements.txt
```

### Issue: Web interface not loading

**Solution:** Make sure you're accessing the full path:
- Correct: http://localhost:8000/index.html
- Incorrect: http://localhost:8000/

## Next Steps

1. **Read the Full Documentation**: Check out [README.md](../README.md)
2. **Explore API Endpoints**: See [API_GUIDE.md](API_GUIDE.md)
3. **Customize Configuration**: Edit [config/config.yaml](../config/config.yaml)
4. **Add Your Data**: Place CSV files in `data/raw/`
5. **Experiment**: Try different car models and parameters

## Getting Help

- **API Documentation**: http://localhost:8000/docs
- **GitHub Issues**: <repository-url>/issues
- **Email**: your-email@example.com

---

**Congratulations! You're all set up! 🎉**

Now go predict some car prices! 🚗💰
