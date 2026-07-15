# Taxi Price Prediction Service

## Overview
This project implements a taxi trip prediction service that estimates trip time and price for both company and client based on real addresses using OSRM for actual route calculation.

## Features
- Geocoding of addresses to coordinates
- Calculation of real route distance and duration using OSRM API
- Haversine distance calculation
- Predictive modeling using CatBoost
- Support for multiple cities (Novosibirsk, Tomsk, Kemerovo)

## Data
Data files are located in the `practica/` directory:
- `custom_report_*.xlsx` - Excel files with trip data (skip first 8 rows)

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training the model
```bash
python practica/train_model.py
```

### Making predictions
```bash
python practica/predict_demo.py
```

### Using the service programmatically
```python
from practica.predictor import load_models, predict_trip

models = load_models()
result = predict_trip(
    models,
    pickup_address="улица Титова 94, Новосибирск",
    dropoff_address="проспект Карла Маркса 22, Новосибирск",
    city="Новосибирск",
    tariff="Стандарт",
    order_method="Приложение",
    order_type="В одну сторону",
    group="Обычные",
    datetime_str="10.07.2026 20:30:00"
)
print(f"Client Price: {result['predicted_client_price']}")
print(f"Company Cost: {result['predicted_company_cost']}")
```

## Model Architecture
The model uses:
- Real OSRM route distance and duration (primary features)
- Geographical distance (Haversine)
- Bearing angle
- Time-based features (hour, weekday, month, weekend indicator)
- Categorical features (city, tariff, order method, group)

## Files
- `practica/service.py` - Core service functions
- `practica/predictor.py` - Prediction module
- `practica/train_model.py` - Model training script
- `practica/prepare_data.py` - Data preparation
- `practica/predict_demo.py` - Demo prediction
