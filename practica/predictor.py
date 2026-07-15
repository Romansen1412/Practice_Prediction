import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from practica.service import create_features, geocode_address, SHORT_TRIP_DISTANCE_THRESHOLD_M

FEATURES_V3 = [
    'osrm_distance', 'osrm_duration', 'geo_distance', 'bearing',
    'hour', 'weekday', 'month', 'is_weekend', 'hour_sin', 'hour_cos',
    'city', 'tariff', 'order_method', 'group', 'order_type', 'is_short_distance', 'distance_per_duration'
]

CATEGORICAL_FEATURES = ['city', 'tariff', 'order_method', 'group', 'order_type']

def load_models():
    try:
        model_client_price = CatBoostRegressor()
        model_client_price.load_model('models/client_price_model.cbm')
        
        model_company_cost = CatBoostRegressor()
        model_company_cost.load_model('models/company_cost_model.cbm')
        
        print("Models loaded successfully")
        return {
            'client_price': model_client_price,
            'company_cost': model_company_cost
        }
    except Exception as e:
        print(f"Error loading models: {e}")
        return None

def predict_trip(models, pickup_address, dropoff_address, city, tariff, order_method, group, datetime_str):
    pickup_lat, pickup_lon = geocode_address(pickup_address)
    dropoff_lat, dropoff_lon = geocode_address(dropoff_address)
    
    features, metadata = create_features(
        pickup_lat, pickup_lon, dropoff_lat, dropoff_lon,
        city, tariff, order_method, group, datetime_str, 'В одну сторону'
    )
    
    X = features[FEATURES_V3].copy()
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].fillna('Unknown')
    
    predicted_client_price = models['client_price'].predict(X)[0]
    predicted_company_cost = models['company_cost'].predict(X)[0]
    
    if metadata['osrm_distance'] is not None and metadata['osrm_distance'] < SHORT_TRIP_DISTANCE_THRESHOLD_M:
        predicted_client_price *= 0.65
        predicted_company_cost *= 0.65
    
    return {
        'pickup_address': pickup_address,
        'dropoff_address': dropoff_address,
        'pickup_coords': {'lat': pickup_lat, 'lon': pickup_lon},
        'dropoff_coords': {'lat': dropoff_lat, 'lon': dropoff_lon},
        'osrm_distance': metadata['osrm_distance'],
        'osrm_duration': metadata['osrm_duration'],
        'geo_distance': metadata['geo_distance'],
        'predicted_client_price': predicted_client_price,
        'predicted_company_cost': predicted_company_cost
    }
