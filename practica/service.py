import pandas as pd
import numpy as np
from math import radians, sin, cos, atan2, sqrt, asin
from geopy.geocoders import Nominatim
import geopy.exc
import requests
import time
import warnings
warnings.filterwarnings("ignore")

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, r2_score

SHORT_TRIP_DISTANCE_THRESHOLD_M = 5000
R = 6371000

geolocator = Nominatim(user_agent="my_taxi_app")

def geocode_address(address):
    try:
        location = geolocator.geocode(address, timeout=10)
        if location:
            return location.latitude, location.longitude
        else:
            return np.nan, np.nan
    except:
        return np.nan, np.nan

def calculate_geo_distance(lat1, lon1, lat2, lon2):
    lat1_rad = radians(lat1)
    lat2_rad = radians(lat2)
    dlat = lat2_rad - lat1_rad
    dlon = radians(lon2 - lon1)
    
    a = sin(dlat/2)**2 + cos(lat1_rad) * cos(lat2_rad) * sin(dlon/2)**2
    return 2 * R * asin(sqrt(a))

def get_osrm_data(pickup_lon, pickup_lat, dropoff_lon, dropoff_lat, max_retries=3):
    if pd.isna(pickup_lon) or pd.isna(pickup_lat) or pd.isna(dropoff_lon) or pd.isna(dropoff_lat):
        return np.nan, np.nan
    
    coordinates = f"{pickup_lon},{pickup_lat};{dropoff_lon},{dropoff_lat}"
    url = f"http://router.project-osrm.org/route/v1/driving/{coordinates}?overview=false"
    
    for attempt in range(max_retries):
        try:
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            data = response.json()
            
            if data and data.get('code') == 'Ok' and data.get('routes'):
                return data['routes'][0]['distance'], data['routes'][0]['duration']
            else:
                return np.nan, np.nan
        except:
            if attempt == max_retries - 1:
                return np.nan, np.nan
            time.sleep(1)
    return np.nan, np.nan

def preprocess_data(df):
    df = df.copy()
    
    df['datetime'] = pd.to_datetime(
        df['order_date'].astype(str) + ' ' + df['order_time'].astype(str),
        dayfirst=True,
        errors='coerce'
    )
    
    city_map = {
        'Академгородок': 'Новосибирск',
        'Бердск': 'Новосибирск',
        'Северск': 'Томск',
        'Кемеровская область': 'Кемерово'
    }
    df['city'] = df['city'].replace(city_map)
    
    df['hour'] = df['datetime'].dt.hour
    df['minute'] = df['datetime'].dt.minute
    df['weekday'] = df['datetime'].dt.weekday
    df['month'] = df['datetime'].dt.month
    df['week'] = df['datetime'].dt.isocalendar().week.astype(float).fillna(-1).astype('Int64')
    df['is_weekend'] = (df['weekday'] >= 5).astype(int)
    
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['weekday_sin'] = np.sin(2 * np.pi * df['weekday'] / 7)
    df['weekday_cos'] = np.cos(2 * np.pi * df['weekday'] / 7)
    
    return df

def create_features(
    pickup_lat, pickup_lon, dropoff_lat, dropoff_lon,
    city, tariff, order_method, group, datetime_str, order_type='В одну сторону'
):
    dt = pd.to_datetime(datetime_str, dayfirst=True)
    hour = dt.hour
    weekday = dt.weekday()
    month = dt.month
    week = dt.isocalendar()[1]
    is_weekend = 1 if weekday >= 5 else 0
    
    osrm_distance, osrm_duration = get_osrm_data(pickup_lon, pickup_lat, dropoff_lon, dropoff_lat)
    
    geo_distance = calculate_geo_distance(pickup_lat, pickup_lon, dropoff_lat, dropoff_lon)
    
    y = np.sin(np.radians(dropoff_lon - pickup_lon)) * np.cos(np.radians(dropoff_lat))
    x = np.cos(np.radians(pickup_lat)) * np.sin(np.radians(dropoff_lat)) - np.sin(np.radians(pickup_lat)) * np.cos(np.radians(dropoff_lat)) * np.cos(np.radians(dropoff_lon - pickup_lon))
    bearing = (np.degrees(np.arctan2(y, x)) + 360) % 360
    
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)
    weekday_sin = np.sin(2 * np.pi * weekday / 7)
    weekday_cos = np.cos(2 * np.pi * weekday / 7)
    is_short_distance = 1 if osrm_distance < SHORT_TRIP_DISTANCE_THRESHOLD_M else 0
    distance_per_duration = osrm_distance / (osrm_duration + 1e-6)
    
    features = pd.DataFrame([{
        'osrm_distance': osrm_distance,
        'osrm_duration': osrm_duration,
        'geo_distance': geo_distance,
        'bearing': bearing,
        'hour': hour,
        'weekday': weekday,
        'month': month,
        'is_weekend': is_weekend,
        'hour_sin': hour_sin,
        'hour_cos': hour_cos,
        'city': city,
        'tariff': tariff,
        'order_method': order_method,
        'group': group,
        'order_type': 0,
        'is_short_distance': is_short_distance,
        'distance_per_duration': distance_per_duration
    }])
    
    metadata = {
        'pickup_lat': pickup_lat,
        'pickup_lon': pickup_lon,
        'dropoff_lat': dropoff_lat,
        'dropoff_lon': dropoff_lon,
        'osrm_distance': osrm_distance,
        'osrm_duration': osrm_duration,
        'geo_distance': geo_distance,
        'bearing': bearing
    }
    
    return features, metadata
