import pandas as pd
import numpy as np
import os

from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from practica.service import calculate_geo_distance, get_osrm_data

FEATURES_V3 = [
    'osrm_distance', 'osrm_duration', 'geo_distance', 'bearing',
    'hour', 'weekday', 'month', 'is_weekend', 'hour_sin', 'hour_cos',
    'city', 'tariff', 'order_method', 'group', 'is_short_distance', 'distance_per_duration'
]

CATEGORICAL_FEATURES = ['city', 'tariff', 'order_method', 'group']

def load_and_preprocess():
    files = [
        'practica/custom_report_b8e62208724f8288e037f221d2d2d6c6.xlsx',
        'practica/custom_report_84b301e7ad24c8317df639b738bf7d83.xlsx',
        'practica/custom_report_addf82c5bfcc9dc9ca2a742de58f3fb9.xlsx',
        'practica/custom_report_a25486dc7b87f9d6833431b3dbb63b8d.xlsx',
        'practica/custom_report_a7a4c621256626323dee17fc12ce7bfc.xlsx'
    ]
    
    dfs = []
    for file in files:
        if os.path.exists(file):
            df = pd.read_excel(file, skiprows=8)
            dfs.append(df)
    
    df = pd.concat(dfs, ignore_index=True)
    print(f"Total rows: {df.shape[0]}")
    
    rename = {
        'Дата заказа': 'order_date',
        'Время заказа': 'order_time',
        'Город': 'city',
        'Тариф': 'tariff',
        'Способ заказа': 'order_method',
        'Тип заказа': 'order_type',
        'Группа': 'group',
        'Координаты подачи': 'pickup',
        'Координаты адреса назначения': 'dropoff',
        'Пройденное расстояние (для расчёта стоимости), м': 'distance',
        'Стоимость поездки': 'company_cost',
        'Сумма со скидкой': 'client_price',
        'Длительность поездки (для расчёта стоимости), сек': 'duration'
    }
    df = df.rename(columns=rename)
    
    needed = [
        'order_date', 'order_time', 'city', 'tariff', 'order_method',
        'order_type', 'group', 'pickup', 'dropoff', 'distance',
        'duration', 'company_cost', 'client_price'
    ]
    df = df[needed].copy()
    
    def to_float(x):
        if pd.isna(x):
            return np.nan
        if isinstance(x, str):
            x = x.replace("\xa0", "")
            x = x.replace(",", ".")
            x = x.strip()
        try:
            return float(x)
        except:
            return np.nan
    
    def parse_coords(x):
        if pd.isna(x):
            return np.nan, np.nan
        try:
            lon, lat = x.split(",")
            return float(lat), float(lon)
        except:
            return np.nan, np.nan
    
    for col in ['distance', 'duration', 'company_cost', 'client_price']:
        df[col] = df[col].apply(to_float)
    
    coords_pickup = df["pickup"].apply(parse_coords)
    df["pickup_lat"] = coords_pickup.str[0]
    df["pickup_lon"] = coords_pickup.str[1]
    
    coords_dropoff = df["dropoff"].apply(parse_coords)
    df["dropoff_lat"] = coords_dropoff.str[0]
    df["dropoff_lon"] = coords_dropoff.str[1]
    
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
    
    df['geo_distance'] = df.apply(lambda row: calculate_geo_distance(row['pickup_lat'], row['pickup_lon'], row['dropoff_lat'], row['dropoff_lon']), axis=1)
    df['delta_lat'] = df['dropoff_lat'] - df['pickup_lat']
    df['delta_lon'] = df['dropoff_lon'] - df['pickup_lon']
    
    def calc_bearing(row):
        if pd.isna(row['pickup_lat']) or pd.isna(row['pickup_lon']) or pd.isna(row['dropoff_lat']) or pd.isna(row['dropoff_lon']):
            return np.nan
        y = np.sin(np.radians(row['dropoff_lon'] - row['pickup_lon'])) * np.cos(np.radians(row['dropoff_lat']))
        x = np.cos(np.radians(row['pickup_lat'])) * np.sin(np.radians(row['dropoff_lat'])) - np.sin(np.radians(row['pickup_lat'])) * np.cos(np.radians(row['dropoff_lat'])) * np.cos(np.radians(row['dropoff_lon'] - row['pickup_lon']))
        return (np.degrees(np.arctan2(y, x)) + 360) % 360
    
    df['bearing'] = df.apply(calc_bearing, axis=1)
    
    print("Fetching OSRM data...")
    osrm_results = []
    for idx, row in df.iterrows():
        if idx % 50 == 0:
            print(f"Fetching OSRM data for row {idx}/{len(df)}")
        osrm_dist, osrm_dur = get_osrm_data(row['pickup_lon'], row['pickup_lat'], row['dropoff_lon'], row['dropoff_lat'])
        osrm_results.append([osrm_dist, osrm_dur])
    
    df[['osrm_distance', 'osrm_duration']] = pd.DataFrame(osrm_results)
    
    print(f"OSRM NaN distance: {df['osrm_distance'].isnull().sum()}")
    print(f"OSRM NaN duration: {df['osrm_duration'].isnull().sum()}")
    
    df = df.dropna(subset=['osrm_distance', 'osrm_duration'])
    
    df = df[
        (df['osrm_distance'] > 500) &
        (df['osrm_duration'] > 60)
    ]
    
    df['is_short_distance'] = (df['osrm_distance'] < 5000).astype(int)
    df['distance_per_duration'] = df['osrm_distance'] / (df['osrm_duration'] + 1e-6)
    
    df = df.dropna(subset=['pickup_lat', 'pickup_lon', 'dropoff_lat', 'dropoff_lon', 'distance', 'duration', 'company_cost', 'client_price', 'geo_distance', 'bearing'])
    
    df = df[(df['company_cost'] > 0) & (df['client_price'] > 0)]
    df = df.reset_index(drop=True)
    
    print(f"Final rows: {df.shape[0]}")
    
    return df

def train_models(df):
    X = df[FEATURES_V3].copy()
    
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].fillna('Unknown')
    
    y_client_price = df['client_price']
    y_company_cost = df['company_cost']
    
    X_train, X_test, y_client_train, y_client_test, y_company_train, y_company_test = train_test_split(
        X, y_client_price, y_company_cost, test_size=0.15, random_state=42
    )
    X_train, X_val, y_client_train, y_client_val, y_company_train, y_company_val = train_test_split(
        X_train, y_client_train, y_company_train, test_size=0.176, random_state=42
    )
    
    print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    
    model_params = {
        'iterations': 3000,
        'learning_rate': 0.03,
        'depth': 6,
        'loss_function': 'MAE',
        'eval_metric': 'MAE',
        'random_seed': 42,
        'verbose': 0
    }
    
    print("Training client price model...")
    model_client = CatBoostRegressor(**model_params)
    model_client.fit(
        X_train, y_client_train,
        cat_features=CATEGORICAL_FEATURES,
        eval_set=(X_val, y_client_val),
        use_best_model=True,
        early_stopping_rounds=200
    )
    
    y_client_pred = model_client.predict(X_test)
    mae_client = mean_absolute_error(y_client_test, y_client_pred)
    r2_client = r2_score(y_client_test, y_client_pred)
    print(f"Client Price - MAE: {mae_client:.2f}, R2: {r2_client:.2f}")
    
    print("Training company cost model...")
    model_company = CatBoostRegressor(**model_params)
    model_company.fit(
        X_train, y_company_train,
        cat_features=CATEGORICAL_FEATURES,
        eval_set=(X_val, y_company_val),
        use_best_model=True,
        early_stopping_rounds=200
    )
    
    y_company_pred = model_company.predict(X_test)
    mae_company = mean_absolute_error(y_company_test, y_company_pred)
    r2_company = r2_score(y_company_test, y_company_pred)
    print(f"Company Cost - MAE: {mae_company:.2f}, R2: {r2_company:.2f}")
    
    model_client.save_model('models/client_price_model.cbm')
    model_company.save_model('models/company_cost_model.cbm')
    print("Models saved successfully")
    
    return model_client, model_company

if __name__ == '__main__':
    df = load_and_preprocess()
    model_client, model_company = train_models(df)
