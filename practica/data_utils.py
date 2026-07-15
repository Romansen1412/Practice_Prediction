from practica.service import calculate_geo_distance, get_osrm_data, geocode_address

def get_unique_values():
    import pandas as pd
    import os
    
    files = [
        'practica/custom_report_b8e62208724f8288e037f221d2d2d6c6.xlsx',
        'practica/custom_report_84b301e7ad24c8317df639b738bf7d83.xlsx',
        'practica/custom_report_addf82c5bfcc9dc9ca2a742de58f3fb9.xlsx',
        'practica/custom_report_a25486dc7b87f9d6833431b3dbb63b8d.xlsx',
        'practica/custom_report_a7a4c621256626323dee17fc12ce7bfc.xlsx'
    ]
    
    cities = set()
    tariffs = set()
    order_methods = set()
    groups = set()
    order_types = set()
    
    for file in files:
        if os.path.exists(file):
            df = pd.read_excel(file, skiprows=8)
            if 'Город' in df.columns:
                cities.update(df['Город'].dropna().unique())
            if 'Тариф' in df.columns:
                tariffs.update(df['Тариф'].dropna().unique())
            if 'Способ заказа' in df.columns:
                order_methods.update(df['Способ заказа'].dropna().unique())
            if 'Группа' in df.columns:
                groups.update(df['Группа'].dropna().unique())
            if 'Тип заказа' in df.columns:
                order_types.update(df['Тип заказа'].dropna().unique())
    
    return {
        'cities': sorted([c for c in cities if pd.notna(c)]),
        'tariffs': sorted([t for t in tariffs if pd.notna(t)]),
        'order_methods': sorted([m for m in order_methods if pd.notna(m)]),
        'groups': sorted([g for g in groups if pd.notna(g)])
    }
