import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from flask import Flask, render_template, request, jsonify
from practica.predictor import load_models, predict_trip
from practica.data_utils import get_unique_values

app = Flask(__name__, static_folder='static', template_folder='templates')

models = None

@app.route('/')
def index():
    data = get_unique_values()
    return render_template('index.html', **data)

@app.route('/predict', methods=['POST'])
def predict():
    global models
    if models is None:
        models = load_models()
    
    if models is None:
        return jsonify({'error': 'Models not loaded'}), 500
    
    try:
        data = request.get_json()
        
        pickup_address = data.get('pickup_address', '').strip()
        dropoff_address = data.get('dropoff_address', '').strip()
        city = data.get('city', 'Новосибирск')
        tariff = data.get('tariff', 'Стандарт')
        order_method = data.get('order_method', 'Приложение')
        group = data.get('group', 'Обычные')
        datetime_str = data.get('datetime', '')
        
        if not pickup_address or not dropoff_address:
            return jsonify({'error': 'Addresses are required'}), 400
        
        result = predict_trip(
            models,
            pickup_address=pickup_address,
            dropoff_address=dropoff_address,
            city=city,
            tariff=tariff,
            order_method=order_method,
            group=group,
            datetime_str=datetime_str
        )
        
        return jsonify({
            'pickup_address': result['pickup_address'],
            'dropoff_address': result['dropoff_address'],
            'osrm_distance': round(result['osrm_distance'], 2),
            'osrm_duration': round(result['osrm_duration'], 2),
            'geo_distance': round(result['geo_distance'], 2),
            'predicted_client_price': round(result['predicted_client_price'], 2),
            'predicted_company_cost': round(result['predicted_company_cost'], 2)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
