# Taxi Price Prediction Service

## Overview
Сервис предсказания стоимости поездки на такси. Использует реальные адреса (не координаты) для расчета маршрута через OSRM API и цену поездки с помощью обученной модели CatBoost.

## Структура проекта
```
C:\Projects\
├── app.py                    # Flask приложение
├── requirements.txt          # Зависимости
├── README.md                 # Этот файл
├── templates\
│   └── index.html            # Веб-интерфейс
└── practica\
    ├── __init__.py
    ├── service.py            # Основные функции
    ├── predictor.py          # Модуль предсказаний
    ├── data_utils.py         # Утилиты данных
    ├── train_model.py        # Обучение модели
    └── custom_report_*.xlsx  # Данные для обучения
```

## Установка

1. Установите зависимости:
```bash
pip install -r requirements.txt
```

## Запуск

### Вариант 1: Через командную строку
```bash
cd C:\Projects
python app.py
```

### Вариант 2: Через batch файл
```bash
run_server.bat
```

### Вариант 3: Программно
```python
import practica.train_model
df = practica.train_model.load_and_preprocess()
model_client, model_company = practica.train_model.train_models(df)
```

## Использование

### Веб-интерфейс
Откройте http://localhost:5000 в браузере и заполните форму:
- Город
- Тариф  
- Способ заказа
- Группа
- Адрес подачи
- Адрес назначения
- Дата и время

Нажмите "Рассчитать" для получения предсказания.

### Программно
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

print(f"Клиенту: {result['predicted_client_price']:.2f} RUB")
print(f"Компании: {result['predicted_company_cost']:.2f} RUB")
```

## Модель

### Признаки:
- `osrm_distance` - реальное расстояние по маршруту (OSRM)
- `osrm_duration` - реальное время поездки (OSRM)
- `geo_distance` - географическое расстояние (Haversine)
- `bearing` - направление поездки
- `hour`, `weekday`, `month`, `is_weekend` - временные признаки
- `city`, `tariff`, `order_method`, `group` - категориальные признаки

### Метрики:
- Client Price: MAE=130.28 RUB, R²=0.61
- Company Cost: MAE=106.78 RUB, R²=0.61

## Технологии
- Flask - веб-фреймворк
- CatBoost - машинное обучение
- OSRM API - навигация и маршрутизация
- Geopy - геокодирование адресов
