import os
import requests

url = os.getenv(
    'PREDICT_URL',
    'http://localhost:9696/predict'
)

order = {
    'purchase_dayofweek': 2,
    'purchase_hour': 14,
    'estimated_delivery_days': 20,
    'total_items': 1,
    'total_price': 150.00,
    'total_freight': 25.00,
    'unique_products': 1,
    'unique_sellers': 1,
    'total_weight_g': 2500,
    'max_weight_g': 2500,
    'total_volume_cm3': 18000,
    'max_volume_cm3': 18000,
    'unique_categories': 1,
    'all_same_state': 0,
    'any_same_state': 0,
    'same_state_ratio': 0.0,
    'unique_seller_states': 1,
    'mean_distance_km': 850.0,
    'max_distance_km': 850.0,
    'min_distance_km': 850.0,
    'distance_coverage': 1.0,
    'customer_state': 'RJ'
}

response = requests.post(url, json=order)

print(response.json())