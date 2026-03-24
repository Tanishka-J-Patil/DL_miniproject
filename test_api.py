# ============================================================
# test_api.py — Test your Flask API
# Run this AFTER starting Flask server
# python test_api.py
# ============================================================

import requests
import json

BASE_URL = 'http://localhost:5000'

print("=" * 50)
print("Testing Smartphone Addiction API")
print("=" * 50)

# ---- TEST 1: Health Check ----
print("\n🔵 TEST 1: Health Check")
res = requests.get(f'{BASE_URL}/')
print(f"Status: {res.status_code}")
print(f"Response: {res.json()}")

# ---- TEST 2: Single Day Prediction (Low Risk) ----
print("\n🟢 TEST 2: Low Risk Prediction")
low_data = {
    "screen_time_hrs":  2.0,
    "social_media_hrs": 0.5,
    "game_time_hrs":    0.2,
    "unlocks":          20,
    "night_use_hrs":    0.1,
    "sessions":         10
}
res = requests.post(f'{BASE_URL}/predict_single', json=low_data)
print(json.dumps(res.json(), indent=2))

# ---- TEST 3: Single Day Prediction (High Risk) ----
print("\n🔴 TEST 3: High Risk Prediction")
high_data = {
    "screen_time_hrs":  9.0,
    "social_media_hrs": 4.5,
    "game_time_hrs":    2.5,
    "unlocks":          150,
    "night_use_hrs":    2.5,
    "sessions":         80
}
res = requests.post(f'{BASE_URL}/predict_single', json=high_data)
print(json.dumps(res.json(), indent=2))

# ---- TEST 4: Full 7-Day Prediction ----
print("\n🟡 TEST 4: Full 7-Day Medium Risk Prediction")
week_data = {
    "usage_data": [
        {"screen_time_hrs": 4.0, "social_media_hrs": 1.5, "game_time_hrs": 0.8, "unlocks": 55, "night_use_hrs": 0.6, "sessions": 30},
        {"screen_time_hrs": 4.5, "social_media_hrs": 2.0, "game_time_hrs": 1.0, "unlocks": 60, "night_use_hrs": 0.7, "sessions": 35},
        {"screen_time_hrs": 3.5, "social_media_hrs": 1.2, "game_time_hrs": 0.5, "unlocks": 45, "night_use_hrs": 0.4, "sessions": 25},
        {"screen_time_hrs": 5.0, "social_media_hrs": 2.5, "game_time_hrs": 1.2, "unlocks": 70, "night_use_hrs": 0.9, "sessions": 40},
        {"screen_time_hrs": 4.2, "social_media_hrs": 1.8, "game_time_hrs": 0.9, "unlocks": 58, "night_use_hrs": 0.5, "sessions": 32},
        {"screen_time_hrs": 3.8, "social_media_hrs": 1.4, "game_time_hrs": 0.7, "unlocks": 50, "night_use_hrs": 0.6, "sessions": 28},
        {"screen_time_hrs": 4.8, "social_media_hrs": 2.2, "game_time_hrs": 1.1, "unlocks": 65, "night_use_hrs": 0.8, "sessions": 38},
    ]
}
res = requests.post(f'{BASE_URL}/predict', json=week_data)
print(json.dumps(res.json(), indent=2))

print("\n✅ All tests done!")
