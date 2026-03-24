# ============================================================
# app.py — Flask Backend API
# Smartphone Addiction Risk Predictor
# ============================================================

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pickle
import json
import tensorflow as tf

# Create Flask app
app = Flask(__name__)
CORS(app)  # Allow React Native app to call this API

# ============================================================
# Load Model, Scaler, Features (runs once when server starts)
# ============================================================
print("Loading model...")
model   = tf.keras.models.load_model('addiction_model.h5')
scaler  = pickle.load(open('scaler.pkl', 'rb'))
features = json.load(open('features.json', 'r'))
print("✅ Model loaded successfully!")

# Risk labels
RISK_LABELS = {0: 'Low', 1: 'Medium', 2: 'High'}
RISK_COLORS = {0: 'green', 1: 'orange', 2: 'red'}

# ============================================================
# ROUTE 1 — Health Check
# Visit: http://localhost:5000/
# ============================================================
@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'status': 'running',
        'message': 'Smartphone Addiction Risk Predictor API',
        'version': '1.0'
    })

# ============================================================
# ROUTE 2 — Predict Risk
# POST: http://localhost:5000/predict
# Input: 7 days of usage data
# Output: risk score, label, suggestions
# ============================================================
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from request
        data = request.get_json()

        # Validate input
        if 'usage_data' not in data:
            return jsonify({'error': 'Missing usage_data field'}), 400

        usage_data = data['usage_data']  # List of 7 days

        if len(usage_data) != 7:
            return jsonify({'error': 'Exactly 7 days of data required'}), 400

        # Build input array — shape: (7, 6)
        input_sequence = []
        for day in usage_data:
            row = [
                day.get('screen_time_hrs',   0),
                day.get('social_media_hrs',  0),
                day.get('game_time_hrs',     0),
                day.get('unlocks',           0),
                day.get('night_use_hrs',     0),
                day.get('sessions',          0)
            ]
            input_sequence.append(row)

        input_array = np.array(input_sequence)  # (7, 6)

        # Normalize using same scaler from training
        input_scaled = scaler.transform(input_array)  # (7, 6)

        # Reshape for LSTM: (1, 7, 6)
        input_lstm = input_scaled.reshape(1, 7, 6)

        # Predict
        prediction    = model.predict(input_lstm, verbose=0)
        predicted_class = int(np.argmax(prediction[0]))
        confidence    = float(np.max(prediction[0])) * 100

        # Get probabilities for all 3 classes
        probabilities = {
            'Low':    round(float(prediction[0][0]) * 100, 2),
            'Medium': round(float(prediction[0][1]) * 100, 2),
            'High':   round(float(prediction[0][2]) * 100, 2)
        }

        # Get suggestions based on risk level
        suggestions = get_suggestions(predicted_class, usage_data)

        # Build response
        response = {
            'risk_level':    RISK_LABELS[predicted_class],
            'risk_score':    predicted_class,
            'confidence':    round(confidence, 2),
            'color':         RISK_COLORS[predicted_class],
            'probabilities': probabilities,
            'suggestions':   suggestions,
            'summary':       get_summary(usage_data)
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================
# ROUTE 3 — Quick Single Day Prediction (for testing)
# POST: http://localhost:5000/predict_single
# ============================================================
@app.route('/predict_single', methods=['POST'])
def predict_single():
    try:
        data = request.get_json()

        # Take single day values and repeat for 7 days
        # (for quick testing from the app form)
        single_day = {
            'screen_time_hrs':  data.get('screen_time_hrs',  3.0),
            'social_media_hrs': data.get('social_media_hrs', 1.0),
            'game_time_hrs':    data.get('game_time_hrs',    0.5),
            'unlocks':          data.get('unlocks',          40),
            'night_use_hrs':    data.get('night_use_hrs',    0.5),
            'sessions':         data.get('sessions',         20)
        }

        # Repeat same day 7 times to simulate a week
        usage_data = [single_day] * 7

        # Same prediction logic
        input_sequence = []
        for day in usage_data:
            row = [
                day['screen_time_hrs'],
                day['social_media_hrs'],
                day['game_time_hrs'],
                day['unlocks'],
                day['night_use_hrs'],
                day['sessions']
            ]
            input_sequence.append(row)

        input_array  = np.array(input_sequence)
        input_scaled = scaler.transform(input_array)
        input_lstm   = input_scaled.reshape(1, 7, 6)

        prediction       = model.predict(input_lstm, verbose=0)
        predicted_class  = int(np.argmax(prediction[0]))
        confidence       = float(np.max(prediction[0])) * 100

        probabilities = {
            'Low':    round(float(prediction[0][0]) * 100, 2),
            'Medium': round(float(prediction[0][1]) * 100, 2),
            'High':   round(float(prediction[0][2]) * 100, 2)
        }

        suggestions = get_suggestions(predicted_class, usage_data)

        return jsonify({
            'risk_level':    RISK_LABELS[predicted_class],
            'risk_score':    predicted_class,
            'confidence':    round(confidence, 2),
            'color':         RISK_COLORS[predicted_class],
            'probabilities': probabilities,
            'suggestions':   suggestions
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================
# Helper: Generate suggestions based on risk level
# ============================================================
def get_suggestions(risk_class, usage_data):
    avg_screen = sum(d.get('screen_time_hrs', 0) for d in usage_data) / 7
    avg_social = sum(d.get('social_media_hrs', 0) for d in usage_data) / 7
    avg_night  = sum(d.get('night_use_hrs', 0) for d in usage_data) / 7

    if risk_class == 0:  # Low
        return [
            "✅ Great job! Your phone usage is healthy.",
            "📵 Keep maintaining screen time under 3 hours/day.",
            "😴 Your night usage is minimal — keep it up!",
            "🏃 Stay active and keep balancing screen time with outdoor activities."
        ]
    elif risk_class == 1:  # Medium
        suggestions = [
            "⚠️ Your phone usage is moderate — time to be mindful.",
            f"📱 Average screen time: {avg_screen:.1f} hrs/day. Try to reduce to under 3 hrs.",
            "🔕 Turn on Do Not Disturb during study/work hours.",
            "⏰ Use app timers to limit social media to 1 hour/day."
        ]
        if avg_night > 0.5:
            suggestions.append("🌙 Avoid phone use after 10 PM to improve sleep quality.")
        return suggestions
    else:  # High
        suggestions = [
            "🚨 High addiction risk detected! Immediate action recommended.",
            f"📱 You're using your phone {avg_screen:.1f} hrs/day — that's too much.",
            f"📲 Social media alone: {avg_social:.1f} hrs/day. Set strict limits.",
            "🗓️ Try a digital detox — no phone for 2 hours each morning.",
            "📵 Delete or restrict your top 2 most-used apps this week.",
            "👨‍👩‍👧 Talk to someone you trust about reducing screen time."
        ]
        if avg_night > 1.0:
            suggestions.append("😴 Night usage is very high. Charge your phone outside your bedroom.")
        return suggestions


# ============================================================
# Helper: Generate weekly summary stats
# ============================================================
def get_summary(usage_data):
    return {
        'avg_screen_time':   round(sum(d.get('screen_time_hrs', 0)  for d in usage_data) / 7, 2),
        'avg_social_media':  round(sum(d.get('social_media_hrs', 0) for d in usage_data) / 7, 2),
        'avg_unlocks':       round(sum(d.get('unlocks', 0)           for d in usage_data) / 7, 1),
        'avg_night_use':     round(sum(d.get('night_use_hrs', 0)     for d in usage_data) / 7, 2),
        'total_screen_time': round(sum(d.get('screen_time_hrs', 0)  for d in usage_data), 2)
    }


# ============================================================
# Run the app
# ============================================================
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
