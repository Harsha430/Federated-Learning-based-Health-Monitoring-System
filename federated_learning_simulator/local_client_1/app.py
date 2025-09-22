import os
import json
import requests
import pandas as pd
import threading
import time
import numpy as np
import joblib
import shap
from datetime import datetime, timedelta
from flask import Flask, render_template, request, redirect, url_for, flash
from models.local_model import LocalModel

app = Flask(__name__)
app.secret_key = 'client1secret'

# Initialize local model
model_path = os.path.join(os.path.dirname(__file__), '../shared_resources/mini_model.pkl')
scaler_path = os.path.join(os.path.dirname(__file__), '../shared_resources/scaler.pkl')
data_path = os.path.join(os.path.dirname(__file__), 'data/user1.csv')
local_model = LocalModel(model_path, scaler_path, data_path)

status_log = []

# Feature names for SHAP explanations
FEATURE_NAMES = [
    'Blood Pressure', 'Sleep Quality', 'Headache Frequency',
    'Breathing Problems', 'Noise Sensitivity', 'Academic Performance'
]

FEATURE_ORDER = ['blood_pressure', 'sleep_quality', 'headache', 'breathing_problem', 'noise_level', 'academic_performance']

# Stress level mapping
STRESS_LABELS = {
    0: "Low Stress",
    1: "Moderate Stress",
    2: "High Stress"
}

def add_timestamped_log(message):
    """Add a timestamped message to the status log"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    status_log.append(f"[{timestamp}] {message}")
    # Keep only last 20 logs
    if len(status_log) > 20:
        status_log.pop(0)

def send_weights_to_global():
    """Send current model weights to global server"""
    try:
        payload = {
            'client_id': 'client1',
            'weights': local_model.get_weights(),
            'intercept': local_model.get_intercept()
        }
        resp = requests.post('http://localhost:5000/receive_weights', json=payload, timeout=3)
        if resp.status_code == 200:
            add_timestamped_log('AUTO weights sent to Global Server!')
            return True
        else:
            add_timestamped_log(f'AUTO send error: {resp.text}')
            return False
    except Exception as e:
        add_timestamped_log(f'AUTO send error: {e}')
        return False

def auto_training_cycle():
    """Automatically train and send weights every 24 hours (or 2 minutes for demo)"""
    # For demo purposes, use 2 minutes instead of 24 hours
    # Change TRAINING_INTERVAL = 24 * 60 * 60 for production (24 hours)
    TRAINING_INTERVAL = 2 * 60  # 2 minutes for demo

    # Initial delay before first auto-training
    time.sleep(30)  # Wait 30 seconds after startup

    while True:
        try:
            add_timestamped_log('AUTO training cycle started...')

            # Train the model
            local_model.train()
            add_timestamped_log('AUTO training complete.')

            # Send weights to global server
            if send_weights_to_global():
                add_timestamped_log(f'AUTO cycle complete. Next in {TRAINING_INTERVAL//60} minutes.')
            else:
                add_timestamped_log('AUTO cycle failed - will retry next cycle.')

        except Exception as e:
            add_timestamped_log(f'AUTO training error: {e}')

        # Wait for next cycle
        time.sleep(TRAINING_INTERVAL)

# Start auto-training thread
auto_thread = threading.Thread(target=auto_training_cycle, daemon=True)
auto_thread.start()
add_timestamped_log('Auto-training enabled: every 2 minutes (demo mode)')

@app.route('/')
def index():
    return render_template('index.html', log=status_log)

@app.route('/train', methods=['POST'])
def train():
    try:
        local_model.train()
        add_timestamped_log('MANUAL training complete.')

        # Send weights to global server
        if send_weights_to_global():
            add_timestamped_log('MANUAL weights sent successfully!')
        else:
            add_timestamped_log('MANUAL send failed!')

    except Exception as e:
        add_timestamped_log(f'MANUAL training error: {e}')
    return redirect(url_for('index'))

@app.route('/update_model', methods=['POST'])
def update_model():
    data = request.get_json()
    weights = data.get('weights')
    intercept = data.get('intercept')
    try:
        local_model.update_weights(weights, intercept)
        add_timestamped_log('Global model update received - NOW USING AVERAGED WEIGHTS!')
        return {'message': 'Model updated'}, 200
    except Exception as e:
        add_timestamped_log(f'Update error: {e}')
        return {'error': str(e)}, 400

# Build a background dataset for SHAP using available CSVs (client1 + client2); fallback to zeros
def _build_background_scaled(scaler):
    try:
        base_dir = os.path.dirname(__file__)
        c1 = os.path.abspath(os.path.join(base_dir, 'data', 'user1.csv'))
        c2 = os.path.abspath(os.path.join(base_dir, '..', 'local_client_2', 'data', 'user2.csv'))
        frames = []
        for path in [c1, c2]:
            if os.path.exists(path):
                df = pd.read_csv(path)
                if all(col in df.columns for col in FEATURE_ORDER):
                    frames.append(df[FEATURE_ORDER].copy())
        if frames:
            df_all = pd.concat(frames, ignore_index=True)
            df_sample = df_all.sample(n=min(100, len(df_all)), random_state=42)
            bg_scaled = scaler.transform(df_sample.values)
            return bg_scaled
    except Exception as e:
        add_timestamped_log(f"Background build failed, fallback to zeros: {e}")
    return np.zeros((20, len(FEATURE_ORDER)))

# SHAP explanation helper: returns (top3_text_lines, shap_values_list_all_features)
def get_shap_explanation(model, scaler, scaled_features_1d, raw_features_1d, numeric_prediction):
    try:
        background_scaled = _build_background_scaled(scaler)
        try:
            explainer = shap.Explainer(model, background_scaled)
            shap_exp = explainer(scaled_features_1d.reshape(1, -1))
            values = shap_exp.values
        except Exception:
            explainer = shap.LinearExplainer(model, background_scaled)
            values = explainer.shap_values(scaled_features_1d.reshape(1, -1))

        if isinstance(values, list):
            shap_vals = np.array(values[int(numeric_prediction)][0])
        else:
            arr = np.array(values)
            if arr.ndim == 3:
                shap_vals = arr[0, int(numeric_prediction), :]
            elif arr.ndim == 2:
                shap_vals = arr[0, :]
            else:
                shap_vals = arr.flatten()

        # Log all 6 SHAP values
        add_timestamped_log(f"SHAP values (all 6): {shap_vals.tolist()}")

        eps = 1e-6
        all_text = []
        for idx, val in enumerate(shap_vals):
            raw_v = raw_features_1d[idx]
            fname = FEATURE_NAMES[idx]
            if val > eps:
                direction = "increased stress"
            elif val < -eps:
                direction = "decreased stress"
            else:
                direction = "neutral"
            all_text.append(f"- {fname} = {raw_v:g} → {direction}")

        order = np.argsort(-np.abs(shap_vals))[:3]
        top3_text = [all_text[i] for i in order]
        add_timestamped_log("Final explanation text: " + " | ".join(top3_text))
        return top3_text, shap_vals.tolist()
    except Exception as e:
        add_timestamped_log(f"SHAP explanation error: {e}")
        return ["SHAP explanation unavailable due to error"], []

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Load model and scaler
        add_timestamped_log("Loading model and scaler for prediction...")
        model_pkl_path = os.path.join(os.path.dirname(__file__), '../shared_resources/mini_model.pkl')
        scaler_pkl_path = os.path.join(os.path.dirname(__file__), '../shared_resources/scaler.pkl')
        model = joblib.load(model_pkl_path)
        scaler = joblib.load(scaler_pkl_path)
        if hasattr(local_model, 'model') and hasattr(local_model.model, 'coef_'):
            model.coef_ = local_model.model.coef_
            model.intercept_ = local_model.model.intercept_
            if hasattr(local_model.model, 'classes_'):
                model.classes_ = local_model.model.classes_
        add_timestamped_log("✓ Model and scaler loaded successfully")
        if hasattr(model, 'classes_'):
            add_timestamped_log(f"Model classes_: {list(map(int, model.classes_))}")

        # Strict feature order and validation
        feature_order = FEATURE_ORDER
        add_timestamped_log(f"Feature order used: {feature_order}")
        raw_values = []
        for name in feature_order:
            val_str = request.form.get(name)
            if val_str is None or str(val_str).strip() == '':
                msg = f"Missing or empty input for: {name}"
                add_timestamped_log(msg)
                flash(msg)
                return redirect(url_for('index'))
            raw_values.append(float(val_str))
        raw_features_array = np.array(raw_values, dtype=float)
        add_timestamped_log(f"Raw input received: {raw_values}")

        # Scale and predict
        add_timestamped_log("Scaling inputs using scaler.transform()...")
        scaled_features = scaler.transform([raw_features_array])
        scaled_features_1d = scaled_features[0]
        add_timestamped_log(f"Scaled input after transformation: {scaled_features_1d.tolist()}")

        add_timestamped_log("Running model.predict on scaled values...")
        numeric_prediction = int(model.predict(scaled_features)[0])
        add_timestamped_log(f"Model’s raw prediction output: {numeric_prediction}")

        stress_level_text = STRESS_LABELS.get(numeric_prediction, "Unknown")
        add_timestamped_log(f"Final mapped label: {stress_level_text}")

        # SHAP for all 6, return top-3
        add_timestamped_log("Generating SHAP explanations...")
        top3_text, shap_values_list = get_shap_explanation(
            model, scaler, scaled_features_1d, raw_features_array, numeric_prediction)
        add_timestamped_log(f"SHAP values (echo): {shap_values_list}")

        explanation_text = "🧠 AI Explanation:\n" + "\n".join(top3_text)
        add_timestamped_log("Final explanation text block built.")
        result_text = f"Prediction: {stress_level_text}"

        return render_template('index.html',
                             result=result_text,
                             explanation=explanation_text,
                             log=status_log)

    except Exception as e:
        error_msg = f'Prediction error: {str(e)}'
        add_timestamped_log(error_msg)
        flash(error_msg)
        return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(port=5001, debug=True)
