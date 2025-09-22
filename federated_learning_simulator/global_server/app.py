import os
import json
import requests
import numpy as np
import threading
import time
import joblib
import shap
import pandas as pd
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash
from models.global_model import GlobalModel

app = Flask(__name__)
app.secret_key = 'supersecretkey'

# Initialize global model
scaler_path = os.path.join(os.path.dirname(__file__), '../shared_resources/scaler.pkl')
global_model = GlobalModel(scaler_path, create_empty=True)  # Start with empty model

# Track received weights
received_weights = {}

# Feature names for SHAP explanations
FEATURE_NAMES = [
    'Blood Pressure', 'Sleep Quality', 'Headache Frequency',
    'Breathing Problems', 'Noise Sensitivity', 'Academic Performance'
]

# Stress level mapping
STRESS_LABELS = {
    0: "Low Stress",
    1: "Moderate Stress",
    2: "High Stress"
}

FEATURE_ORDER = ['blood_pressure', 'sleep_quality', 'headache', 'breathing_problem', 'noise_level', 'academic_performance']

# Build a background dataset for SHAP: try combining both client CSVs; fallback to zeros in scaled space
def _build_background_scaled(scaler):
    try:
        base_dir = os.path.dirname(__file__)
        c1 = os.path.abspath(os.path.join(base_dir, '..', 'local_client_1', 'data', 'user1.csv'))
        c2 = os.path.abspath(os.path.join(base_dir, '..', 'local_client_2', 'data', 'user2.csv'))
        frames = []
        for path in [c1, c2]:
            if os.path.exists(path):
                df = pd.read_csv(path)
                # ensure required columns
                if all(col in df.columns for col in FEATURE_ORDER):
                    frames.append(df[FEATURE_ORDER].copy())
        if frames:
            df_all = pd.concat(frames, ignore_index=True)
            # take a small sample to keep SHAP fast
            df_sample = df_all.sample(n=min(100, len(df_all)), random_state=42)
            bg_scaled = scaler.transform(df_sample.values)
            return bg_scaled
    except Exception as e:
        global_model.add_log(f"Background build failed, fallback to zeros: {e}")
    # Fallback: 20 zero vectors in scaled space (mean of StandardScaler)
    return np.zeros((20, len(FEATURE_ORDER)))

# SHAP explanation helper: returns (top3_text_lines, shap_values_list_all_features)
def get_shap_explanation(model, scaler, scaled_features_1d, raw_features_1d, numeric_prediction):
    try:
        background_scaled = _build_background_scaled(scaler)
        # Prefer the unified Explainer API with background; fallback to LinearExplainer
        try:
            explainer = shap.Explainer(model, background_scaled)
            shap_exp = explainer(scaled_features_1d.reshape(1, -1))
            values = shap_exp.values
        except Exception:
            explainer = shap.LinearExplainer(model, background_scaled)
            values = explainer.shap_values(scaled_features_1d.reshape(1, -1))

        # Normalize into a 1D vector of contributions for the selected class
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

        # Log full vector for debugging
        global_model.add_log(f"SHAP values (all 6): {shap_vals.tolist()}")

        # Build human text for each feature, but only return top-3 by |SHAP|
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

        # Pick top-3 contributors by absolute value
        order = np.argsort(-np.abs(shap_vals))[:3]
        top3_text = [all_text[i] for i in order]
        # Log final explanation text
        global_model.add_log("Final explanation text: " + " | ".join(top3_text))
        return top3_text, shap_vals.tolist()

    except Exception as e:
        global_model.add_log(f"SHAP explanation error: {e}")
        return ["SHAP explanation unavailable due to error"], []

def auto_federated_averaging():
    """Automatically perform federated averaging when both clients send weights"""
    global received_weights
    last_processed = {}  # Track timestamps of last processed weights

    while True:
        try:
            if len(received_weights) >= 2 and 'client1' in received_weights and 'client2' in received_weights:
                # Get current time for this check
                current_time = datetime.now().timestamp()

                # Check if enough time has passed since last processing (at least 15 seconds)
                if current_time - last_processed.get('last_avg_time', 0) > 15:
                    global_model.add_log('Auto-averaging triggered - both clients ready!')

                    w1 = received_weights['client1']['weights']
                    w2 = received_weights['client2']['weights']
                    i1 = received_weights['client1']['intercept']
                    i2 = received_weights['client2']['intercept']

                    avg_weights = (np.array(w1) + np.array(w2)) / 2
                    avg_weights = avg_weights.tolist()
                    avg_intercept = (np.array(i1) + np.array(i2)) / 2
                    avg_intercept = avg_intercept.tolist() if isinstance(avg_intercept, np.ndarray) else float(avg_intercept)

                    global_model.update_weights(avg_weights, avg_intercept)
                    global_model.add_log('AUTO Federated Averaging complete!')

                    # Push to clients
                    success_count = 0
                    for client in ['client1', 'client2']:
                        port = 5001 if client == 'client1' else 5002
                        try:
                            response = requests.post(f'http://localhost:{port}/update_model', json={
                                'weights': avg_weights,
                                'intercept': avg_intercept
                            }, timeout=5)
                            if response.status_code == 200:
                                global_model.add_log(f"AUTO update sent to {client}")
                                success_count += 1
                            else:
                                global_model.add_log(f"Failed to update {client}: {response.status_code}")
                        except Exception as e:
                            global_model.add_log(f"Error auto-updating {client}: {e}")

                    # Clear weights and update timestamp
                    received_weights.clear()
                    last_processed['last_avg_time'] = current_time

                    global_model.add_log(f'AUTO federated learning cycle completed! ({success_count}/2 clients updated)')
                else:
                    # Recently processed, skip to avoid spam
                    pass

        except Exception as e:
            global_model.add_log(f'Auto-averaging error: {e}')

        time.sleep(15)  # Check every 15 seconds

# Start auto-averaging thread
auto_thread = threading.Thread(target=auto_federated_averaging, daemon=True)
auto_thread.start()

@app.route('/')
def index():
    status = {
        'client1': 'Received' if 'client1' in received_weights else 'Waiting',
        'client2': 'Received' if 'client2' in received_weights else 'Waiting'
    }
    log = global_model.get_log()
    return render_template('index.html', status=status, log=log)

@app.route('/receive_weights', methods=['POST'])
def receive_weights():
    data = request.get_json()
    client_id = data.get('client_id')
    weights = data.get('weights')
    intercept = data.get('intercept')
    if client_id and weights is not None and intercept is not None:
        received_weights[client_id] = {'weights': weights, 'intercept': intercept}
        global_model.add_log(f"Weights received from {client_id}")
        return {'message': 'Weights received'}, 200
    return {'error': 'Invalid data'}, 400

@app.route('/average_weights', methods=['POST'])
def average_weights():
    if 'client1' in received_weights and 'client2' in received_weights:
        w1 = received_weights['client1']['weights']
        w2 = received_weights['client2']['weights']
        i1 = received_weights['client1']['intercept']
        i2 = received_weights['client2']['intercept']
        avg_weights = (np.array(w1) + np.array(w2)) / 2
        avg_weights = avg_weights.tolist()
        avg_intercept = (np.array(i1) + np.array(i2)) / 2
        avg_intercept = avg_intercept.tolist() if isinstance(avg_intercept, np.ndarray) else float(avg_intercept)
        global_model.update_weights(avg_weights, avg_intercept)
        global_model.add_log('Federated Averaging complete. Clients updated.')
        # Push to clients
        for client in ['client1', 'client2']:
            port = 5001 if client == 'client1' else 5002
            try:
                requests.post(f'http://localhost:{port}/update_model', json={
                    'weights': avg_weights,
                    'intercept': avg_intercept
                }, timeout=3)
                global_model.add_log(f"Global model sent to {client}")
            except Exception as e:
                global_model.add_log(f"Error sending to {client}: {e}")
        received_weights.clear()
        return {'message': 'Averaging complete'}, 200
    return {'error': 'Weights from both clients not received'}, 400

@app.route('/predict', methods=['POST'])
def predict():
    try:
        global_model.add_log("Loading model and scaler for prediction...")
        model_pkl_path = os.path.join(os.path.dirname(__file__), '../shared_resources/mini_model.pkl')
        scaler_pkl_path = os.path.join(os.path.dirname(__file__), '../shared_resources/scaler.pkl')
        base_model = joblib.load(model_pkl_path)
        scaler = joblib.load(scaler_pkl_path)
        if hasattr(global_model, 'model') and hasattr(global_model.model, 'coef_'):
            base_model.coef_ = global_model.model.coef_
            base_model.intercept_ = global_model.model.intercept_
            if hasattr(global_model.model, 'classes_'):
                base_model.classes_ = global_model.model.classes_
        global_model.add_log("✓ Model and scaler loaded successfully")
        if hasattr(base_model, 'classes_'):
            global_model.add_log(f"Model classes_: {list(map(int, base_model.classes_))}")

        # Strict feature order and validation
        feature_order = FEATURE_ORDER
        global_model.add_log(f"Feature order used: {feature_order}")
        raw_values = []
        for name in feature_order:
            val_str = request.form.get(name)
            if val_str is None or str(val_str).strip() == '':
                msg = f"Missing or empty input for: {name}"
                global_model.add_log(msg)
                flash(msg)
                return redirect(url_for('index'))
            raw_values.append(float(val_str))
        raw_features_array = np.array(raw_values, dtype=float)
        global_model.add_log(f"Raw input received: {raw_values}")

        # Scale before prediction
        global_model.add_log("Scaling inputs using scaler.transform()...")
        scaled_features = scaler.transform([raw_features_array])
        scaled_features_1d = scaled_features[0]
        global_model.add_log(f"Scaled input after transformation: {scaled_features_1d.tolist()}")

        # Predict only on scaled values
        global_model.add_log("Running model.predict on scaled values...")
        numeric_prediction = int(base_model.predict(scaled_features)[0])
        global_model.add_log(f"Model’s raw prediction output: {numeric_prediction}")

        # Map to label
        stress_level_text = STRESS_LABELS.get(numeric_prediction, "Unknown")
        global_model.add_log(f"Final mapped label: {stress_level_text}")

        # SHAP: background from data, values for all 6, return top-3
        global_model.add_log("Generating SHAP explanations...")
        top3_text, shap_values_list = get_shap_explanation(
            base_model, scaler, scaled_features_1d, raw_features_array, numeric_prediction)
        global_model.add_log(f"SHAP values (echo): {shap_values_list}")

        # Build human-friendly block
        explanation_text = "🧠 AI Explanation:\n" + "\n".join(top3_text)
        result_text = f"Global Prediction: {stress_level_text}"
        global_model.add_log("Final explanation text block built.")

        return render_template('index.html',
                             result=result_text,
                             explanation=explanation_text,
                             status={
                                 'client1': 'Received' if 'client1' in received_weights else 'Waiting',
                                 'client2': 'Received' if 'client2' in received_weights else 'Waiting'
                             },
                             log=global_model.get_log())

    except Exception as e:
        error_msg = f'Global prediction error: {str(e)}'
        global_model.add_log(error_msg)
        flash(error_msg)
        return redirect(url_for('index'))

@app.route('/reset_model', methods=['POST'])
def reset_model():
    try:
        global_model.reset_to_empty()
        # Clear any received weights
        received_weights.clear()
        return redirect(url_for('index'))
    except Exception as e:
        global_model.add_log(f'Reset error: {e}')
        return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(port=5000, debug=True)
