import joblib
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime

class LocalModel:
    def __init__(self, model_path, scaler_path, data_path):
        self.scaler = joblib.load(scaler_path)
        self.data_path = data_path
        self.weights_file = os.path.join(os.path.dirname(__file__), '..', 'weights', 'local_weights.json')

        # Ensure weights directory exists
        os.makedirs(os.path.dirname(self.weights_file), exist_ok=True)

        # Try to load saved weights first, otherwise load from pickle
        if self._load_weights():
            pass  # Weights loaded successfully
        else:
            # Load from original pickle file
            self.model = joblib.load(model_path)
            self._save_weights()  # Save initial state

    def _save_weights(self):
        """Save current model weights to file"""
        try:
            weights_data = {
                'coef': self.model.coef_.tolist(),
                'intercept': self.model.intercept_.tolist() if hasattr(self.model.intercept_, 'tolist') else float(self.model.intercept_),
                'classes': self.model.classes_.tolist() if hasattr(self.model, 'classes_') else [0, 1, 2],
                'timestamp': datetime.now().isoformat()
            }
            with open(self.weights_file, 'w') as f:
                json.dump(weights_data, f)
            return True
        except Exception as e:
            print(f'Error saving weights: {e}')
            return False

    def _load_weights(self):
        """Load model weights from file"""
        try:
            if os.path.exists(self.weights_file):
                with open(self.weights_file, 'r') as f:
                    weights_data = json.load(f)

                # Load base model structure first
                model_path = os.path.join(os.path.dirname(__file__), '../shared_resources/mini_model.pkl')
                self.model = joblib.load(model_path)

                # Set saved weights
                self.model.coef_ = np.array(weights_data['coef'])
                self.model.intercept_ = np.array(weights_data['intercept'])
                if 'classes' in weights_data:
                    self.model.classes_ = np.array(weights_data['classes'])

                print(f'Local weights loaded from: {weights_data.get("timestamp", "unknown")}')
                return True
        except Exception as e:
            print(f'Error loading weights: {e}')
        return False

    def train(self):
        df = pd.read_csv(self.data_path)
        X = df[[
            'blood_pressure', 'sleep_quality', 'headache', 'breathing_problem', 'noise_level', 'academic_performance']]
        y = df['stress_level']
        X_scaled = self.scaler.transform(X)
        self.model.fit(X_scaled, y)
        # Save weights after training
        self._save_weights()

    def get_weights(self):
        return self.model.coef_.tolist()

    def get_intercept(self):
        intercept = self.model.intercept_
        if hasattr(intercept, 'tolist'):
            intercept = intercept.tolist()
        return intercept

    def update_weights(self, weights, intercept):
        self.model.coef_ = np.array(weights)
        self.model.intercept_ = np.array(intercept) if isinstance(intercept, list) else intercept
        # Save weights after update
        self._save_weights()

    def predict(self, features):
        X_scaled = self.scaler.transform([features])
        return int(self.model.predict(X_scaled)[0])
