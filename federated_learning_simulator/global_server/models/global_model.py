import joblib
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
import json
from datetime import datetime

class GlobalModel:
    def __init__(self, scaler_path, create_empty=True):
        self.scaler = joblib.load(scaler_path)
        self.log = []
        self.weights_file = os.path.join(os.path.dirname(__file__), '..', 'weights', 'global_weights.json')

        # Ensure weights directory exists
        os.makedirs(os.path.dirname(self.weights_file), exist_ok=True)

        if create_empty:
            # Try to load saved weights first
            if self._load_weights():
                self.add_log('Global model loaded from saved weights!')
            else:
                # Create a new empty LogisticRegression model
                self.model = LogisticRegression(random_state=42, max_iter=1000)
                # Initialize with random small weights for 6 features
                n_features = 6
                n_classes = 3
                self.model.coef_ = np.random.normal(0, 0.01, (n_classes, n_features))
                self.model.intercept_ = np.random.normal(0, 0.01, n_classes)
                self.model.classes_ = np.array([0, 1, 2])  # Stress levels
                self.add_log('Global model initialized as EMPTY with random weights!')
        else:
            # Load pre-trained model (for fallback)
            model_path = os.path.join(os.path.dirname(__file__), '../shared_resources/mini_model.pkl')
            self.model = joblib.load(model_path)
            self.add_log('Global model loaded from pre-trained file')

    def _save_weights(self):
        """Save current model weights to file"""
        try:
            weights_data = {
                'coef': self.model.coef_.tolist(),
                'intercept': self.model.intercept_.tolist() if hasattr(self.model.intercept_, 'tolist') else float(self.model.intercept_),
                'classes': self.model.classes_.tolist(),
                'timestamp': datetime.now().isoformat()
            }
            with open(self.weights_file, 'w') as f:
                json.dump(weights_data, f)
            return True
        except Exception as e:
            self.add_log(f'Error saving weights: {e}')
            return False

    def _load_weights(self):
        """Load model weights from file"""
        try:
            if os.path.exists(self.weights_file):
                with open(self.weights_file, 'r') as f:
                    weights_data = json.load(f)

                # Create model and set weights
                self.model = LogisticRegression(random_state=42, max_iter=1000)
                self.model.coef_ = np.array(weights_data['coef'])
                self.model.intercept_ = np.array(weights_data['intercept'])
                self.model.classes_ = np.array(weights_data['classes'])

                # Log when weights were saved
                timestamp = weights_data.get('timestamp', 'unknown')
                self.add_log(f'Weights loaded from: {timestamp}')
                return True
        except Exception as e:
            self.add_log(f'Error loading weights: {e}')
        return False

    def reset_to_empty(self):
        """Reset model to empty state and clear saved weights"""
        try:
            # Delete saved weights file
            if os.path.exists(self.weights_file):
                os.remove(self.weights_file)

            # Create new empty model
            self.model = LogisticRegression(random_state=42, max_iter=1000)
            n_features = 6
            n_classes = 3
            self.model.coef_ = np.random.normal(0, 0.01, (n_classes, n_features))
            self.model.intercept_ = np.random.normal(0, 0.01, n_classes)
            self.model.classes_ = np.array([0, 1, 2])
            self.add_log('Model RESET to empty state - saved weights cleared!')
            return True
        except Exception as e:
            self.add_log(f'Reset error: {e}')
            return False

    def update_weights(self, weights, intercept):
        self.model.coef_ = np.array(weights)
        self.model.intercept_ = np.array(intercept) if isinstance(intercept, list) else intercept
        # Save weights after update
        if self._save_weights():
            self.add_log('Weights updated and saved to disk!')

    def predict(self, features):
        X_scaled = self.scaler.transform([features])
        return int(self.model.predict(X_scaled)[0])

    def add_log(self, msg):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log.append(f"[{timestamp}] {msg}")

    def get_log(self):
        return self.log[-15:]  # Show last 15 logs
