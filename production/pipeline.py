"""
pipeline.py
Production-ready Lung Cancer Anomaly Detection Pipeline

This module provides a complete, production-grade anomaly detection system
using an Autoencoder neural network. The system is designed for clinical
screening applications with emphasis on high recall (catching cancer cases).

Key Features:
- Autoencoder-based anomaly detection
- Risk stratification (Low/Medium/High/Critical)
- Batch and single-sample prediction
- Model persistence (save/load)
- Comprehensive preprocessing
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

# Configuration
DEFAULT_CONFIG = {
    "model": {
        "hidden_dims": [10, 6, 3],  # Encoder architecture (decoder mirrors)
        "dropout": 0.1,
        "activation": "relu"
    },
    "training": {
        "epochs": 150,
        "batch_size": 16,
        "learning_rate": 0.001,
        "early_stopping_patience": 15,
        "validation_split": 0.2
    },
    "thresholds": {
        "low_risk": 1.0,       # Below this = low risk
        "medium_risk": 1.5,    # Below this = medium risk
        "high_risk": 2.0,      # Below this = high risk
        # Above high_risk = critical
    },
    "features": [
        "GENDER", "AGE", "SMOKING", "YELLOW_FINGERS", "ANXIETY",
        "PEER_PRESSURE", "CHRONIC DISEASE", "FATIGUE", "ALLERGY",
        "WHEEZING", "ALCOHOL CONSUMING", "COUGHING", "SHORTNESS OF BREATH",
        "SWALLOWING DIFFICULTY", "CHEST PAIN"
    ]
}


class AutoencoderNetwork(nn.Module):
    """
    Deep Autoencoder Neural Network for Anomaly Detection.

    Architecture:
    - Encoder: Compresses input to latent representation
    - Decoder: Reconstructs input from latent space
    - Anomaly Score: Reconstruction error (MSE)

    Higher reconstruction error = more anomalous = higher cancer risk
    """

    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float = 0.1):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims

        # Build Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        self.encoder = nn.Sequential(*encoder_layers)

        # Build Decoder (mirror of encoder)
        decoder_layers = []
        decoder_dims = list(reversed(hidden_dims[:-1])) + [input_dim]
        for h_dim in decoder_dims:
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU() if h_dim != input_dim else nn.Identity(),
                nn.Dropout(dropout) if h_dim != input_dim else nn.Identity()
            ])
            prev_dim = h_dim
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class LungCancerAnomalyDetector:
    """
    Production-ready Lung Cancer Anomaly Detection System.

    This class provides a complete pipeline for:
    1. Data preprocessing and validation
    2. Model training with early stopping
    3. Anomaly detection with risk stratification
    4. Model persistence (save/load)
    5. Batch and single-sample prediction

    Usage:
        detector = LungCancerAnomalyDetector()
        detector.fit(training_data)
        results = detector.predict(new_data)
        detector.save("model_path")
    """

    def __init__(self, config: Optional[Dict] = None):
        """Initialize the detector with configuration."""
        self.config = config or DEFAULT_CONFIG.copy()
        self.scaler = StandardScaler()
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.is_fitted = False
        self.threshold = None
        self.training_history = []
        self.feature_names = self.config["features"]
        self.metadata = {
            "created_at": None,
            "trained_at": None,
            "version": "1.0.0",
            "samples_trained": 0
        }

    def _validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and clean input data."""
        df = df.copy()

        # Standardize column names (handle variations)
        column_mapping = {}
        for col in df.columns:
            clean_col = col.strip().upper().replace('_', ' ')
            for feature in self.feature_names:
                if clean_col == feature.upper() or clean_col.replace(' ', '_') == feature.upper().replace(' ', '_'):
                    column_mapping[col] = feature
                    break

        df = df.rename(columns=column_mapping)

        return df

    def _preprocess_features(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        """
        Preprocess features for model input.

        Handles:
        - Gender encoding (M/F -> 0/1)
        - Binary feature encoding (1/2 -> 0/1)
        - Missing value imputation
        - Feature scaling
        """
        df = df.copy()

        # Get available features
        available_features = [f for f in self.feature_names if f in df.columns]

        # Handle GENDER encoding
        if 'GENDER' in df.columns:
            if df['GENDER'].dtype == 'object':
                df['GENDER'] = df['GENDER'].map({'M': 0, 'F': 1, 'm': 0, 'f': 1})
            df['GENDER'] = df['GENDER'].fillna(0)

        # Handle binary features (1/2 -> 0/1)
        binary_features = [f for f in available_features if f not in ['GENDER', 'AGE']]
        for col in binary_features:
            if col in df.columns:
                if df[col].max() == 2:
                    df[col] = df[col].map({1: 0, 2: 1})
                df[col] = df[col].fillna(0)

        # Handle AGE
        if 'AGE' in df.columns:
            df['AGE'] = df['AGE'].fillna(df['AGE'].median() if len(df) > 0 else 60)

        # Extract feature matrix
        X = df[available_features].values.astype(float)

        # Handle any remaining NaN
        X = np.nan_to_num(X, nan=0.0)

        # Scale features
        if fit:
            X = self.scaler.fit_transform(X)
        else:
            X = self.scaler.transform(X)

        return X

    def fit(self, data: Union[pd.DataFrame, np.ndarray],
            target_column: str = 'LUNG_CANCER',
            verbose: bool = True) -> 'LungCancerAnomalyDetector':
        """
        Train the anomaly detection model.

        Semi-supervised approach: Train ONLY on normal samples (no cancer).
        The model learns the pattern of healthy patients, and deviations
        from this pattern indicate potential cancer risk.

        Parameters:
        -----------
        data : DataFrame or array
            Training data containing features and optional target
        target_column : str
            Name of the target column (default: 'LUNG_CANCER')
        verbose : bool
            Print training progress

        Returns:
        --------
        self : Fitted detector
        """
        if verbose:
            print("="*60)
            print("TRAINING LUNG CANCER ANOMALY DETECTOR")
            print("="*60)
            print(f"Device: {self.device}")

        # Convert to DataFrame if needed
        if isinstance(data, np.ndarray):
            data = pd.DataFrame(data, columns=self.feature_names)

        data = self._validate_data(data)

        # Extract normal samples for training (semi-supervised)
        if target_column in data.columns:
            target = data[target_column]
            if target.dtype == 'object':
                normal_mask = target.isin(['NO', 'No', 'no', 0, '0'])
            else:
                normal_mask = target == 0

            X_normal = data[normal_mask].drop(columns=[target_column], errors='ignore')
            if verbose:
                print(f"Training on {len(X_normal)} normal samples (semi-supervised)")
        else:
            X_normal = data
            if verbose:
                print(f"Training on {len(X_normal)} samples (unsupervised)")

        # Preprocess
        X = self._preprocess_features(X_normal, fit=True)

        # Initialize model
        input_dim = X.shape[1]
        self.model = AutoencoderNetwork(
            input_dim=input_dim,
            hidden_dims=self.config["model"]["hidden_dims"],
            dropout=self.config["model"]["dropout"]
        ).to(self.device)

        # Prepare data
        X_tensor = torch.FloatTensor(X).to(self.device)
        dataset = TensorDataset(X_tensor, X_tensor)
        loader = DataLoader(
            dataset,
            batch_size=self.config["training"]["batch_size"],
            shuffle=True
        )

        # Training setup
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config["training"]["learning_rate"]
        )
        criterion = nn.MSELoss()

        # Training loop with early stopping
        best_loss = float('inf')
        patience_counter = 0

        self.model.train()
        for epoch in range(self.config["training"]["epochs"]):
            epoch_loss = 0
            for batch_x, _ in loader:
                optimizer.zero_grad()
                reconstructed = self.model(batch_x)
                loss = criterion(reconstructed, batch_x)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(loader)
            self.training_history.append(avg_loss)

            # Early stopping check
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self.config["training"]["early_stopping_patience"]:
                if verbose:
                    print(f"  Early stopping at epoch {epoch+1}")
                break

            if verbose and (epoch + 1) % 25 == 0:
                print(f"  Epoch {epoch+1}/{self.config['training']['epochs']}, Loss: {avg_loss:.6f}")

        # Calculate threshold on training data
        # For medical screening, use a LOW threshold to maximize recall
        # We'd rather have false positives than miss cancer cases
        self.model.eval()
        with torch.no_grad():
            train_scores = self._compute_anomaly_scores(X)
            # Use 75th percentile for high recall (catches more anomalies)
            self.threshold = np.percentile(train_scores, 75)
            if verbose:
                print(f"  Anomaly threshold (75th percentile - high recall): {self.threshold:.4f}")

        self.is_fitted = True
        self.metadata["trained_at"] = datetime.now().isoformat()
        self.metadata["samples_trained"] = len(X_normal)

        if verbose:
            print("="*60)
            print("TRAINING COMPLETE")
            print("="*60)

        return self

    def _compute_anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """Compute reconstruction error (anomaly score) for samples."""
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)

        with torch.no_grad():
            reconstructed = self.model(X_tensor)
            mse = ((X_tensor - reconstructed) ** 2).mean(dim=1)
            return mse.cpu().numpy()

    def _classify_risk(self, score: float) -> Tuple[str, str]:
        """
        Classify risk level based on anomaly score.

        Returns:
        --------
        risk_level : str
            LOW, MEDIUM, HIGH, or CRITICAL
        color : str
            Color code for visualization
        """
        thresholds = self.config["thresholds"]

        if score < thresholds["low_risk"]:
            return "LOW", "#2ecc71"  # Green
        elif score < thresholds["medium_risk"]:
            return "MEDIUM", "#f39c12"  # Orange
        elif score < thresholds["high_risk"]:
            return "HIGH", "#e74c3c"  # Red
        else:
            return "CRITICAL", "#9b59b6"  # Purple

    def predict(self, data: Union[pd.DataFrame, np.ndarray, Dict],
                return_details: bool = True) -> pd.DataFrame:
        """
        Predict anomaly scores and risk levels for new samples.

        Parameters:
        -----------
        data : DataFrame, array, or dict
            New samples to predict
        return_details : bool
            Include detailed risk information

        Returns:
        --------
        DataFrame with predictions and risk levels
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        # Handle single sample dict
        if isinstance(data, dict):
            data = pd.DataFrame([data])
        elif isinstance(data, np.ndarray):
            data = pd.DataFrame(data, columns=self.feature_names[:data.shape[1]])

        data = self._validate_data(data.copy())

        # Preprocess
        X = self._preprocess_features(data, fit=False)

        # Compute anomaly scores
        scores = self._compute_anomaly_scores(X)

        # Build results
        results = pd.DataFrame()
        results['Sample_ID'] = range(1, len(scores) + 1)
        results['Anomaly_Score'] = scores
        results['Is_Anomaly'] = (scores > self.threshold).astype(int)

        if return_details:
            risk_levels = []
            risk_colors = []
            recommendations = []

            for score in scores:
                level, color = self._classify_risk(score)
                risk_levels.append(level)
                risk_colors.append(color)

                if level == "LOW":
                    rec = "Regular screening schedule. No immediate action needed."
                elif level == "MEDIUM":
                    rec = "Consider follow-up appointment. Monitor symptoms."
                elif level == "HIGH":
                    rec = "Recommend additional diagnostic tests. Priority follow-up."
                else:
                    rec = "URGENT: Immediate specialist consultation recommended."
                recommendations.append(rec)

            results['Risk_Level'] = risk_levels
            results['Risk_Color'] = risk_colors
            results['Recommendation'] = recommendations
            results['Prediction'] = results['Is_Anomaly'].map({
                0: 'NORMAL',
                1: 'POTENTIAL CANCER RISK'
            })

        return results

    def predict_single(self, sample: Dict) -> Dict:
        """
        Predict for a single patient sample.

        Parameters:
        -----------
        sample : dict
            Patient features

        Returns:
        --------
        dict : Prediction results
        """
        results = self.predict(sample, return_details=True)
        row = results.iloc[0]

        return {
            "anomaly_score": float(row['Anomaly_Score']),
            "is_anomaly": bool(row['Is_Anomaly']),
            "risk_level": row['Risk_Level'],
            "prediction": row['Prediction'],
            "recommendation": row['Recommendation'],
            "threshold": self.threshold
        }

    def save(self, path: str) -> None:
        """Save the trained model and preprocessor."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Nothing to save.")

        os.makedirs(path, exist_ok=True)

        # Save model weights
        model_path = os.path.join(path, "model.pth")
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'input_dim': self.model.input_dim,
            'hidden_dims': self.model.hidden_dims
        }, model_path)

        # Save scaler and config
        meta_path = os.path.join(path, "metadata.pkl")
        with open(meta_path, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'config': self.config,
                'threshold': self.threshold,
                'metadata': self.metadata,
                'feature_names': self.feature_names,
                'training_history': self.training_history
            }, f)

        print(f"Model saved to: {path}")

    @classmethod
    def load(cls, path: str) -> 'LungCancerAnomalyDetector':
        """Load a trained model from disk."""
        # Load metadata
        meta_path = os.path.join(path, "metadata.pkl")
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)

        # Create detector instance
        detector = cls(config=meta['config'])
        detector.scaler = meta['scaler']
        detector.threshold = meta['threshold']
        detector.metadata = meta['metadata']
        detector.feature_names = meta['feature_names']
        detector.training_history = meta['training_history']

        # Load model
        model_path = os.path.join(path, "model.pth")
        checkpoint = torch.load(model_path, map_location=detector.device)

        detector.model = AutoencoderNetwork(
            input_dim=checkpoint['input_dim'],
            hidden_dims=checkpoint['hidden_dims']
        ).to(detector.device)
        detector.model.load_state_dict(checkpoint['model_state_dict'])
        detector.model.eval()

        detector.is_fitted = True
        print(f"Model loaded from: {path}")

        return detector

    def get_model_info(self) -> Dict:
        """Get model information and statistics."""
        return {
            "version": self.metadata["version"],
            "trained_at": self.metadata["trained_at"],
            "samples_trained": self.metadata["samples_trained"],
            "device": str(self.device),
            "threshold": self.threshold,
            "architecture": {
                "input_dim": self.model.input_dim if self.model else None,
                "hidden_dims": self.config["model"]["hidden_dims"]
            },
            "is_fitted": self.is_fitted
        }


# Utility function for quick predictions
def quick_predict(csv_path: str, model_path: str) -> pd.DataFrame:
    """
    Quick prediction utility for command-line usage.

    Parameters:
    -----------
    csv_path : str
        Path to CSV file with patient data
    model_path : str
        Path to saved model

    Returns:
    --------
    DataFrame with predictions
    """
    detector = LungCancerAnomalyDetector.load(model_path)
    data = pd.read_csv(csv_path)
    return detector.predict(data)


if __name__ == "__main__":
    # Demo usage
    print("Lung Cancer Anomaly Detection Pipeline")
    print("Run train.py to train the model")
    print("Run app.py to start the GUI")
