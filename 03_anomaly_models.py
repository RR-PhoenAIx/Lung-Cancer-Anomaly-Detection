"""
03_anomaly_models.py
Implement 6 anomaly detection algorithms:
1. Isolation Forest
2. One-Class SVM
3. Local Outlier Factor (LOF)
4. Autoencoder (PyTorch)
5. Elliptic Envelope
6. DBSCAN
"""

import os
import numpy as np
import pickle
from abc import ABC, abstractmethod

# Scikit-learn models
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.covariance import EllipticEnvelope
from sklearn.cluster import DBSCAN

# PyTorch for Autoencoder
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(DATA_DIR, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)


class AnomalyDetector(ABC):
    """Base class for anomaly detectors."""

    def __init__(self, name):
        self.name = name
        self.model = None
        self.is_fitted = False

    @abstractmethod
    def fit(self, X_train):
        """Fit the model on normal data."""
        pass

    @abstractmethod
    def predict(self, X):
        """Predict anomaly labels. Returns 1 for anomaly, 0 for normal."""
        pass

    @abstractmethod
    def score_samples(self, X):
        """Return anomaly scores. Higher = more anomalous."""
        pass

    def save(self, path=None):
        """Save the model."""
        if path is None:
            path = os.path.join(MODELS_DIR, f'{self.name}.pkl')
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        print(f"Model saved: {path}")

    @classmethod
    def load(cls, path):
        """Load a saved model."""
        with open(path, 'rb') as f:
            return pickle.load(f)


class IsolationForestDetector(AnomalyDetector):
    """
    Isolation Forest for anomaly detection.

    Idea: Anomalies are isolated with fewer random partitions.
    """

    def __init__(self, n_estimators=100, contamination='auto', random_state=42):
        super().__init__('isolation_forest')
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1
        )

    def fit(self, X_train):
        print(f"Training {self.name}...")
        self.model.fit(X_train)
        self.is_fitted = True
        print(f"  Trained on {len(X_train)} samples")
        return self

    def predict(self, X):
        # Isolation Forest returns -1 for anomaly, 1 for normal
        preds = self.model.predict(X)
        # Convert to 1 for anomaly, 0 for normal
        return (preds == -1).astype(int)

    def score_samples(self, X):
        # Returns negative scores; more negative = more anomalous
        # Invert so higher = more anomalous
        return -self.model.score_samples(X)

    def feature_importances(self):
        """Get feature importances based on average path lengths."""
        # Isolation Forest doesn't directly provide feature importances
        # but we can estimate them from the tree structures
        return None


class OneClassSVMDetector(AnomalyDetector):
    """
    One-Class SVM for anomaly detection.

    Idea: Learn a boundary around normal data in high-dimensional space.
    """

    def __init__(self, kernel='rbf', nu=0.1, gamma='scale'):
        super().__init__('one_class_svm')
        self.model = OneClassSVM(
            kernel=kernel,
            nu=nu,
            gamma=gamma
        )

    def fit(self, X_train):
        print(f"Training {self.name}...")
        self.model.fit(X_train)
        self.is_fitted = True
        print(f"  Trained on {len(X_train)} samples")
        return self

    def predict(self, X):
        preds = self.model.predict(X)
        return (preds == -1).astype(int)

    def score_samples(self, X):
        # Distance to the decision boundary (negative = outside)
        return -self.model.decision_function(X)


class LOFDetector(AnomalyDetector):
    """
    Local Outlier Factor for anomaly detection.

    Idea: Anomalies have lower local density than their neighbors.
    """

    def __init__(self, n_neighbors=20, contamination='auto'):
        super().__init__('lof')
        self.model = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            contamination=contamination,
            novelty=True  # Enable predict on new data
        )

    def fit(self, X_train):
        print(f"Training {self.name}...")
        self.model.fit(X_train)
        self.is_fitted = True
        print(f"  Trained on {len(X_train)} samples")
        return self

    def predict(self, X):
        preds = self.model.predict(X)
        return (preds == -1).astype(int)

    def score_samples(self, X):
        # Negative LOF scores; more negative = more anomalous
        return -self.model.score_samples(X)


class EllipticEnvelopeDetector(AnomalyDetector):
    """
    Elliptic Envelope for anomaly detection.

    Idea: Fit a Gaussian distribution to normal data, detect outliers.
    Assumes data is Gaussian (works well for unimodal data).
    """

    def __init__(self, contamination=0.1, random_state=42):
        super().__init__('elliptic_envelope')
        self.model = EllipticEnvelope(
            contamination=contamination,
            random_state=random_state
        )

    def fit(self, X_train):
        print(f"Training {self.name}...")
        self.model.fit(X_train)
        self.is_fitted = True
        print(f"  Trained on {len(X_train)} samples")
        return self

    def predict(self, X):
        preds = self.model.predict(X)
        return (preds == -1).astype(int)

    def score_samples(self, X):
        return -self.model.score_samples(X)


class DBSCANDetector(AnomalyDetector):
    """
    DBSCAN for anomaly detection.

    Idea: Points not assigned to any cluster are anomalies.
    Note: DBSCAN doesn't directly support novelty detection,
    so we use a distance-based approach for new samples.
    """

    def __init__(self, eps=0.5, min_samples=5):
        super().__init__('dbscan')
        self.eps = eps
        self.min_samples = min_samples
        self.model = DBSCAN(eps=eps, min_samples=min_samples)
        self.X_train = None
        self.core_samples = None

    def fit(self, X_train):
        print(f"Training {self.name}...")
        self.X_train = X_train
        labels = self.model.fit_predict(X_train)

        # Store core sample indices
        self.core_samples = X_train[self.model.core_sample_indices_]
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)

        print(f"  Found {n_clusters} clusters, {n_noise} noise points")
        self.is_fitted = True
        return self

    def predict(self, X):
        scores = self.score_samples(X)
        # Threshold based on eps
        return (scores > self.eps).astype(int)

    def score_samples(self, X):
        """
        Score based on minimum distance to core samples.
        Higher distance = more anomalous.
        """
        if len(self.core_samples) == 0:
            return np.ones(len(X)) * np.inf

        # Calculate minimum distance to any core sample
        from sklearn.metrics import pairwise_distances
        distances = pairwise_distances(X, self.core_samples)
        min_distances = distances.min(axis=1)
        return min_distances


# Autoencoder Model (PyTorch)
class AutoencoderNetwork(nn.Module):
    """Neural network architecture for the autoencoder."""

    def __init__(self, input_dim, hidden_dims=[8, 4]):
        super().__init__()

        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim)
            ])
            prev_dim = h_dim
        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder (mirror of encoder)
        decoder_layers = []
        for h_dim in reversed(hidden_dims[:-1]):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim)
            ])
            prev_dim = h_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def encode(self, x):
        return self.encoder(x)


class AutoencoderDetector(AnomalyDetector):
    """
    Autoencoder for anomaly detection.

    Idea: Train to reconstruct normal data. Anomalies have high reconstruction error.
    """

    def __init__(self, hidden_dims=[8, 4], epochs=100, batch_size=32,
                 learning_rate=0.001, threshold_percentile=95, random_state=42):
        super().__init__('autoencoder')
        self.hidden_dims = hidden_dims
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.threshold_percentile = threshold_percentile
        self.random_state = random_state

        self.network = None
        self.threshold = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.train_losses = []

        torch.manual_seed(random_state)

    def fit(self, X_train):
        print(f"Training {self.name}...")
        print(f"  Device: {self.device}")

        input_dim = X_train.shape[1]
        self.network = AutoencoderNetwork(input_dim, self.hidden_dims).to(self.device)

        # Prepare data
        X_tensor = torch.FloatTensor(X_train).to(self.device)
        dataset = TensorDataset(X_tensor, X_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # Training
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()

        self.network.train()
        for epoch in range(self.epochs):
            epoch_loss = 0
            for batch_x, _ in loader:
                optimizer.zero_grad()
                reconstructed = self.network(batch_x)
                loss = criterion(reconstructed, batch_x)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(loader)
            self.train_losses.append(avg_loss)

            if (epoch + 1) % 20 == 0:
                print(f"    Epoch {epoch+1}/{self.epochs}, Loss: {avg_loss:.6f}")

        # Calculate threshold on training data
        self.network.eval()
        with torch.no_grad():
            train_scores = self._compute_reconstruction_error(X_train)
            self.threshold = np.percentile(train_scores, self.threshold_percentile)
            print(f"  Threshold (p{self.threshold_percentile}): {self.threshold:.6f}")

        self.is_fitted = True
        return self

    def _compute_reconstruction_error(self, X):
        """Compute MSE reconstruction error for each sample."""
        self.network.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)

        with torch.no_grad():
            reconstructed = self.network(X_tensor)
            mse = ((X_tensor - reconstructed) ** 2).mean(dim=1)
            return mse.cpu().numpy()

    def predict(self, X):
        scores = self.score_samples(X)
        return (scores > self.threshold).astype(int)

    def score_samples(self, X):
        return self._compute_reconstruction_error(X)

    def get_latent_representation(self, X):
        """Get the encoded (latent) representation of samples."""
        self.network.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        with torch.no_grad():
            return self.network.encode(X_tensor).cpu().numpy()


def get_all_models(contamination=0.1):
    """
    Create instances of all anomaly detection models.

    Parameters:
    -----------
    contamination : float
        Expected proportion of anomalies in the test set

    Returns:
    --------
    dict : Dictionary of model name -> model instance
    """
    # Clamp contamination to valid ranges for sklearn models
    # sklearn requires contamination in (0, 0.5] for most models
    sklearn_contamination = min(contamination, 0.5)

    # For nu parameter in One-Class SVM, must be in (0, 1]
    nu_param = min(contamination, 0.5)

    # For autoencoder threshold, use actual contamination
    threshold_pct = max(5, min(95, 100 * (1 - contamination)))

    print(f"  Adjusted contamination for sklearn: {sklearn_contamination:.2%}")

    models = {
        'Isolation Forest': IsolationForestDetector(
            n_estimators=100,
            contamination=sklearn_contamination
        ),
        'One-Class SVM': OneClassSVMDetector(
            kernel='rbf',
            nu=nu_param,
            gamma='scale'
        ),
        'LOF': LOFDetector(
            n_neighbors=min(20, 10),  # Reduce neighbors for small training set
            contamination=sklearn_contamination
        ),
        'Elliptic Envelope': EllipticEnvelopeDetector(
            contamination=sklearn_contamination
        ),
        'DBSCAN': DBSCANDetector(
            eps=1.5,  # Tuned for standardized data
            min_samples=3  # Reduce for small training set
        ),
        'Autoencoder': AutoencoderDetector(
            hidden_dims=[8, 4],
            epochs=100,
            batch_size=16,
            threshold_percentile=threshold_pct
        )
    }
    return models


def train_all_models(X_train, contamination=0.1):
    """
    Train all anomaly detection models.

    Parameters:
    -----------
    X_train : array-like
        Training data (normal samples only)
    contamination : float
        Expected proportion of anomalies

    Returns:
    --------
    dict : Dictionary of trained models
    """
    print("\n" + "="*60)
    print("TRAINING ANOMALY DETECTION MODELS")
    print("="*60)

    models = get_all_models(contamination)

    for name, model in models.items():
        print(f"\n--- {name} ---")
        model.fit(X_train)

    print("\n" + "="*60)
    print("ALL MODELS TRAINED")
    print("="*60)

    return models


if __name__ == "__main__":
    # Import using importlib for numbered files
    import importlib.util

    def import_module(name, filepath):
        spec = importlib.util.spec_from_file_location(name, filepath)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    preprocessing = import_module("preprocessing",
                                  os.path.join(BASE_DIR, "02_preprocessing.py"))

    # Load preprocessed data
    print("Loading preprocessed data...")
    X_train, X_test, y_train, y_test, feature_cols = preprocessing.load_preprocessed_data()

    # Calculate contamination from test set
    contamination = y_test.sum() / len(y_test)
    print(f"Test set contamination: {contamination:.2%}")

    # Train all models
    models = train_all_models(X_train, contamination)

    # Quick test predictions
    print("\n" + "="*60)
    print("QUICK PREDICTION TEST")
    print("="*60)

    for name, model in models.items():
        preds = model.predict(X_test)
        print(f"\n{name}:")
        print(f"  Predicted anomalies: {preds.sum()} / {len(preds)}")
        print(f"  Actual anomalies: {y_test.sum()} / {len(y_test)}")
