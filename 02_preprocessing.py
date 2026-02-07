"""
02_preprocessing.py
Data preprocessing for anomaly detection pipeline.
Includes encoding, scaling, and semi-supervised train/test splitting.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import pickle

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')

os.makedirs(DATA_DIR, exist_ok=True)


class LungCancerPreprocessor:
    """
    Preprocessor for lung cancer anomaly detection.

    Semi-supervised approach:
    - Training set: Only normal samples (no lung cancer)
    - Test set: Mix of normal + anomalies (lung cancer cases)
    """

    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.target_col = None
        self.feature_cols = None
        self.is_fitted = False

    def load_data(self, path=None):
        """Load the lung cancer dataset."""
        if path is None:
            path = os.path.join(DATA_DIR, 'lung_cancer.csv')

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Data file not found at {path}. "
                "Please run 01_data_exploration.py first."
            )

        df = pd.read_csv(path)
        print(f"Loaded {len(df)} samples from {path}")
        return df

    def encode_features(self, df):
        """
        Encode categorical and binary features.

        - Gender: M/F -> 0/1
        - Binary features: 1/2 -> 0/1 (for consistency)
        - Target: YES/NO -> 1/0
        """
        df = df.copy()

        # Identify target column
        self.target_col = 'LUNG_CANCER' if 'LUNG_CANCER' in df.columns else df.columns[-1]
        self.feature_cols = [col for col in df.columns if col != self.target_col]

        print(f"\nTarget column: {self.target_col}")
        print(f"Feature columns: {self.feature_cols}")

        # Encode GENDER (M/F -> 0/1)
        if 'GENDER' in df.columns:
            df['GENDER'] = df['GENDER'].map({'M': 0, 'F': 1})
            print("Encoded GENDER: M=0, F=1")

        # Encode binary features (1/2 -> 0/1)
        binary_cols = [col for col in self.feature_cols
                       if col not in ['GENDER', 'AGE'] and df[col].nunique() == 2]

        for col in binary_cols:
            # Check if values are 1/2 (common encoding in this dataset)
            if set(df[col].unique()).issubset({1, 2}):
                df[col] = df[col].map({1: 0, 2: 1})

        if binary_cols:
            print(f"Encoded binary features (1->0, 2->1): {binary_cols}")

        # Encode target (YES/NO -> 1/0, where 1 = anomaly)
        if df[self.target_col].dtype == 'object':
            df[self.target_col] = df[self.target_col].map({'NO': 0, 'YES': 1})
            print(f"Encoded target: NO=0 (normal), YES=1 (anomaly/cancer)")

        return df

    def split_data(self, df, test_size=0.2, random_state=42):
        """
        Create semi-supervised train/test split.

        Strategy:
        - Training: Only normal samples (no cancer) for anomaly detection
        - Test: Mix of normal and anomaly samples for evaluation

        Parameters:
        -----------
        df : DataFrame
            Preprocessed data
        test_size : float
            Fraction of normal samples to include in test set
        random_state : int
            Random seed for reproducibility

        Returns:
        --------
        X_train, X_test, y_train, y_test
        """
        X = df[self.feature_cols].values
        y = df[self.target_col].values

        # Separate normal and anomaly samples
        normal_mask = y == 0
        anomaly_mask = y == 1

        X_normal = X[normal_mask]
        y_normal = y[normal_mask]
        X_anomaly = X[anomaly_mask]
        y_anomaly = y[anomaly_mask]

        print(f"\nClass distribution:")
        print(f"  Normal samples (no cancer): {len(X_normal)}")
        print(f"  Anomaly samples (cancer): {len(X_anomaly)}")

        # Split normal samples into train/test
        X_normal_train, X_normal_test, y_normal_train, y_normal_test = train_test_split(
            X_normal, y_normal,
            test_size=test_size,
            random_state=random_state
        )

        # Training set: only normal samples
        X_train = X_normal_train
        y_train = y_normal_train

        # Test set: normal test samples + ALL anomaly samples
        X_test = np.vstack([X_normal_test, X_anomaly])
        y_test = np.concatenate([y_normal_test, y_anomaly])

        # Shuffle test set
        shuffle_idx = np.random.RandomState(random_state).permutation(len(X_test))
        X_test = X_test[shuffle_idx]
        y_test = y_test[shuffle_idx]

        print(f"\nSemi-supervised split:")
        print(f"  Training set: {len(X_train)} samples (all normal)")
        print(f"  Test set: {len(X_test)} samples ({sum(y_test == 0)} normal, {sum(y_test == 1)} anomaly)")
        print(f"  Contamination ratio in test: {sum(y_test == 1) / len(y_test):.2%}")

        return X_train, X_test, y_train, y_test

    def fit_scaler(self, X_train):
        """Fit the standard scaler on training data."""
        self.scaler.fit(X_train)
        self.is_fitted = True
        print("\nFitted StandardScaler on training data")
        return self

    def transform(self, X):
        """Transform features using the fitted scaler."""
        if not self.is_fitted:
            raise RuntimeError("Scaler not fitted. Call fit_scaler first.")
        return self.scaler.transform(X)

    def fit_transform(self, X_train):
        """Fit scaler and transform training data."""
        self.fit_scaler(X_train)
        return self.transform(X_train)

    def save(self, path=None):
        """Save the preprocessor state."""
        if path is None:
            path = os.path.join(DATA_DIR, 'preprocessor.pkl')

        with open(path, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'target_col': self.target_col,
                'feature_cols': self.feature_cols,
                'is_fitted': self.is_fitted
            }, f)
        print(f"Preprocessor saved to: {path}")

    def load(self, path=None):
        """Load the preprocessor state."""
        if path is None:
            path = os.path.join(DATA_DIR, 'preprocessor.pkl')

        with open(path, 'rb') as f:
            state = pickle.load(f)

        self.scaler = state['scaler']
        self.target_col = state['target_col']
        self.feature_cols = state['feature_cols']
        self.is_fitted = state['is_fitted']
        print(f"Preprocessor loaded from: {path}")
        return self


def run_preprocessing():
    """Run the complete preprocessing pipeline."""
    print("\n" + "="*60)
    print("LUNG CANCER DATA PREPROCESSING")
    print("="*60)

    # Initialize preprocessor
    preprocessor = LungCancerPreprocessor()

    # Load data
    df = preprocessor.load_data()

    # Encode features
    df_encoded = preprocessor.encode_features(df)

    # Split data (semi-supervised)
    X_train, X_test, y_train, y_test = preprocessor.split_data(df_encoded)

    # Scale features
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)

    # Save preprocessed data
    np.savez(
        os.path.join(DATA_DIR, 'preprocessed_data.npz'),
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        feature_cols=preprocessor.feature_cols
    )
    print(f"\nPreprocessed data saved to: {DATA_DIR}/preprocessed_data.npz")

    # Save preprocessor
    preprocessor.save()

    print("\n" + "="*60)
    print("PREPROCESSING COMPLETE")
    print("="*60)

    return X_train_scaled, X_test_scaled, y_train, y_test, preprocessor


def load_preprocessed_data(path=None):
    """Load preprocessed data from disk."""
    if path is None:
        path = os.path.join(DATA_DIR, 'preprocessed_data.npz')

    data = np.load(path, allow_pickle=True)
    return (
        data['X_train'],
        data['X_test'],
        data['y_train'],
        data['y_test'],
        data['feature_cols']
    )


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, preprocessor = run_preprocessing()

    print(f"\nFinal shapes:")
    print(f"  X_train: {X_train.shape}")
    print(f"  X_test: {X_test.shape}")
    print(f"  y_train: {y_train.shape}")
    print(f"  y_test: {y_test.shape}")
