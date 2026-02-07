"""
train.py
Training script for the Lung Cancer Anomaly Detection System.

This script:
1. Downloads/loads the lung cancer dataset
2. Trains the Autoencoder model
3. Evaluates performance
4. Saves the production-ready model
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

# Add parent directory to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)
sys.path.insert(0, BASE_DIR)

from pipeline import LungCancerAnomalyDetector

# Paths
DATA_PATH = os.path.join(PARENT_DIR, 'data', 'lung_cancer.csv')
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'saved_models', 'lung_cancer_detector')


def load_data():
    """Load the lung cancer dataset."""
    if os.path.exists(DATA_PATH):
        print(f"Loading data from: {DATA_PATH}")
        return pd.read_csv(DATA_PATH)
    else:
        # Download if not exists
        print("Downloading dataset from Kaggle...")
        import kagglehub
        path = kagglehub.dataset_download("mysarahmadbhat/lung-cancer")

        # Find and load CSV
        csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
        csv_path = os.path.join(path, csv_files[0])
        df = pd.read_csv(csv_path)

        # Save locally
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        print(f"Data saved to: {DATA_PATH}")

        return df


def evaluate_model(detector, X_test, y_test):
    """Evaluate model performance on test set."""
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)

    # Get predictions
    results = detector.predict(X_test, return_details=True)
    y_pred = results['Is_Anomaly'].values

    # Get anomaly scores for ROC-AUC
    scores = results['Anomaly_Score'].values

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    try:
        roc_auc = roc_auc_score(y_test, scores)
    except:
        roc_auc = None

    print(f"\nTest Set Results:")
    print(f"  Samples: {len(y_test)}")
    print(f"  Anomalies (Cancer): {y_test.sum()}")
    print(f"  Normal: {(y_test == 0).sum()}")

    print(f"\nPerformance Metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f} (Critical for cancer detection)")
    print(f"  F1 Score:  {f1:.4f}")
    if roc_auc:
        print(f"  ROC-AUC:   {roc_auc:.4f}")

    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"  TN: {cm[0,0]:4d}  FP: {cm[0,1]:4d}")
    print(f"  FN: {cm[1,0]:4d}  TP: {cm[1,1]:4d}")

    # Risk level distribution
    print(f"\nRisk Level Distribution:")
    risk_counts = results['Risk_Level'].value_counts()
    for level in ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']:
        count = risk_counts.get(level, 0)
        print(f"  {level:8s}: {count:4d} ({100*count/len(results):5.1f}%)")

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }


def main():
    """Main training script."""
    print("="*60)
    print("LUNG CANCER ANOMALY DETECTOR - TRAINING")
    print("="*60)

    # Load data
    df = load_data()
    print(f"\nDataset shape: {df.shape}")

    # Prepare target
    target_col = 'LUNG_CANCER'
    if target_col in df.columns:
        if df[target_col].dtype == 'object':
            df['target'] = df[target_col].map({'YES': 1, 'NO': 0, 'Yes': 1, 'No': 0})
        else:
            df['target'] = df[target_col]
    else:
        print("Warning: No target column found. Using unsupervised mode.")
        df['target'] = 0

    # Split data for evaluation
    # Use stratified split to ensure both classes in train/test
    from sklearn.model_selection import train_test_split

    # For semi-supervised: train on normal, test on all
    normal_df = df[df['target'] == 0].copy()
    cancer_df = df[df['target'] == 1].copy()

    print(f"\nClass distribution:")
    print(f"  Normal (No Cancer): {len(normal_df)}")
    print(f"  Anomaly (Cancer): {len(cancer_df)}")

    # Split normal samples
    normal_train, normal_test = train_test_split(
        normal_df, test_size=0.25, random_state=42
    )

    # Training set: normal samples only
    train_df = normal_train.copy()

    # Test set: some normal + all cancer
    test_df = pd.concat([normal_test, cancer_df], ignore_index=True)
    test_df = test_df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle

    y_test = test_df['target'].values

    print(f"\nTraining set: {len(train_df)} samples (all normal)")
    print(f"Test set: {len(test_df)} samples ({(y_test==0).sum()} normal, {y_test.sum()} cancer)")

    # Initialize and train detector
    detector = LungCancerAnomalyDetector()
    detector.fit(train_df, target_column=target_col, verbose=True)

    # Evaluate
    # Drop target-related columns for prediction
    X_test = test_df.drop(columns=['target', target_col], errors='ignore')
    metrics = evaluate_model(detector, X_test, y_test)

    # Save model
    print("\n" + "="*60)
    print("SAVING MODEL")
    print("="*60)

    detector.save(MODEL_SAVE_PATH)

    # Print model info
    print("\nModel Info:")
    info = detector.get_model_info()
    for key, value in info.items():
        print(f"  {key}: {value}")

    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"\nModel saved to: {MODEL_SAVE_PATH}")
    print(f"Run 'python app.py' to start the GUI application")

    return detector, metrics


if __name__ == "__main__":
    detector, metrics = main()
