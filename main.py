"""
main.py
Lung Cancer Anomaly Detection Pipeline

This script orchestrates the complete pipeline:
1. Data download and exploration
2. Preprocessing and feature engineering
3. Training 6 anomaly detection models
4. Evaluation and comparison

Run this script to execute the entire pipeline end-to-end.
"""

import os
import sys
import time
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Add current directory to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)


def print_banner():
    """Print welcome banner."""
    banner = """
    +===================================================================+
    |                                                                   |
    |        LUNG CANCER ANOMALY DETECTION PIPELINE                     |
    |                                                                   |
    |   Semi-Supervised Anomaly Detection with 6 Algorithms             |
    |                                                                   |
    |   Models: Isolation Forest, One-Class SVM, LOF,                   |
    |           Autoencoder, Elliptic Envelope, DBSCAN                  |
    |                                                                   |
    +===================================================================+
    """
    print(banner)


def run_pipeline():
    """Run the complete anomaly detection pipeline."""
    start_time = time.time()

    print_banner()

    # =========================================================================
    # STEP 1: DATA EXPLORATION
    # =========================================================================
    print("\n" + "="*70)
    print("STEP 1: DATA EXPLORATION")
    print("="*70)

    # Import with correct module names (using importlib for numbered files)
    import importlib.util

    def import_module(name, filepath):
        spec = importlib.util.spec_from_file_location(name, filepath)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    # Import modules
    data_exploration = import_module("data_exploration",
                                     os.path.join(BASE_DIR, "01_data_exploration.py"))
    preprocessing = import_module("preprocessing",
                                  os.path.join(BASE_DIR, "02_preprocessing.py"))
    anomaly_models = import_module("anomaly_models",
                                   os.path.join(BASE_DIR, "03_anomaly_models.py"))
    evaluation = import_module("evaluation",
                              os.path.join(BASE_DIR, "04_evaluation.py"))

    df = data_exploration.run_exploration()

    # =========================================================================
    # STEP 2: PREPROCESSING
    # =========================================================================
    print("\n" + "="*70)
    print("STEP 2: PREPROCESSING")
    print("="*70)

    X_train, X_test, y_train, y_test, preprocessor = preprocessing.run_preprocessing()

    print(f"\nData shapes:")
    print(f"  X_train: {X_train.shape} (normal samples only)")
    print(f"  X_test:  {X_test.shape} (mixed normal + anomaly)")
    print(f"  Anomaly ratio in test: {y_test.sum() / len(y_test):.2%}")

    # =========================================================================
    # STEP 3: TRAIN ANOMALY DETECTION MODELS
    # =========================================================================
    print("\n" + "="*70)
    print("STEP 3: TRAINING ANOMALY DETECTION MODELS")
    print("="*70)

    # Calculate contamination from test set
    contamination = y_test.sum() / len(y_test)
    print(f"\nExpected contamination: {contamination:.2%}")

    models = anomaly_models.train_all_models(X_train, contamination)

    # =========================================================================
    # STEP 4: EVALUATION
    # =========================================================================
    print("\n" + "="*70)
    print("STEP 4: EVALUATION AND COMPARISON")
    print("="*70)
    results, summary_df = evaluation.run_evaluation(models, X_test, y_test)

    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    elapsed_time = time.time() - start_time

    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)

    print(f"\nTotal execution time: {elapsed_time:.1f} seconds")

    print("\nGenerated outputs:")
    figures_dir = os.path.join(BASE_DIR, 'figures')
    for f in sorted(os.listdir(figures_dir)):
        print(f"  - figures/{f}")

    print("\nTop 3 Models by F1 Score:")
    top_3 = summary_df.head(3)
    for i, (model, row) in enumerate(top_3.iterrows(), 1):
        print(f"  {i}. {model}: F1={row['F1']:.3f}, ROC-AUC={row['ROC-AUC']:.3f}")

    print("\n" + "="*70)
    print("RECOMMENDATIONS")
    print("="*70)

    best_model = summary_df.index[0]
    best_metrics = summary_df.iloc[0]

    print(f"""
    Best Overall Model: {best_model}
    - F1 Score: {best_metrics['F1']:.3f}
    - Precision: {best_metrics['Precision']:.3f}
    - Recall: {best_metrics['Recall']:.3f}
    - ROC-AUC: {best_metrics['ROC-AUC']:.3f}

    Clinical Interpretation:
    - High recall is important for screening (don't miss cancer cases)
    - High precision reduces false alarms and unnecessary follow-ups
    - The F1 score balances both considerations

    Next Steps:
    1. Review figures/ for detailed visualizations
    2. Analyze score distributions to tune thresholds
    3. Consider ensemble of top models for robust predictions
    """)

    return models, results, summary_df


def predict_single_sample(models, sample, preprocessor=None):
    """
    Make predictions for a single patient sample.

    Parameters:
    -----------
    models : dict
        Trained models
    sample : dict or array
        Patient features
    preprocessor : LungCancerPreprocessor, optional
        Fitted preprocessor for scaling

    Returns:
    --------
    dict : Predictions from each model
    """
    import numpy as np

    if isinstance(sample, dict):
        # Convert dict to array in correct order
        feature_order = ['GENDER', 'AGE', 'SMOKING', 'YELLOW_FINGERS', 'ANXIETY',
                         'PEER_PRESSURE', 'CHRONIC DISEASE', 'FATIGUE', 'ALLERGY',
                         'WHEEZING', 'ALCOHOL CONSUMING', 'COUGHING',
                         'SHORTNESS OF BREATH', 'SWALLOWING DIFFICULTY', 'CHEST PAIN']
        sample = np.array([[sample.get(f, 0) for f in feature_order]])

    if preprocessor:
        sample = preprocessor.transform(sample)

    predictions = {}
    for name, model in models.items():
        pred = model.predict(sample)[0]
        score = model.score_samples(sample)[0]
        predictions[name] = {
            'prediction': 'ANOMALY (Cancer Risk)' if pred == 1 else 'NORMAL',
            'anomaly_score': score
        }

    return predictions


if __name__ == "__main__":
    # Run the complete pipeline
    models, results, summary = run_pipeline()
