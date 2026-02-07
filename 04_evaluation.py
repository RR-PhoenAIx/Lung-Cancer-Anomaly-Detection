"""
04_evaluation.py
Evaluation framework for anomaly detection models.
Includes metrics, visualizations, and model comparison.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve, average_precision_score
)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

# Style settings
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6', '#f39c12', '#1abc9c']


def calculate_metrics(y_true, y_pred, y_scores=None):
    """
    Calculate comprehensive evaluation metrics.

    Parameters:
    -----------
    y_true : array
        True labels (0=normal, 1=anomaly)
    y_pred : array
        Predicted labels
    y_scores : array, optional
        Anomaly scores for ROC/PR curves

    Returns:
    --------
    dict : Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred)
    }

    # Calculate ROC-AUC and PR-AUC if scores available
    if y_scores is not None:
        try:
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            metrics['roc_auc'] = auc(fpr, tpr)
            metrics['fpr'] = fpr
            metrics['tpr'] = tpr

            precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_scores)
            metrics['pr_auc'] = average_precision_score(y_true, y_scores)
            metrics['precision_curve'] = precision_curve
            metrics['recall_curve'] = recall_curve
        except Exception as e:
            print(f"Warning: Could not calculate AUC metrics: {e}")
            metrics['roc_auc'] = np.nan
            metrics['pr_auc'] = np.nan

    return metrics


def evaluate_all_models(models, X_test, y_test):
    """
    Evaluate all models and return results.

    Parameters:
    -----------
    models : dict
        Dictionary of model name -> trained model
    X_test : array
        Test features
    y_test : array
        True labels

    Returns:
    --------
    dict : Dictionary of model name -> metrics
    """
    print("\n" + "="*60)
    print("EVALUATING ALL MODELS")
    print("="*60)

    results = {}

    for name, model in models.items():
        print(f"\n--- {name} ---")

        # Get predictions and scores
        y_pred = model.predict(X_test)
        y_scores = model.score_samples(X_test)

        # Calculate metrics
        metrics = calculate_metrics(y_test, y_pred, y_scores)
        results[name] = metrics

        # Print summary
        print(f"  Accuracy:  {metrics['accuracy']:.3f}")
        print(f"  Precision: {metrics['precision']:.3f}")
        print(f"  Recall:    {metrics['recall']:.3f}")
        print(f"  F1 Score:  {metrics['f1']:.3f}")
        if 'roc_auc' in metrics and not np.isnan(metrics['roc_auc']):
            print(f"  ROC-AUC:   {metrics['roc_auc']:.3f}")
            print(f"  PR-AUC:    {metrics['pr_auc']:.3f}")

    return results


def plot_confusion_matrices(results, save=True):
    """Plot confusion matrices for all models."""
    n_models = len(results)
    n_cols = 3
    n_rows = (n_models + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
    axes = axes.flatten() if n_models > 1 else [axes]

    for i, (name, metrics) in enumerate(results.items()):
        ax = axes[i]
        cm = metrics['confusion_matrix']

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Normal', 'Anomaly'],
                    yticklabels=['Normal', 'Anomaly'])
        ax.set_title(f'{name}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')

    # Hide empty subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle('Confusion Matrices', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save:
        plt.savefig(os.path.join(FIGURES_DIR, '05_confusion_matrices.png'), dpi=150)
        print(f"Saved: {FIGURES_DIR}/05_confusion_matrices.png")
    plt.close()


def plot_roc_curves(results, save=True):
    """Plot ROC curves for all models."""
    fig, ax = plt.subplots(figsize=(10, 8))

    for i, (name, metrics) in enumerate(results.items()):
        if 'fpr' in metrics and 'tpr' in metrics:
            fpr, tpr = metrics['fpr'], metrics['tpr']
            roc_auc = metrics.get('roc_auc', 0)
            ax.plot(fpr, tpr, color=COLORS[i % len(COLORS)], lw=2,
                    label=f'{name} (AUC = {roc_auc:.3f})')

    # Random baseline
    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random (AUC = 0.500)')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save:
        plt.savefig(os.path.join(FIGURES_DIR, '06_roc_curves.png'), dpi=150)
        print(f"Saved: {FIGURES_DIR}/06_roc_curves.png")
    plt.close()


def plot_precision_recall_curves(results, save=True):
    """Plot Precision-Recall curves for all models."""
    fig, ax = plt.subplots(figsize=(10, 8))

    for i, (name, metrics) in enumerate(results.items()):
        if 'precision_curve' in metrics and 'recall_curve' in metrics:
            precision = metrics['precision_curve']
            recall = metrics['recall_curve']
            pr_auc = metrics.get('pr_auc', 0)
            ax.plot(recall, precision, color=COLORS[i % len(COLORS)], lw=2,
                    label=f'{name} (AP = {pr_auc:.3f})')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curves - Model Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='lower left', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save:
        plt.savefig(os.path.join(FIGURES_DIR, '07_precision_recall_curves.png'), dpi=150)
        print(f"Saved: {FIGURES_DIR}/07_precision_recall_curves.png")
    plt.close()


def plot_score_distributions(models, X_test, y_test, save=True):
    """Plot anomaly score distributions for all models."""
    n_models = len(models)
    n_cols = 3
    n_rows = (n_models + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
    axes = axes.flatten() if n_models > 1 else [axes]

    for i, (name, model) in enumerate(models.items()):
        ax = axes[i]
        scores = model.score_samples(X_test)

        # Handle infinite values
        finite_mask = np.isfinite(scores)
        if not finite_mask.all():
            print(f"  Warning: {name} has {(~finite_mask).sum()} non-finite scores, skipping visualization")
            ax.text(0.5, 0.5, f'{name}\n(contains inf values)',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{name}', fontsize=11, fontweight='bold')
            continue

        # Separate scores by class
        normal_scores = scores[y_test == 0]
        anomaly_scores = scores[y_test == 1]

        # Plot histograms
        ax.hist(normal_scores, bins=30, alpha=0.6, color='#2ecc71',
                label=f'Normal (n={len(normal_scores)})', density=True)
        ax.hist(anomaly_scores, bins=30, alpha=0.6, color='#e74c3c',
                label=f'Anomaly (n={len(anomaly_scores)})', density=True)

        ax.set_title(f'{name}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Anomaly Score')
        ax.set_ylabel('Density')
        ax.legend(loc='upper right', fontsize=9)

    # Hide empty subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle('Anomaly Score Distributions', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save:
        plt.savefig(os.path.join(FIGURES_DIR, '08_score_distributions.png'), dpi=150)
        print(f"Saved: {FIGURES_DIR}/08_score_distributions.png")
    plt.close()


def plot_model_comparison(results, save=True):
    """Create a bar chart comparing all models on key metrics."""
    # Prepare data
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    model_names = list(results.keys())

    data = []
    for name in model_names:
        row = {'Model': name}
        for metric in metrics_to_plot:
            value = results[name].get(metric, np.nan)
            row[metric.upper().replace('_', '-')] = value if not np.isnan(value) else 0
        data.append(row)

    df = pd.DataFrame(data)

    # Plot
    fig, ax = plt.subplots(figsize=(14, 8))

    x = np.arange(len(model_names))
    width = 0.15
    multiplier = 0

    for i, metric in enumerate(['ACCURACY', 'PRECISION', 'RECALL', 'F1', 'ROC-AUC']):
        offset = width * multiplier
        bars = ax.bar(x + offset, df[metric], width, label=metric, color=COLORS[i])
        ax.bar_label(bars, fmt='%.2f', padding=2, fontsize=8, rotation=45)
        multiplier += 1

    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend(loc='upper right', ncol=5)
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save:
        plt.savefig(os.path.join(FIGURES_DIR, '09_model_comparison.png'), dpi=150)
        print(f"Saved: {FIGURES_DIR}/09_model_comparison.png")
    plt.close()

    return df


def print_summary_table(results):
    """Print a summary table of all model results."""
    print("\n" + "="*80)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*80)

    # Create DataFrame
    data = []
    for name, metrics in results.items():
        row = {
            'Model': name,
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1': metrics['f1'],
            'ROC-AUC': metrics.get('roc_auc', np.nan),
            'PR-AUC': metrics.get('pr_auc', np.nan)
        }
        data.append(row)

    df = pd.DataFrame(data)
    df = df.set_index('Model')

    # Sort by F1 score
    df = df.sort_values('F1', ascending=False)

    print("\n" + df.to_string())

    # Best model
    best_model = df['F1'].idxmax()
    best_f1 = df.loc[best_model, 'F1']

    print(f"\n{'='*80}")
    print(f"BEST MODEL: {best_model}")
    print(f"F1 Score: {best_f1:.3f}")
    print(f"{'='*80}")

    return df


def run_evaluation(models, X_test, y_test):
    """
    Run complete evaluation pipeline.

    Parameters:
    -----------
    models : dict
        Dictionary of trained models
    X_test : array
        Test features
    y_test : array
        True labels

    Returns:
    --------
    dict : Evaluation results
    """
    print("\n" + "="*60)
    print("COMPLETE EVALUATION PIPELINE")
    print("="*60)

    # Evaluate all models
    results = evaluate_all_models(models, X_test, y_test)

    # Generate all visualizations
    print("\nGenerating visualizations...")
    plot_confusion_matrices(results)
    plot_roc_curves(results)
    plot_precision_recall_curves(results)
    plot_score_distributions(models, X_test, y_test)
    comparison_df = plot_model_comparison(results)

    # Print summary
    summary_df = print_summary_table(results)

    # Save results
    summary_df.to_csv(os.path.join(FIGURES_DIR, 'model_results.csv'))
    print(f"\nResults saved to: {FIGURES_DIR}/model_results.csv")

    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
    print(f"All figures saved to: {FIGURES_DIR}/")

    return results, summary_df


if __name__ == "__main__":
    # Import from other modules using importlib for numbered files
    import importlib.util
    import sys

    def import_module(name, filepath):
        spec = importlib.util.spec_from_file_location(name, filepath)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    preprocessing = import_module("preprocessing",
                                  os.path.join(BASE_DIR, "02_preprocessing.py"))
    anomaly_models = import_module("anomaly_models",
                                   os.path.join(BASE_DIR, "03_anomaly_models.py"))

    # Load data
    print("Loading preprocessed data...")
    X_train, X_test, y_train, y_test, feature_cols = preprocessing.load_preprocessed_data()

    # Calculate contamination
    contamination = y_test.sum() / len(y_test)

    # Train models
    models = anomaly_models.train_all_models(X_train, contamination)

    # Run evaluation
    results, summary = run_evaluation(models, X_test, y_test)
