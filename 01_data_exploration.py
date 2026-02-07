"""
01_data_exploration.py
Download the lung cancer dataset and perform exploratory data analysis.
"""

import os
import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Set style for plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
FIGURES_DIR = os.path.join(BASE_DIR, 'figures')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


def download_dataset():
    """Download the lung cancer dataset from Kaggle."""
    print("Downloading dataset from Kaggle...")
    path = kagglehub.dataset_download("mysarahmadbhat/lung-cancer")
    print(f"Dataset downloaded to: {path}")
    return path


def load_data(kaggle_path):
    """Load the dataset into a pandas DataFrame."""
    # Find the CSV file in the downloaded directory
    csv_files = [f for f in os.listdir(kaggle_path) if f.endswith('.csv')]
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {kaggle_path}")

    csv_path = os.path.join(kaggle_path, csv_files[0])
    print(f"Loading data from: {csv_path}")

    df = pd.read_csv(csv_path)

    # Save a copy to our data directory
    local_path = os.path.join(DATA_DIR, 'lung_cancer.csv')
    df.to_csv(local_path, index=False)
    print(f"Data saved to: {local_path}")

    return df


def basic_info(df):
    """Display basic information about the dataset."""
    print("\n" + "="*60)
    print("DATASET OVERVIEW")
    print("="*60)

    print(f"\nShape: {df.shape[0]} samples, {df.shape[1]} features")

    print("\nColumn names:")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i}. {col}")

    print("\nData types:")
    print(df.dtypes)

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nStatistical summary:")
    print(df.describe())

    print("\nMissing values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  No missing values found!")
    else:
        print(missing[missing > 0])

    return df


def analyze_target(df):
    """Analyze the target variable distribution."""
    print("\n" + "="*60)
    print("TARGET VARIABLE ANALYSIS")
    print("="*60)

    # The target column might be named differently
    target_col = 'LUNG_CANCER' if 'LUNG_CANCER' in df.columns else df.columns[-1]

    print(f"\nTarget column: {target_col}")
    print("\nClass distribution:")
    print(df[target_col].value_counts())
    print("\nClass percentages:")
    print(df[target_col].value_counts(normalize=True) * 100)

    # Plot class distribution
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['#2ecc71', '#e74c3c']
    df[target_col].value_counts().plot(kind='bar', color=colors, edgecolor='black', ax=ax)
    ax.set_title('Lung Cancer Class Distribution', fontsize=14, fontweight='bold')
    ax.set_xlabel('Lung Cancer', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)

    # Add count labels on bars
    for i, (idx, val) in enumerate(df[target_col].value_counts().items()):
        ax.text(i, val + 2, str(val), ha='center', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '01_class_distribution.png'), dpi=150)
    plt.close()
    print(f"\nSaved: {FIGURES_DIR}/01_class_distribution.png")

    return target_col


def analyze_features(df, target_col):
    """Analyze feature distributions."""
    print("\n" + "="*60)
    print("FEATURE ANALYSIS")
    print("="*60)

    # Separate features by type
    categorical_cols = ['GENDER'] if 'GENDER' in df.columns else []
    numerical_cols = ['AGE'] if 'AGE' in df.columns else []
    binary_cols = [col for col in df.columns if col not in categorical_cols + numerical_cols + [target_col]]

    print(f"\nCategorical features: {categorical_cols}")
    print(f"Numerical features: {numerical_cols}")
    print(f"Binary features: {binary_cols}")

    # Feature value distributions
    print("\nFeature value counts:")
    for col in df.columns:
        if col != target_col:
            print(f"\n{col}:")
            print(df[col].value_counts())

    # Plot feature distributions by target
    n_features = len(df.columns) - 1
    n_cols = 4
    n_rows = (n_features + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten()

    feature_cols = [col for col in df.columns if col != target_col]

    for i, col in enumerate(feature_cols):
        ax = axes[i]

        if col in numerical_cols:
            # Box plot for numerical
            df.boxplot(column=col, by=target_col, ax=ax)
            ax.set_title(col)
        else:
            # Grouped bar chart for categorical/binary
            pd.crosstab(df[col], df[target_col]).plot(kind='bar', ax=ax,
                                                       color=['#2ecc71', '#e74c3c'])
            ax.set_title(col)
            ax.legend(title='Lung Cancer', loc='upper right')

        ax.set_xlabel('')

    # Hide empty subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle('Feature Distributions by Lung Cancer Status', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '02_feature_distributions.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {FIGURES_DIR}/02_feature_distributions.png")


def plot_correlation_heatmap(df, target_col):
    """Create a correlation heatmap."""
    print("\n" + "="*60)
    print("CORRELATION ANALYSIS")
    print("="*60)

    # Encode categorical variables for correlation
    df_encoded = df.copy()

    # Encode GENDER if present
    if 'GENDER' in df_encoded.columns:
        le = LabelEncoder()
        df_encoded['GENDER'] = le.fit_transform(df_encoded['GENDER'])

    # Encode target if it's categorical
    if df_encoded[target_col].dtype == 'object':
        le = LabelEncoder()
        df_encoded[target_col] = le.fit_transform(df_encoded[target_col])

    # Calculate correlation matrix
    corr_matrix = df_encoded.corr()

    print("\nCorrelations with target:")
    target_corr = corr_matrix[target_col].drop(target_col).sort_values(ascending=False)
    print(target_corr)

    # Plot heatmap
    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5, ax=ax,
                annot_kws={'size': 8})

    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '03_correlation_heatmap.png'), dpi=150)
    plt.close()
    print(f"\nSaved: {FIGURES_DIR}/03_correlation_heatmap.png")

    return df_encoded


def plot_pca_tsne(df_encoded, target_col):
    """Create PCA and t-SNE visualizations."""
    print("\n" + "="*60)
    print("DIMENSIONALITY REDUCTION VISUALIZATION")
    print("="*60)

    # Prepare features
    X = df_encoded.drop(columns=[target_col])
    y = df_encoded[target_col]

    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA
    print("\nPerforming PCA...")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
    print(f"Total explained variance: {sum(pca.explained_variance_ratio_):.2%}")

    # t-SNE
    print("\nPerforming t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X_scaled)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # PCA plot
    colors = ['#2ecc71' if label == 0 else '#e74c3c' for label in y]
    axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=colors, alpha=0.7, edgecolors='black', linewidths=0.5)
    axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=11)
    axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=11)
    axes[0].set_title('PCA Projection', fontsize=12, fontweight='bold')

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#2ecc71', edgecolor='black', label='No Cancer'),
                       Patch(facecolor='#e74c3c', edgecolor='black', label='Cancer')]
    axes[0].legend(handles=legend_elements, loc='upper right')

    # t-SNE plot
    axes[1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=colors, alpha=0.7, edgecolors='black', linewidths=0.5)
    axes[1].set_xlabel('t-SNE 1', fontsize=11)
    axes[1].set_ylabel('t-SNE 2', fontsize=11)
    axes[1].set_title('t-SNE Projection', fontsize=12, fontweight='bold')
    axes[1].legend(handles=legend_elements, loc='upper right')

    plt.suptitle('2D Projections of Lung Cancer Data', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '04_pca_tsne.png'), dpi=150)
    plt.close()
    print(f"\nSaved: {FIGURES_DIR}/04_pca_tsne.png")


def run_exploration():
    """Run the complete data exploration pipeline."""
    print("\n" + "="*60)
    print("LUNG CANCER DATASET - EXPLORATORY DATA ANALYSIS")
    print("="*60)

    # Download and load data
    kaggle_path = download_dataset()
    df = load_data(kaggle_path)

    # Basic info
    df = basic_info(df)

    # Target analysis
    target_col = analyze_target(df)

    # Feature analysis
    analyze_features(df, target_col)

    # Correlation heatmap
    df_encoded = plot_correlation_heatmap(df, target_col)

    # PCA and t-SNE
    plot_pca_tsne(df_encoded, target_col)

    print("\n" + "="*60)
    print("EXPLORATION COMPLETE")
    print("="*60)
    print(f"\nAll figures saved to: {FIGURES_DIR}")
    print(f"Data saved to: {DATA_DIR}/lung_cancer.csv")

    return df


if __name__ == "__main__":
    df = run_exploration()
