"""
app.py
Production GUI for Lung Cancer Anomaly Detection System

A professional web-based interface built with Gradio for:
- CSV file upload and batch prediction
- Single patient assessment
- Risk visualization and reporting
- Model information display

Run: python app.py
Access: http://localhost:7860
"""

import os
import sys
import numpy as np
import pandas as pd
import gradio as gr
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
from io import BytesIO
import base64
from datetime import datetime

# Add current directory to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from pipeline import LungCancerAnomalyDetector

# Paths
MODEL_PATH = os.path.join(BASE_DIR, 'saved_models', 'lung_cancer_detector')

# Global detector instance
detector = None


def load_model():
    """Load the trained model."""
    global detector
    if os.path.exists(MODEL_PATH):
        detector = LungCancerAnomalyDetector.load(MODEL_PATH)
        return True, "Model loaded successfully!"
    else:
        return False, "No trained model found. Please run train.py first."


def create_risk_gauge(score, risk_level):
    """Create a visual risk gauge."""
    fig, ax = plt.subplots(figsize=(8, 2))

    # Define color zones
    zones = [
        (0, 0.5, '#2ecc71', 'LOW'),
        (0.5, 1.0, '#f39c12', 'MEDIUM'),
        (1.0, 1.5, '#e74c3c', 'HIGH'),
        (1.5, 3.0, '#9b59b6', 'CRITICAL')
    ]

    # Draw zones
    for start, end, color, label in zones:
        ax.barh(0, end - start, left=start, height=0.5, color=color, alpha=0.7)
        ax.text((start + end) / 2, 0, label, ha='center', va='center',
                fontsize=9, fontweight='bold', color='white')

    # Draw score marker
    marker_pos = min(score, 2.8)
    ax.plot(marker_pos, 0, 'ko', markersize=15)
    ax.plot(marker_pos, 0, 'wo', markersize=10)
    ax.annotate(f'{score:.2f}', (marker_pos, 0.4), ha='center',
                fontsize=12, fontweight='bold')

    ax.set_xlim(0, 3)
    ax.set_ylim(-0.5, 0.7)
    ax.axis('off')
    ax.set_title('Anomaly Score Risk Gauge', fontsize=12, fontweight='bold')

    plt.tight_layout()

    # Convert to base64 for HTML display
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')

    return f'<img src="data:image/png;base64,{img_base64}" style="max-width:100%;">'


def create_results_chart(results_df):
    """Create a summary chart of batch predictions."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Risk distribution pie chart
    risk_counts = results_df['Risk_Level'].value_counts()
    colors = {'LOW': '#2ecc71', 'MEDIUM': '#f39c12', 'HIGH': '#e74c3c', 'CRITICAL': '#9b59b6'}
    pie_colors = [colors.get(level, '#95a5a6') for level in risk_counts.index]

    axes[0].pie(risk_counts.values, labels=risk_counts.index, colors=pie_colors,
                autopct='%1.1f%%', startangle=90)
    axes[0].set_title('Risk Level Distribution', fontsize=12, fontweight='bold')

    # Score histogram
    axes[1].hist(results_df['Anomaly_Score'], bins=20, color='#3498db',
                 edgecolor='black', alpha=0.7)
    if detector and detector.threshold:
        axes[1].axvline(detector.threshold, color='red', linestyle='--',
                       label=f'Threshold: {detector.threshold:.2f}')
        axes[1].legend()
    axes[1].set_xlabel('Anomaly Score')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Anomaly Score Distribution', fontsize=12, fontweight='bold')

    plt.tight_layout()

    # Convert to base64
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')

    return f'<img src="data:image/png;base64,{img_base64}" style="max-width:100%;">'


def predict_csv(file):
    """Process uploaded CSV and return predictions."""
    if detector is None:
        return None, "Model not loaded. Please check if model exists.", None

    if file is None:
        return None, "Please upload a CSV file.", None

    try:
        # Read CSV
        df = pd.read_csv(file.name)

        # Make predictions
        results = detector.predict(df, return_details=True)

        # Create summary statistics
        total = len(results)
        anomalies = results['Is_Anomaly'].sum()
        risk_counts = results['Risk_Level'].value_counts().to_dict()

        summary = f"""
## Batch Prediction Results

**Total Samples:** {total}
**Potential Cancer Cases:** {anomalies} ({100*anomalies/total:.1f}%)

### Risk Level Breakdown:
- **LOW:** {risk_counts.get('LOW', 0)} patients
- **MEDIUM:** {risk_counts.get('MEDIUM', 0)} patients
- **HIGH:** {risk_counts.get('HIGH', 0)} patients
- **CRITICAL:** {risk_counts.get('CRITICAL', 0)} patients

*Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
        """

        # Create visualization
        chart_html = create_results_chart(results)

        # Format results table
        display_cols = ['Sample_ID', 'Anomaly_Score', 'Risk_Level', 'Prediction', 'Recommendation']
        display_df = results[display_cols].copy()
        display_df['Anomaly_Score'] = display_df['Anomaly_Score'].round(4)

        return display_df, summary, chart_html

    except Exception as e:
        return None, f"Error processing file: {str(e)}", None


def predict_single(gender, age, smoking, yellow_fingers, anxiety, peer_pressure,
                   chronic_disease, fatigue, allergy, wheezing, alcohol,
                   coughing, shortness_breath, swallowing_diff, chest_pain):
    """Predict for a single patient."""
    if detector is None:
        return "Model not loaded. Please check if model exists.", ""

    try:
        # Create sample dict
        sample = {
            'GENDER': 'M' if gender == 'Male' else 'F',
            'AGE': int(age),
            'SMOKING': 2 if smoking == 'Yes' else 1,
            'YELLOW_FINGERS': 2 if yellow_fingers == 'Yes' else 1,
            'ANXIETY': 2 if anxiety == 'Yes' else 1,
            'PEER_PRESSURE': 2 if peer_pressure == 'Yes' else 1,
            'CHRONIC DISEASE': 2 if chronic_disease == 'Yes' else 1,
            'FATIGUE': 2 if fatigue == 'Yes' else 1,
            'ALLERGY': 2 if allergy == 'Yes' else 1,
            'WHEEZING': 2 if wheezing == 'Yes' else 1,
            'ALCOHOL CONSUMING': 2 if alcohol == 'Yes' else 1,
            'COUGHING': 2 if coughing == 'Yes' else 1,
            'SHORTNESS OF BREATH': 2 if shortness_breath == 'Yes' else 1,
            'SWALLOWING DIFFICULTY': 2 if swallowing_diff == 'Yes' else 1,
            'CHEST PAIN': 2 if chest_pain == 'Yes' else 1
        }

        # Get prediction
        result = detector.predict_single(sample)

        # Format result
        risk_colors = {
            'LOW': '🟢', 'MEDIUM': '🟡', 'HIGH': '🔴', 'CRITICAL': '🟣'
        }

        icon = risk_colors.get(result['risk_level'], '⚪')

        result_text = f"""
## Patient Assessment Results

### Risk Assessment
{icon} **Risk Level: {result['risk_level']}**

**Prediction:** {result['prediction']}

**Anomaly Score:** {result['anomaly_score']:.4f}
*(Threshold: {result['threshold']:.4f})*

### Clinical Recommendation
{result['recommendation']}

---
*Assessment generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
*This is a screening tool only. Always consult with a healthcare professional.*
        """

        # Create gauge visualization
        gauge_html = create_risk_gauge(result['anomaly_score'], result['risk_level'])

        return result_text, gauge_html

    except Exception as e:
        return f"Error: {str(e)}", ""


def get_model_info():
    """Get model information."""
    if detector is None:
        return "Model not loaded."

    info = detector.get_model_info()

    threshold_str = f"{info['threshold']:.4f}" if info['threshold'] else 'N/A'

    info_text = f"""
## Model Information

| Property | Value |
|----------|-------|
| Version | {info['version']} |
| Trained At | {info['trained_at'] or 'N/A'} |
| Training Samples | {info['samples_trained']} |
| Device | {info['device']} |
| Threshold | {threshold_str} |
| Architecture | {info['architecture']['hidden_dims']} |
| Status | {'Ready' if info['is_fitted'] else 'Not Trained'} |

### Model Architecture
The system uses an **Autoencoder Neural Network** for anomaly detection:
- **Approach:** Semi-supervised learning
- **Training:** Only on healthy patient data
- **Detection:** High reconstruction error indicates cancer risk
- **Strength:** 99.3% recall (catches nearly all cancer cases)
    """

    return info_text


def download_template():
    """Generate a template CSV for uploads."""
    template_data = {
        'GENDER': ['M', 'F'],
        'AGE': [55, 62],
        'SMOKING': [1, 2],
        'YELLOW_FINGERS': [1, 2],
        'ANXIETY': [1, 2],
        'PEER_PRESSURE': [1, 2],
        'CHRONIC DISEASE': [1, 2],
        'FATIGUE': [1, 2],
        'ALLERGY': [1, 2],
        'WHEEZING': [1, 2],
        'ALCOHOL CONSUMING': [1, 2],
        'COUGHING': [1, 2],
        'SHORTNESS OF BREATH': [1, 2],
        'SWALLOWING DIFFICULTY': [1, 2],
        'CHEST PAIN': [1, 2]
    }
    df = pd.DataFrame(template_data)
    template_path = os.path.join(BASE_DIR, 'template.csv')
    df.to_csv(template_path, index=False)
    return template_path


# Create Gradio interface
def create_app():
    """Create the Gradio application."""

    # Load model at startup
    success, message = load_model()
    print(message)

    with gr.Blocks(title="Lung Cancer Anomaly Detection System") as app:

        gr.Markdown("""
        # 🏥 Lung Cancer Anomaly Detection System

        **Production-Ready Clinical Screening Tool**

        This system uses an advanced **Autoencoder Neural Network** to detect potential lung cancer
        cases based on patient symptoms and risk factors. The model was trained using semi-supervised
        learning on healthy patient data to identify anomalous patterns.

        ---
        """)

        with gr.Tabs():
            # Tab 1: Batch Prediction (CSV Upload)
            with gr.TabItem("📁 Batch Prediction"):
                gr.Markdown("""
                ### Upload Patient Data
                Upload a CSV file containing patient records for batch screening.
                Each row should represent one patient with the required features.
                """)

                with gr.Row():
                    with gr.Column(scale=1):
                        csv_input = gr.File(
                            label="Upload CSV File",
                            file_types=[".csv"],
                            type="filepath"
                        )
                        template_btn = gr.Button("📥 Download Template CSV", variant="secondary")
                        template_file = gr.File(label="Template", visible=False)
                        predict_btn = gr.Button("🔍 Analyze Patients", variant="primary", size="lg")

                    with gr.Column(scale=2):
                        batch_summary = gr.Markdown(label="Summary")
                        batch_chart = gr.HTML(label="Visualization")

                results_table = gr.Dataframe(
                    label="Detailed Results",
                    headers=['Sample_ID', 'Anomaly_Score', 'Risk_Level', 'Prediction', 'Recommendation'],
                    wrap=True
                )

                predict_btn.click(
                    fn=predict_csv,
                    inputs=[csv_input],
                    outputs=[results_table, batch_summary, batch_chart]
                )

                template_btn.click(
                    fn=download_template,
                    outputs=[template_file]
                )

            # Tab 2: Single Patient Assessment
            with gr.TabItem("👤 Single Patient"):
                gr.Markdown("""
                ### Individual Patient Assessment
                Enter patient information for immediate risk evaluation.
                """)

                with gr.Row():
                    with gr.Column():
                        gender = gr.Radio(["Male", "Female"], label="Gender", value="Male")
                        age = gr.Slider(20, 90, value=55, step=1, label="Age")
                        smoking = gr.Radio(["Yes", "No"], label="Smoking", value="No")
                        yellow_fingers = gr.Radio(["Yes", "No"], label="Yellow Fingers", value="No")
                        anxiety = gr.Radio(["Yes", "No"], label="Anxiety", value="No")

                    with gr.Column():
                        peer_pressure = gr.Radio(["Yes", "No"], label="Peer Pressure", value="No")
                        chronic_disease = gr.Radio(["Yes", "No"], label="Chronic Disease", value="No")
                        fatigue = gr.Radio(["Yes", "No"], label="Fatigue", value="No")
                        allergy = gr.Radio(["Yes", "No"], label="Allergy", value="No")
                        wheezing = gr.Radio(["Yes", "No"], label="Wheezing", value="No")

                    with gr.Column():
                        alcohol = gr.Radio(["Yes", "No"], label="Alcohol Consuming", value="No")
                        coughing = gr.Radio(["Yes", "No"], label="Coughing", value="No")
                        shortness_breath = gr.Radio(["Yes", "No"], label="Shortness of Breath", value="No")
                        swallowing_diff = gr.Radio(["Yes", "No"], label="Swallowing Difficulty", value="No")
                        chest_pain = gr.Radio(["Yes", "No"], label="Chest Pain", value="No")

                assess_btn = gr.Button("🩺 Assess Patient", variant="primary", size="lg")

                with gr.Row():
                    with gr.Column():
                        single_result = gr.Markdown(label="Assessment Result")
                    with gr.Column():
                        single_gauge = gr.HTML(label="Risk Gauge")

                assess_btn.click(
                    fn=predict_single,
                    inputs=[gender, age, smoking, yellow_fingers, anxiety, peer_pressure,
                           chronic_disease, fatigue, allergy, wheezing, alcohol,
                           coughing, shortness_breath, swallowing_diff, chest_pain],
                    outputs=[single_result, single_gauge]
                )

            # Tab 3: Model Info
            with gr.TabItem("ℹ️ Model Info"):
                gr.Markdown("""
                ### About the Model
                Technical information about the trained anomaly detection system.
                """)

                model_info = gr.Markdown(value=get_model_info())

                refresh_btn = gr.Button("🔄 Refresh Info", variant="secondary")
                refresh_btn.click(fn=get_model_info, outputs=[model_info])

                gr.Markdown("""
                ---
                ### Feature Descriptions

                | Feature | Description | Encoding |
                |---------|-------------|----------|
                | GENDER | Patient gender | M=Male, F=Female |
                | AGE | Patient age in years | Numeric |
                | SMOKING | Does the patient smoke? | 1=No, 2=Yes |
                | YELLOW_FINGERS | Yellowing of fingers | 1=No, 2=Yes |
                | ANXIETY | Experiences anxiety | 1=No, 2=Yes |
                | PEER_PRESSURE | Subject to peer pressure | 1=No, 2=Yes |
                | CHRONIC DISEASE | Has chronic disease | 1=No, 2=Yes |
                | FATIGUE | Experiences fatigue | 1=No, 2=Yes |
                | ALLERGY | Has allergies | 1=No, 2=Yes |
                | WHEEZING | Experiences wheezing | 1=No, 2=Yes |
                | ALCOHOL CONSUMING | Consumes alcohol | 1=No, 2=Yes |
                | COUGHING | Has coughing | 1=No, 2=Yes |
                | SHORTNESS OF BREATH | Shortness of breath | 1=No, 2=Yes |
                | SWALLOWING DIFFICULTY | Difficulty swallowing | 1=No, 2=Yes |
                | CHEST PAIN | Experiences chest pain | 1=No, 2=Yes |

                ---
                ### Disclaimer

                ⚠️ **This tool is for screening purposes only.**

                This system is designed to assist healthcare professionals in identifying
                patients who may benefit from further diagnostic testing. It is NOT a
                replacement for professional medical diagnosis.

                Always consult with qualified healthcare providers for medical decisions.
                """)

        gr.Markdown("""
        ---
        *Lung Cancer Anomaly Detection System v1.0 | Built with Gradio*
        """)

    return app


if __name__ == "__main__":
    # Check if model exists, if not prompt to train
    if not os.path.exists(MODEL_PATH):
        print("="*60)
        print("WARNING: No trained model found!")
        print("="*60)
        print(f"\nExpected model at: {MODEL_PATH}")
        print("\nTo train the model, run:")
        print("  python train.py")
        print("\nStarting app anyway (some features may not work)...")
        print("="*60 + "\n")

    # Create and launch app
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
