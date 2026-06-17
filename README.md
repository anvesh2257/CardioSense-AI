<p align="center">
  <img src="assets/logo.png" alt="CardioSense AI Logo" width="320"/>
</p>

<h1 align="center">CardioSense AI</h1>

<p align="center">
  <strong>AI-Assisted Cardiac Screening for Early Rheumatic Heart Disease Detection</strong>
</p>

<p align="center">
  <em>Listen · Analyze · Protect</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.16-orange?logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Streamlit-1.45-red?logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/License-Educational-green" alt="License"/>
  <img src="https://img.shields.io/badge/Status-Active-brightgreen" alt="Status"/>
</p>

---

## 📸 Preview

<p align="center">
  <img src="assets/app_screenshot.png" alt="CardioSense AI App Screenshot" width="900" style="border-radius: 12px;"/>
</p>

---

## 🫀 Overview

**CardioSense AI** is an end-to-end, research-grade AI pipeline for detecting **Rheumatic Heart Disease (RHD)** through automated analysis of heart sound (PCG) recordings. The system combines advanced signal processing, deep learning, and explainable AI to classify heart sounds as **Normal** or **Murmur** — making advanced cardiac diagnostics accessible to everyone.

### ✨ Key Highlights

| Feature | Description |
|---------|-------------|
| 🔬 **Unified Dataset** | Merges & cleans PhysioNet 2016 & 2022 heart sound datasets |
| 🎵 **Audio Preprocessing** | Resampling, bandpass filtering (20–400 Hz), amplitude normalization |
| 📊 **Mel Spectrograms** | 128-band Mel spectrogram feature extraction from 3-second segments |
| 🧠 **CNN-BiLSTM + Attention** | Deep learning architecture with temporal modeling and attention mechanisms |
| 🛡️ **Leakage-Free Training** | Patient-wise data split to prevent information leakage |
| 🔍 **GradCAM Explainability** | Visual attention heatmaps showing what the model focuses on |
| 📈 **SHAP Analysis** | Feature importance analysis for model interpretability |
| 🩺 **S1/S2 Segmentation** | Heart sound phase detection and visualization |
| 📄 **PDF Reports** | Downloadable clinical screening reports |
| 🌐 **Modern Web App** | Streamlit-based UI with dark clinical luxury aesthetic |

---

## 🏗️ Architecture

```
                    ┌─────────────────────────┐
                    │   PCG Audio Recording   │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │   Audio Preprocessing   │
                    │  Resample → Filter →    │
                    │     Normalize           │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │  Feature Extraction     │
                    │  3s Segments → 128-band │
                    │  Mel Spectrograms       │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │  CNN-BiLSTM + Attention │
                    │  Classification Model   │
                    └────────────┬────────────┘
                                 │
              ┌──────────────────┼──────────────────┐
              │                  │                  │
    ┌─────────▼──────┐ ┌────────▼────────┐ ┌───────▼───────┐
    │  Prediction    │ │  GradCAM        │ │  S1/S2        │
    │  Normal/Murmur │ │  Heatmap        │ │  Segmentation │
    └────────────────┘ └─────────────────┘ └───────────────┘
```

### Model Details

- **Input:** 128 × 94 Mel spectrogram (single channel)
- **Architecture:** Conv2D → BatchNorm → BiLSTM → Attention → Dense
- **Loss:** Focal Loss (γ=2, α=0.75) for class imbalance handling
- **Training:** Patient-wise split, class weighting, early stopping

---

## 📁 Project Structure

```
CardioSense-AI/
├── app/
│   └── app.py                    # Streamlit web application (2000+ lines)
├── assets/
│   ├── logo.png                  # Project logo
│   ├── rheumatic_heart_banner.png
│   ├── treatment_guide.png
│   ├── Murmur_Spectogram.png     # Example murmur spectrogram
│   └── Normal_Spectogram.png     # Example normal spectrogram
├── models/
│   └── cnn_bilstm_attention_best.keras  # Trained model (~27MB)
├── notebooks/
│   └── implementation.ipynb      # Full pipeline notebook
├── .gitignore
├── .python-version               # Python 3.10
├── packages.txt                  # System dependencies
├── requirements.txt              # Python dependencies
├── render.yaml                   # Render deployment config
├── runtime.txt                   # Runtime specification
├── PROJECT_OVERVIEW.md           # Detailed project overview
└── README.md                     # This file
```

---

## 🚀 Pipeline Overview

### Phase 1: Dataset Collection & Organization
- Merges **PhysioNet 2016** (binary classification) and **PhysioNet 2022** (multi-label) datasets
- Converts all labels to unified **Normal/Murmur** binary format
- Removes duplicates and validation-only samples
- **Output:** `unified_murmur_dataset.csv`

### Phase 2: Audio Preprocessing
- Resamples all audio to **2000 Hz**
- Applies **bandpass filter** (20–400 Hz) to isolate cardiac frequencies
- **Normalizes** amplitude to [-1, 1] range
- Removes corrupt/short (<1s) files
- **Output:** Cleaned audio files + `preprocessed_dataset.csv`

### Phase 3: Segmentation & Feature Extraction
- Splits recordings into **3-second overlapping segments**
- Converts each segment to **128-band Mel spectrogram**
- Pads/trims to fixed width of **94 frames**
- Applies z-score normalization
- **Output:** `.npy` spectrogram files + `final_training_dataset.csv`

### Phase 4: Model Training
- **Patient-wise** train/validation/test split (no data leakage)
- **Class weighting** to handle Normal/Murmur imbalance
- **Focal Loss** with γ=2.0, α=0.75
- **Early stopping** monitoring validation loss (patience=10)
- **Model checkpointing** saves best weights
- **Output:** `cnn_bilstm_attention_best.keras`

### Phase 5: Evaluation & Explainability
- **Metrics:** Accuracy, Precision, Recall, F1, AUC-ROC
- **Confusion Matrix** and **ROC Curve** visualizations
- **GradCAM** heatmaps for model attention visualization
- **S1/S2 segmentation** using Shannon energy + peak detection
- **Attention consistency** and **peak correlation** scoring

### Phase 6: Web Application
- Upload PCG audio files (`.wav`)
- Real-time prediction with confidence scores
- Interactive visualization of waveforms, spectrograms, GradCAM
- Downloadable **PDF clinical reports**

---

## 🛠️ Installation & Setup

### Prerequisites
- **Python 3.10** (recommended)
- **pip** package manager
- **libsndfile** (for audio processing)

### 1. Clone the Repository

```bash
git clone https://github.com/anvesh2257/CardioSense-AI.git
cd CardioSense-AI
```

### 2. Create Virtual Environment

```bash
python3.10 -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app/app.py
```

Then open your browser to **http://localhost:8501** 🚀

---

## 📊 Example Spectrograms

<p align="center">
  <img src="assets/Normal_Spectogram.png" alt="Normal Heart Sound Spectrogram" width="420"/>
  &nbsp;&nbsp;&nbsp;
  <img src="assets/Murmur_Spectogram.png" alt="Murmur Heart Sound Spectrogram" width="420"/>
</p>

<p align="center">
  <em>Left: Normal heart sound | Right: Heart murmur detected</em>
</p>

---

## 📦 Tech Stack

| Category | Technologies |
|----------|-------------|
| **Deep Learning** | TensorFlow 2.16, Keras |
| **Audio Processing** | Librosa 0.10, SoundFile, SoxR |
| **Data Science** | NumPy, Pandas, Scikit-learn, SciPy |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Explainability** | GradCAM, SHAP |
| **Web Framework** | Streamlit 1.45 |
| **Computer Vision** | OpenCV (headless) |
| **Reporting** | ReportLab (PDF generation) |

---

## 📚 Dataset Sources

| Dataset | Description | Link |
|---------|-------------|------|
| PhysioNet 2016 | Heart Sound Classification Challenge | [physionet.org/2016](https://physionet.org/content/challenge-2016/1.0.0/) |
| PhysioNet 2022 | Heart Murmur Detection Challenge | [physionet.org/2022](https://physionet.org/content/challenge-2022/1.0.0/) |

---

## 🌐 Deployment

The project includes a `render.yaml` for one-click deployment to [Render](https://render.com):

```yaml
services:
  - type: web
    name: cardiosense-ai
    env: python
    buildCommand: pip install -r requirements.txt
    startCommand: streamlit run app/app.py --server.port $PORT --server.address 0.0.0.0
```

---

## ⚠️ Clinical Disclaimer

> **IMPORTANT:** This tool is for **research and educational purposes only**. It is **not intended for clinical diagnosis or patient care** without validation and approval by qualified medical professionals. Always consult with healthcare providers for medical decisions.

---

## 👥 Authors

- **Anvesh** — [GitHub](https://github.com/anvesh2257)

---

## 📝 License

This project is provided as-is for educational and research purposes.

---

<p align="center">
  <strong>CardioSense AI</strong> — Making advanced cardiac diagnostics accessible to everyone 🫀
</p>
