# NeuroDecode-BCI-I
### EEG-Based Brain-Computer Interface for Motor Imagery Classification

## Overview

NeuroDecode-BCI-I is an EEG-based Brain-Computer Interface (BCI) project that uses signal processing, machine learning and deep learning to classify motor imagery activities.

The system focuses on recognizing four motor imagery classes from EEG signals:

- Left Hand
- Right Hand
- Both Hands
- Both Feet

The project combines EEG dataset preparation, model experimentation, deep learning inference, backend API development and an interactive web-based dashboard.

## Key Features

- EEG data inspection and preprocessing.
- Comparison of multiple machine learning and deep learning architectures.
- ShallowConvNet V2B model implementation.
- EEG classification and inference pipeline.
- FastAPI backend for model information and training results.
- React-based frontend dashboard.
- Training and validation performance visualizations.
- Methodology and project information pages.

## Project Architecture

The project is organized into three main components:

### 1. EEG Research and Data Preparation

This component focuses on understanding and preparing the EEG dataset for model development.

**Dataset:** BCI Competition IV 2a

Preprocessing operations include:

- EEG signal loading and inspection.
- Band-pass filtering in the 1–40 Hz frequency range.
- Resampling to 128 Hz.
- Extraction of four-second EEG trials.
- Preparation of model input data.
- Dataset splitting and preprocessing experiments.

Experimental models include:

- CSP + LDA
- SVM
- CNN
- FBCSP
- EEGNet
- ShallowConvNet
- CNN-GRU

### 2. Machine Learning Implementation

The selected implementation uses ShallowConvNet V2B.

**Model configuration**

| Parameter | Value |
|---|---|
| Architecture | ShallowConvNet V2B |
| Input shape | 64 × 513 |
| Output classes | 4 |
| Framework | TensorFlow / Keras |

**Class mapping**

| Index | Class |
|---|---|
| 0 | left_hand |
| 1 | right_hand |
| 2 | both_hands |
| 3 | both_feet |

The implementation includes data loading, preprocessing, normalization, model evaluation, inference and result visualization.

### 3. Backend and Frontend Integration

**Backend — FastAPI**

The backend provides API endpoints for:

- Application health information.
- Model information.
- Evaluation results.
- Training history.

**Frontend — React + Vite**

The frontend provides five main sections:

- Overview
- Training Results
- Methodology
- Prediction Demo
- About Project

The dashboard presents model information, performance visualizations, the EEG classification workflow and project details.

The Prediction Demo is currently an interface placeholder; live prediction integration is not yet represented as a completed feature.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, JavaScript |
| EEG Processing | MNE, NumPy, SciPy |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite |
| Visualization | Matplotlib, Recharts |
| Testing | Pytest |
| Development | VS Code, Git, GitHub |

## Repository Structure

```text
NeuroDecode-BCI-I/
│
├── backend/
│   └── app/
│       ├── api/
│       ├── core/
│       ├── schemas/
│       ├── services/
│       └── main.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── assets/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── index.css
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
│
├── models/
│   └── om/
│       ├── model_config.json
│       └── normalization_stats.json
│
├── results/
│   └── om/
│
├── src/
│   └── om_implementation/
│
├── tests/
│   └── test_inference.py
│
├── requirements.txt
├── README.md
└── LICENSE
```

*Note: Dataset files, model checkpoints and generated reports may be excluded from the Git repository.*

## Installation and Setup

### Prerequisites

- Python 3.10
- Node.js and npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/BhavyaSolanki31/NeuroDecode-BCI-I.git
cd NeuroDecode-BCI-I
```

### 2. Set up the Python environment

```bash
python -m venv venv
```

Activate on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Start the FastAPI backend

From the project root:

```bash
python -m uvicorn backend.app.main:app --reload
```

Backend:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

### 4. Start the React frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend:

`http://localhost:5173`

## Testing

Run the inference test suite from the project root:

```bash
python -m pytest tests/test_inference.py -v
```

The existing inference test suite covers:

1. Valid single-trial input.
2. Valid batch input.
3. Invalid input dimensions.
4. NaN input validation.
5. Empty input validation.
6. Prediction output format.

Previously recorded test result: **6 passed**. Re-run the tests to verify the current environment.

## Model Artifacts and Results

Model configurations and normalization parameters are maintained under:

```text
models/om/
```

Training and evaluation outputs are maintained under:

```text
results/om/
```

These include training history, inference metrics, classification reports and prediction outputs.

Numerical performance results should be interpreted alongside their corresponding evaluation split and experiment configuration.

## Development Workflow

1. EEG dataset research and inspection.
2. Signal preprocessing and dataset preparation.
3. Model experimentation and comparison.
4. Selected model implementation.
5. Backend API development.
6. Frontend dashboard development.
7. Backend and frontend integration.
8. Testing and evaluation.

## Future Scope

- Integrate live EEG prediction with the frontend.
- Add real-time EEG signal visualization.
- Improve model generalization across participants.
- Expand model comparison and evaluation.
- Explore real-time Brain-Computer Interface applications.

## Team Contributions

The project is developed collaboratively, with responsibilities divided across research, machine learning implementation, backend development and frontend integration.

**Research and Dataset Preparation — Nandini**
- EEG dataset research and inspection.
- Signal preprocessing and dataset preparation.
- Model experimentation and evaluation.

**Machine Learning Implementation — Om**
- ShallowConvNet V2B implementation.
- Model training, evaluation and inference.
- Model configuration and artifact management.

**Backend Development — Pernay**
- FastAPI backend development.
- API integration and application services.

**Frontend Development and Integration — Bhavya**
- React-based dashboard development.
- Training results and methodology visualization.
- Frontend and backend integration.
- Application interface design and testing.

## Conclusion

NeuroDecode-BCI-I brings together EEG signal processing, deep learning and web application development to build a modular motor imagery classification system.

The project establishes a foundation for further development of accessible, interactive and intelligent Brain-Computer Interface applications.
