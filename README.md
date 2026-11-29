# NeuroDecode BCI – EEG-Based Motor Imagery Classification

## 1. Project Overview

NeuroDecode BCI is an EEG-based Brain-Computer Interface project designed to classify motor imagery activities using machine learning and deep learning techniques.

The project is based on EEG signals and focuses on recognizing four motor imagery classes:

- Left Hand
- Right Hand
- Both Hands
- Both Feet

The work is divided into two major parts: research and EEG data preparation, followed by model implementation and inference.

## 2. Team Contributions

### Part 1 – Nandini: Research, Dataset Preparation and Experiments

Responsibilities:

- Studying the EEG dataset and understanding its structure.
- Inspecting and auditing EEG recordings.
- Preparing EEG signals for model training.
- Applying filtering and preprocessing techniques.
- Creating subject-wise training, validation and testing splits.
- Comparing different preprocessing approaches.
- Implementing and evaluating baseline and deep learning models.
- Recording experimental results and identifying suitable model configurations.

#### Dataset and Preprocessing

The project uses the BCI Competition IV 2a EEG dataset.

The preprocessing pipeline includes:

- EEG signal loading and inspection.
- Filtering EEG signals in the 1–40 Hz frequency range.
- Resampling signals to 128 Hz.
- Extracting four-second EEG trials.
- Preparing 64-channel input data.
- Organizing the processed dataset for model development.

#### Dataset Splitting

A subject-wise split is used to separate participants into training, validation and testing groups.

| Dataset | Subjects |
|---|---:|
| Training | 76 |
| Validation | 16 |
| Testing | 17 |
| Total | 109 |

The test participants are kept separate from model training and validation.

#### Experimental Models

The research and experimentation phase includes:

- CSP + LDA
- SVM
- CNN
- FBCSP
- EEGNet
- ShallowConvNet
- CNN-GRU

The experiments compare model performance under different preprocessing and training configurations.

### Part 2 – Om: Machine Learning Implementation

Responsibilities:

- Organizing the model implementation into reusable Python modules.
- Implementing the selected ShallowConvNet V2B architecture.
- Loading the prepared EEG dataset.
- Applying saved normalization parameters.
- Creating model evaluation and inference functions.
- Saving model artifacts and configuration files.
- Developing a Streamlit interface for EEG prediction.
- Writing tests for inference and input validation.

#### Selected Model

- Model: ShallowConvNet V2B
- Input shape: 64 channels × 513 samples
- Output classes: 4
- Framework: TensorFlow / Keras

#### Class Mapping

| Index | Class |
|---|---|
| 0 | left_hand |
| 1 | right_hand |
| 2 | both_hands |
| 3 | both_feet |

## 3. Project Structure

```text
NeuroDecode-BCI-I/
│
├── data/
├── models/
│   └── om/
├── reports/
│   └── om/
├── results/
│   └── om/
│
├── src/
│   ├── om_implementation/
│   │   ├── app.py
│   │   ├── classwise_analysis.py
│   │   ├── config.py
│   │   ├── data_loader.py
│   │   ├── evaluate.py
│   │   ├── inference.py
│   │   ├── model.py
│   │   ├── preprocessing.py
│   │   ├── train.py
│   │   └── visualize_results.py
│   │
│   └── [numbered research and preprocessing scripts]
│
├── tests/
│   └── test_inference.py
│
├── requirements.txt
├── README.md
└── LICENSE
```

## 4. Environment Setup

Create and activate a Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install project dependencies:

```bash
pip install -r requirements.txt
```

## 5. Running the Streamlit Application

From the project root directory:

```bash
PYTHONPATH=src streamlit run src/om_implementation/app.py
```

The application accepts preprocessed EEG data in `.npy` and `.npz` formats.

Expected input shapes:

- Single trial: `(64, 513)`
- Multiple trials: `(N, 64, 513)`

The application displays predicted classes, confidence scores and class probabilities.

## 6. Running Inference Tests

Execute:

```bash
PYTHONPATH=src python -m pytest tests/test_inference.py -v
```

The current inference test suite contains six tests covering:

1. Valid single-trial input.
2. Valid batch input.
3. Invalid input dimensions.
4. NaN input validation.
5. Empty input validation.
6. Prediction output format.

**Latest test result: 6 passed.**

## 7. Model Artifacts and Results

Model artifacts and related configuration files are stored in:

```text
models/om/
```

The folder contains:

- `om_shallowconvnet_best.keras`
- `om_final_model.keras`
- `model_config.json`
- `normalization_stats.json`

Evaluation outputs and training history are maintained in:

```text
results/om/
```

## 8. Integration Workflow

The project follows this workflow:

1. EEG dataset research and preparation.
2. Signal preprocessing and dataset splitting.
3. Model development and experimentation.
4. Model implementation and inference.
5. Backend integration.
6. Frontend integration.
7. End-to-end system testing.

## 9. Conclusion

NeuroDecode BCI combines EEG signal processing, machine learning and deep learning for motor imagery classification.

The research phase prepares and evaluates EEG data, while the implementation phase provides reusable model inference, evaluation utilities and an interactive application.

The modular structure supports further development and integration with the backend and frontend components.