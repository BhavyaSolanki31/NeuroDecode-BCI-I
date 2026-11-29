
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from om_implementation.inference import predict_eeg
from om_implementation.config import CLASS_NAMES


# ============================================================
# STREAMLIT PAGE
# ============================================================

st.set_page_config(
    page_title="NeuroDecode BCI System",
    page_icon="🧠",
    layout="wide"
)


# ============================================================
# CLASS LABELS
# ============================================================

CLASS_LABELS = list(CLASS_NAMES)


# ============================================================
# LOAD EEG FILE
# Supports .npy and .npz
# ============================================================

def load_eeg_file(uploaded_file):

    filename = uploaded_file.name.lower()

    try:

        if filename.endswith(".npy"):

            eeg_data = np.load(
                uploaded_file,
                allow_pickle=False
            )

            selected_key = "N/A (.npy)"

        elif filename.endswith(".npz"):

            archive = np.load(
                uploaded_file,
                allow_pickle=False
            )

            available_keys = archive.files

            st.write(
                "**Available NPZ keys:**",
                available_keys
            )

            preferred_keys = [
                "X",
                "eeg",
                "data",
                "X_test",
                "samples"
            ]

            eeg_data = None
            selected_key = None

            # Check preferred EEG keys first
            for key in preferred_keys:

                if key not in available_keys:
                    continue

                candidate = archive[key]

                if (
                    candidate.ndim in (2, 3)
                    and candidate.shape[-2:] == (64, 513)
                ):

                    eeg_data = candidate
                    selected_key = key
                    break

            # Search remaining arrays if needed
            if eeg_data is None:

                for key in available_keys:

                    candidate = archive[key]

                    if (
                        candidate.ndim in (2, 3)
                        and candidate.shape[-2:] == (64, 513)
                    ):

                        eeg_data = candidate
                        selected_key = key
                        break

            archive.close()

            if eeg_data is None:

                raise ValueError(
                    "No EEG array with shape "
                    "(64, 513) or (N, 64, 513) found."
                )

        else:

            raise ValueError(
                "Only .npy and .npz files are supported."
            )

        eeg_data = np.asarray(
            eeg_data,
            dtype=np.float32
        )

        # Convert single trial into batch format
        if eeg_data.ndim == 2:

            eeg_data = eeg_data[np.newaxis, ...]

        # Validate dimensions
        if eeg_data.ndim != 3:

            raise ValueError(
                f"Expected 3D EEG data, got {eeg_data.ndim}D."
            )

        if eeg_data.shape[1:] != (64, 513):

            raise ValueError(
                f"Invalid EEG shape: {eeg_data.shape}. "
                "Expected (N, 64, 513)."
            )

        if eeg_data.shape[0] == 0:

            raise ValueError("EEG file contains no trials.")

        if not np.isfinite(eeg_data).all():

            raise ValueError(
                "EEG data contains NaN or infinite values."
            )

        return eeg_data, selected_key

    except Exception as error:

        raise ValueError(
            f"File loading error: {type(error).__name__}: {error}"
        ) from error


# ============================================================
# NORMALIZE PREDICTION OUTPUT
# Handles probability arrays and dictionaries
# ============================================================

def get_probability_values(probabilities):

    if isinstance(probabilities, dict):

        values = []

        for class_name in CLASS_LABELS:

            if class_name in probabilities:
                values.append(probabilities[class_name])
            else:
                values.append(0.0)

        return np.asarray(values, dtype=float)

    return np.asarray(
        probabilities,
        dtype=float
    ).reshape(-1)


def normalize_prediction(prediction):

    if isinstance(prediction, dict):

        predicted_index = prediction.get(
            "predicted_index"
        )

        predicted_class = prediction.get(
            "predicted_class"
        )

        probabilities = prediction.get(
            "probabilities",
            prediction.get("class_probabilities", [])
        )

        confidence = prediction.get("confidence")

        probabilities = get_probability_values(
            probabilities
        )

        if probabilities.size != len(CLASS_LABELS):

            raise ValueError(
                "Prediction does not contain four class probabilities."
            )

        if predicted_index is None:
            predicted_index = int(np.argmax(probabilities))

        predicted_index = int(predicted_index)

        if not 0 <= predicted_index < len(CLASS_LABELS):

            raise ValueError(
                f"Invalid predicted class index: {predicted_index}"
            )

        if predicted_class is None:
            predicted_class = CLASS_LABELS[predicted_index]

        if confidence is None:
            confidence = float(probabilities[predicted_index])

        return {
            "predicted_index": predicted_index,
            "predicted_class": str(predicted_class),
            "confidence": float(confidence),
            "probabilities": probabilities
        }

    raise TypeError(
        "Unsupported prediction output. "
        f"Received: {type(prediction).__name__}"
    )


# ============================================================
# RUN CLASSIFICATION
# ============================================================

def run_classification(eeg_data):

    predictions = predict_eeg(eeg_data)

    # Single prediction dictionary
    if isinstance(predictions, dict):

        # A single trial may return one prediction dictionary
        if "predicted_class" in predictions:

            if len(eeg_data) != 1:

                raise ValueError(
                    "Model returned one prediction for multiple trials."
                )

            predictions = [predictions]

        else:

            raise ValueError(
                "Prediction dictionary is missing predicted_class."
            )

    # Convert output to a list
    if not isinstance(predictions, (list, tuple)):

        raise TypeError(
            "Unexpected inference output type: "
            f"{type(predictions).__name__}"
        )

    if len(predictions) != len(eeg_data):

        raise ValueError(
            f"Received {len(predictions)} predictions "
            f"for {len(eeg_data)} EEG trials."
        )

    normalized_predictions = []

    for prediction in predictions:

        normalized_predictions.append(
            normalize_prediction(prediction)
        )

    return normalized_predictions


# ============================================================
# CREATE RESULTS TABLE
# ============================================================

def create_results_dataframe(predictions):

    records = []

    for trial_index, prediction in enumerate(predictions):

        probabilities = prediction["probabilities"]

        record = {
            "Trial": trial_index + 1,
            "Predicted Class": prediction["predicted_class"],
            "Predicted Index": prediction["predicted_index"],
            "Confidence (%)": round(
                prediction["confidence"] * 100,
                2
            )
        }

        for index, class_name in enumerate(CLASS_LABELS):

            record[f"{class_name} (%)"] = round(
                float(probabilities[index]) * 100,
                2
            )

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("System Information")

st.sidebar.write("**Model:** ShallowConvNet V2B")
st.sidebar.write("**Classes:** 4")
st.sidebar.write("**Input Channels:** 64")
st.sidebar.write("**Input Samples:** 513")

st.sidebar.divider()

st.sidebar.subheader("Classification Classes")

for class_name in CLASS_LABELS:
    st.sidebar.write(f"• {class_name}")


# ============================================================
# MAIN INTERFACE
# ============================================================

st.title("NeuroDecode BCI System")

st.subheader(
    "EEG-Based Motor Imagery Classification"
)

st.write(
    "Upload EEG signals in NumPy format and classify "
    "motor imagery trials into four categories."
)

st.divider()

# Model input information
col1, col2, col3 = st.columns(3)

col1.metric("EEG Channels", "64")
col2.metric("Samples per Trial", "513")
col3.metric("Output Classes", "4")

st.divider()


# ============================================================
# FILE UPLOADER
# ============================================================

st.header("Upload EEG Data")

uploaded_file = st.file_uploader(
    "Choose EEG File (.npy or .npz)",
    type=["npy", "npz"]
)


# ============================================================
# PROCESS UPLOADED FILE
# ============================================================

if uploaded_file is not None:

    try:

        eeg_data, selected_key = load_eeg_file(
            uploaded_file
        )

        st.success("EEG data loaded successfully.")

        st.info(
            f"Selected EEG array: {selected_key}"
        )

        st.write(
            f"**EEG Input Shape:** `{eeg_data.shape}`"
        )

        st.write(
            f"**Total Trials:** {len(eeg_data)}"
        )

        # Save uploaded data in session
        st.session_state["eeg_data"] = eeg_data

        # ----------------------------------------------------
        # CLASSIFICATION BUTTON
        # ----------------------------------------------------

        if st.button(
            "Run EEG Classification",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Generating EEG predictions..."
                ):

                    predictions = run_classification(
                        st.session_state["eeg_data"]
                    )

                    results_df = create_results_dataframe(
                        predictions
                    )

                    st.session_state["eeg_results"] = results_df

                st.success(
                    "Classification completed successfully!"
                )

            except Exception as error:

                st.error(
                    "Classification failed: "
                    f"{type(error).__name__}: {error}"
                )

                with st.expander("View detailed error"):

                    st.code(
                        traceback.format_exc()
                    )

    except Exception as error:

        st.error(str(error))


# ============================================================
# DISPLAY CLASSIFICATION RESULTS
# ============================================================

if "eeg_results" in st.session_state:

    results_df = st.session_state["eeg_results"]

    st.divider()

    st.header("Classification Results")

    # Summary values
    total_trials = len(results_df)

    average_confidence = results_df[
        "Confidence (%)"
    ].mean()

    class_counts = results_df[
        "Predicted Class"
    ].value_counts()

    most_common_class = class_counts.idxmax()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Trials",
        total_trials
    )

    col2.metric(
        "Average Confidence",
        f"{average_confidence:.2f}%"
    )

    col3.metric(
        "Most Predicted Class",
        most_common_class
    )

    # Trial-wise table
    st.subheader("Trial-wise Predictions")

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )

    # Class distribution
    st.subheader("Predicted Class Distribution")

    distribution = (
        results_df["Predicted Class"]
        .value_counts()
        .reindex(CLASS_LABELS, fill_value=0)
    )

    st.bar_chart(distribution)

    # Probability distribution
    st.subheader("Class Probability Distribution")

    probability_columns = [
        f"{name} (%)"
        for name in CLASS_LABELS
    ]

    st.bar_chart(
        results_df[probability_columns].head(30)
    )

    # CSV download
    csv_data = results_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Prediction Results (CSV)",
        data=csv_data,
        file_name="neurodecode_predictions.csv",
        mime="text/csv",
        use_container_width=True
    )

    if st.button("Clear Results"):

        st.session_state.pop("eeg_results", None)
        st.session_state.pop("eeg_data", None)

        st.rerun()


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "NeuroDecode BCI | EEG-Based Motor Imagery Classification"
)
