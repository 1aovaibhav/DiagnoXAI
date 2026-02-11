import streamlit as st
import pandas as pd
import numpy as np
import pickle
import shap
import matplotlib.pyplot as plt

# ------------------------------
# Load Models and Data
# ------------------------------

@st.cache_resource
def load_artifacts():
    with open("../models/random_forest_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("../models/label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    with open("../models/symptom_columns.pkl", "rb") as f:
        symptom_columns = pickle.load(f)

    desc_df = pd.read_csv("../data/symptom_Description.csv")
    prec_df = pd.read_csv("../data/symptom_precaution.csv")

    return model, label_encoder, symptom_columns, desc_df, prec_df


model, label_encoder, symptom_columns, desc_df, prec_df = load_artifacts()

explainer = shap.TreeExplainer(model)

# ------------------------------
# Page Config
# ------------------------------

st.set_page_config(
    page_title="DiagnoXAI - Symptom Analysis",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 DiagnoXAI")
st.markdown("### AI-Powered Symptom Analysis with Explainable Predictions")
st.markdown(
    "**Disclaimer:** This tool is for educational purposes only and is not a substitute for professional medical advice."
)

# ------------------------------
# Symptom Selection
# ------------------------------

display_name_map = {
    sym.replace("_", " ").title(): sym for sym in symptom_columns
}

selected_display = st.multiselect(
    "Select your symptoms:",
    options=sorted(display_name_map.keys())
)

selected_symptoms = [display_name_map[name] for name in selected_display]

# ------------------------------
# Prediction Section
# ------------------------------

if selected_symptoms:

    input_vector = np.zeros(len(symptom_columns))

    for symptom in selected_symptoms:
        if symptom in symptom_columns:
            index = symptom_columns.index(symptom)
            input_vector[index] = 1

    input_vector = input_vector.reshape(1, -1)

    # Prediction
    prediction_numeric = model.predict(input_vector)[0]
    disease = label_encoder.inverse_transform([prediction_numeric])[0]

    probabilities = model.predict_proba(input_vector)[0]
    confidence = probabilities[prediction_numeric]

    st.success(f"### 🩺 Predicted Disease: {disease}")
    st.markdown(f"**Confidence:** `{confidence * 100:.2f}%`")

    # ------------------------------
    # Disease Description
    # ------------------------------

    desc_row = desc_df[desc_df["Disease"] == disease]
    if not desc_row.empty:
        st.markdown("#### 📖 About this condition:")
        st.write(desc_row["Description"].values[0])

    prec_row = prec_df[prec_df["Disease"] == disease]
    if not prec_row.empty:
        st.markdown("#### 💊 Recommended Precautions:")
        for i in range(1, 5):
            col_name = f"Precaution_{i}"
            if col_name in prec_row.columns:
                val = prec_row[col_name].values[0]
                if pd.notna(val):
                    st.write(f"- {val}")

    # ------------------------------
    # Explainability Section
    # ------------------------------

    st.markdown("---")
    st.markdown("## 🧠 Why this prediction?")

    shap_values = explainer.shap_values(input_vector)
    shap_values_for_class = shap_values[0][:, prediction_numeric]

    contributions = []

    for symptom, shap_val in zip(symptom_columns, shap_values_for_class):
        if shap_val != 0:
            contributions.append((symptom, shap_val))

    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    top_contributions = contributions[:5]

    if top_contributions:

        # Convert to human-readable labels
        readable = []
        for sym, val in top_contributions:
            readable.append((sym.replace("_", " ").title(), val))

        # Human-friendly explanation
        positive = [item for item in readable if item[1] > 0]
        negative = [item for item in readable if item[1] < 0]

        if positive:
            st.markdown("### ✅ Symptoms increasing likelihood:")
            for sym, val in positive:
                impact = "Strong" if abs(val) > 0.05 else "Moderate"
                st.write(f"- {sym} ({impact} influence)")

        if negative:
            st.markdown("### ⚖️ Factors reducing likelihood:")
            for sym, val in negative:
                impact = "Strong" if abs(val) > 0.05 else "Moderate"
                st.write(f"- {sym} ({impact} influence)")

        # Bar Chart Visualization
        st.markdown("### 📊 Symptom Contribution Overview")

        features = [item[0] for item in readable]
        values = [item[1] for item in readable]

        fig, ax = plt.subplots()
        ax.barh(features, values)
        ax.set_xlabel("Impact on Prediction")
        ax.set_title("Top Symptom Contributions")
        st.pyplot(fig)
