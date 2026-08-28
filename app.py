import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json
import os

# ─────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# ─────────────────────────────────────────────
#  Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
    <style>
        .main { background-color: #f9f9f9; }
        .title {
            font-size: 2.2rem;
            font-weight: 700;
            color: #c0392b;
            text-align: center;
            margin-bottom: 0rem;
        }
        .subtitle {
            font-size: 1rem;
            color: #555;
            text-align: center;
            margin-bottom: 2rem;
        }
        .result-box {
            padding: 1.5rem;
            border-radius: 12px;
            text-align: center;
            font-size: 1.4rem;
            font-weight: 700;
            margin-top: 1.5rem;
        }
        .presence {
            background-color: #fdecea;
            color: #c0392b;
            border: 2px solid #c0392b;
        }
        .absence {
            background-color: #eafaf1;
            color: #1e8449;
            border: 2px solid #1e8449;
        }
        .info-card {
            background-color: #fff;
            border-radius: 10px;
            padding: 1rem 1.5rem;
            box-shadow: 0 1px 4px rgba(0,0,0,0.08);
            margin-bottom: 1rem;
        }
        .stSlider label { font-weight: 600; }
    </style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Header
# ─────────────────────────────────────────────
st.markdown('<div class="title">❤️ Heart Disease Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Enter patient clinical details below to predict the likelihood of heart disease.</div>', unsafe_allow_html=True)
st.markdown("---")

# ─────────────────────────────────────────────
#  Load model, scaler, encoder, features
# ─────────────────────────────────────────────
MODEL_DIR = "saved_model"

@st.cache_resource
def load_artifacts():
    model   = joblib.load(os.path.join(MODEL_DIR, "heart_disease_model.pkl"))
    scaler  = joblib.load(os.path.join(MODEL_DIR, "heart_disease_scaler.pkl"))
    le      = joblib.load(os.path.join(MODEL_DIR, "heart_disease_label_encoder.pkl"))
    with open(os.path.join(MODEL_DIR, "feature_names.json")) as f:
        features = json.load(f)
    return model, scaler, le, features

try:
    model, scaler, le, feature_names = load_artifacts()
    st.success("✅ Model loaded successfully!", icon="✅")
except Exception as e:
    st.error(f"❌ Could not load model files. Make sure the `saved_model/` folder is in the same directory as app.py.\n\nError: {e}")
    st.stop()

# ─────────────────────────────────────────────
#  Input Form
# ─────────────────────────────────────────────
st.subheader("🩺 Patient Information")

col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    age = st.slider("Age", min_value=20, max_value=80, value=50, step=1)
    sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Female (0)" if x == 0 else "Male (1)")
    chest_pain = st.selectbox(
        "Chest Pain Type",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "1 — Typical Angina",
            2: "2 — Atypical Angina",
            3: "3 — Non-Anginal Pain",
            4: "4 — Asymptomatic"
        }[x]
    )
    bp = st.slider("Resting Blood Pressure (BP)", min_value=80, max_value=200, value=120, step=1)
    cholesterol = st.slider("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200, step=1)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="info-card">', unsafe_allow_html=True)
    ekg = st.selectbox(
        "Resting EKG Results",
        options=[0, 1, 2],
        format_func=lambda x: {
            0: "0 — Normal",
            1: "1 — ST-T Wave Abnormality",
            2: "2 — Left Ventricular Hypertrophy"
        }[x]
    )
    max_hr = st.slider("Maximum Heart Rate (Max HR)", min_value=60, max_value=220, value=150, step=1)
    exercise_angina = st.selectbox("Exercise Induced Angina", options=[0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)")
    st_depression = st.slider("ST Depression", min_value=0.0, max_value=6.0, value=1.0, step=0.1)
    slope_st = st.selectbox(
        "Slope of Peak Exercise ST Segment",
        options=[1, 2, 3],
        format_func=lambda x: {
            1: "1 — Upsloping",
            2: "2 — Flat",
            3: "3 — Downsloping"
        }[x]
    )
    vessels_fluro = st.selectbox("Number of Major Vessels (Fluoroscopy)", options=[0, 1, 2, 3])
    thallium = st.selectbox(
        "Thallium Stress Test Result",
        options=[3, 6, 7],
        format_func=lambda x: {
            3: "3 — Normal",
            6: "6 — Fixed Defect",
            7: "7 — Reversible Defect"
        }[x]
    )
    st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Predict Button
# ─────────────────────────────────────────────
st.markdown("---")

if st.button("🔍 Predict Heart Disease", use_container_width=True):

    # Build input dataframe matching feature order
    input_data = pd.DataFrame([{
        'Age'                    : age,
        'Sex'                    : sex,
        'Chest pain type'        : chest_pain,
        'BP'                     : bp,
        'Cholesterol'            : cholesterol,
        'FBS over 120'           : fbs,
        'EKG results'            : ekg,
        'Max HR'                 : max_hr,
        'Exercise angina'        : exercise_angina,
        'ST depression'          : st_depression,
        'Slope of ST'            : slope_st,
        'Number of vessels fluro': vessels_fluro,
        'Thallium'               : thallium
    }])

    # Scale and predict
    input_scaled  = scaler.transform(input_data[feature_names])
    pred_encoded  = model.predict(input_scaled)[0]
    pred_label    = le.inverse_transform([pred_encoded])[0]
    pred_prob     = model.predict_proba(input_scaled)[0]

    absence_prob  = round(pred_prob[0] * 100, 2)
    presence_prob = round(pred_prob[1] * 100, 2)

    # ── Result display
    if pred_label == "Presence":
        st.markdown(f"""
            <div class="result-box presence">
                ⚠️ Heart Disease: <b>PRESENCE</b><br>
                <span style="font-size:1rem; font-weight:400;">
                    Probability of Heart Disease: <b>{presence_prob}%</b>
                </span>
            </div>
        """, unsafe_allow_html=True)
        st.warning("⚕️ This patient shows signs of heart disease. Please consult a cardiologist immediately.")
    else:
        st.markdown(f"""
            <div class="result-box absence">
                ✅ Heart Disease: <b>ABSENCE</b><br>
                <span style="font-size:1rem; font-weight:400;">
                    Probability of No Heart Disease: <b>{absence_prob}%</b>
                </span>
            </div>
        """, unsafe_allow_html=True)
        st.success("✅ This patient does not appear to have heart disease. Maintain a healthy lifestyle!")

    # ── Probability bar chart
    st.markdown("### 📊 Prediction Probability")
    prob_df = pd.DataFrame({
        "Outcome"     : ["Absence (No Disease)", "Presence (Disease)"],
        "Probability" : [absence_prob, presence_prob]
    })
    st.bar_chart(prob_df.set_index("Outcome"), color=["#e74c3c"])

    # ── Patient summary table
    st.markdown("### 📋 Patient Input Summary")
    summary = pd.DataFrame({
        "Feature" : feature_names,
        "Value"   : [age, sex, chest_pain, bp, cholesterol, fbs,
                     ekg, max_hr, exercise_angina, st_depression,
                     slope_st, vessels_fluro, thallium]
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────
#  Footer
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#aaa; font-size:0.85rem;'>"
    "❤️ Heart Disease Prediction System &nbsp;|&nbsp; Built with Streamlit &nbsp;|&nbsp; ML Model: Random Forest / XGBoost / Gradient Boosting"
    "</p>",
    unsafe_allow_html=True
)
