import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------------
# Page config
# -----------------------------------
st.set_page_config(
    page_title="Job Acceptance Prediction Dashboard",
    page_icon="💼",
    layout="wide"
)

st.markdown("""
<style>

/* ================= GLOBAL BACKGROUND ================= */
.stApp {
    background: radial-gradient(circle at top left, #0f0f0f, #050505 60%);
    color: #f5f5f5;
    font-family: "Inter", "Segoe UI", sans-serif;
}

/* ================= TITLES ================= */
h1 {
    font-size: 3rem !important;
    font-weight: 800 !important;
    background: linear-gradient(90deg, #ff2e2e, #ffcc00);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

h2, h3 {
    color: #ffcc00 !important;
    letter-spacing: 0.5px;
}

/* ================= SECTION HEADERS ================= */
div[data-testid="stMarkdownContainer"] h2 {
    border-left: 5px solid #ff2e2e;
    padding-left: 12px;
}

/* ================= KPI CARDS ================= */
div[data-testid="metric-container"] {
    background: linear-gradient(145deg, #0d0d0d, #1a1a1a);
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 0 18px rgba(255, 46, 46, 0.25);
    border: 1px solid rgba(255, 204, 0, 0.15);
}

/* ================= INPUT LABELS (THIS FIXES YOUR ISSUE) ================= */
label, 
div[data-testid="stWidgetLabel"] label {
    color: #ffcc00 !important;   /* YELLOW LABEL */
    font-weight: 600 !important;
    font-size: 14px !important;
}

/* ================= INPUT BOXES ================= */
input, textarea, select {
    background-color: #0f0f0f !important;
    color: #ffffff !important;
    border: 1px solid #ff2e2e !important;
    border-radius: 10px !important;
}

input:focus, textarea:focus, select:focus {
    border: 1px solid #ffcc00 !important;
    box-shadow: 0 0 10px rgba(255,204,0,0.6) !important;
}

/* ================= DROPDOWN TEXT ================= */
div[data-baseweb="select"] span {
    color: #ffffff !important;
}

/* ================= SLIDERS ================= */
div[data-testid="stSlider"] > div {
    color: #ffcc00 !important;
}

/* ================= BUTTON ================= */
.stButton > button {
    background: linear-gradient(90deg, #ff2e2e, #ffcc00);
    color: black !important;
    border-radius: 14px;
    font-weight: 700;
    height: 3em;
    width: 100%;
    border: none;
    box-shadow: 0 0 20px rgba(255, 204, 0, 0.5);
}

.stButton > button:hover {
    transform: scale(1.03);
    box-shadow: 0 0 28px rgba(255, 46, 46, 0.9);
}

/* ================= SUCCESS / RESULT BOX ================= */
div[data-testid="stAlert"] {
    background: linear-gradient(135deg, #0f0f0f, #1c1c1c);
    border-left: 6px solid #ffcc00;
    color: white;
    border-radius: 12px;
}

/* ================= SCROLL BAR ================= */
::-webkit-scrollbar {
    width: 8px;
}
::-webkit-scrollbar-thumb {
    background: linear-gradient(#ff2e2e, #ffcc00);
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# Paths (SAFE)
# -----------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "job_acceptance_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "feature_engineered_job_data.csv")

# -----------------------------------
# Loaders (CORRECT & STABLE)
# -----------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

model = load_model()
df = load_data()

# -----------------------------------
# Title
# -----------------------------------
st.markdown("<h1 style='text-align:center;'>💼 Job Acceptance Prediction Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:gray;'>AI-powered candidate placement analytics & prediction system</p>", unsafe_allow_html=True)
st.divider()

# -----------------------------------
# KPI CALCULATIONS
# -----------------------------------
total = len(df)

placed = (df["status"].astype(str).str.lower() == "placed").sum()
not_placed = (df["status"].astype(str).str.lower() == "not placed").sum()

placement_rate = round((placed / total) * 100, 2)

avg_interview = round(df["interview_avg"].mean(), 2)
avg_skill_match = round(df["skills_match_percentage"].mean(), 2)

high_risk = round((df["placement_probability_score"] < 40).sum() / total * 100, 2)
# -----------------------------------
# KPI CARDS
# -----------------------------------
st.subheader("📊 Key Performance Indicators")

c1, c2, c3, c4, c5, c6 = st.columns(6)

c1.metric("👥 Total Candidates", total)
c2.metric("✅ Placed", placed)
c3.metric("❌ Not Placed", not_placed)
c4.metric("📈 Placement Rate", f"{placement_rate}%")
c5.metric("🎤 Avg Interview", avg_interview)
c6.metric("⚠ High Risk %", f"{high_risk}%")

st.divider()

# -----------------------------------
# EDA SECTION
# -----------------------------------
st.subheader("📊 Exploratory Data Analysis")

col1, col2 = st.columns(2)

# Age vs Placement
fig1 = px.histogram(
    df, x="age_years", color="status",
    barmode="overlay",
    nbins=30,
    title="Age Distribution vs Placement",
    color_discrete_map={1: "#00C853", 0: "#FF1744"},
    template="plotly_dark"
)
col1.plotly_chart(fig1, use_container_width=True)

# Technical score vs placement
fig2 = px.box(
    df, x="status", y="technical_score",
    color="status",
    title="Technical Score vs Placement",
    color_discrete_map={1: "#2979FF", 0: "#FF6D00"},
    template="plotly_dark"
)
col2.plotly_chart(fig2, use_container_width=True)

# -----------------------------------
# Skill match vs probability
# -----------------------------------
fig3 = px.scatter(
    df.sample(2000, random_state=42),
    x="skills_match_percentage",
    y="placement_probability_score",
    color="status",
    size="technical_score",
    title="Skills Match vs Placement Probability",
    color_discrete_map={1: "#00E676", 0: "#FF5252"},
    template="plotly_dark"
)
st.plotly_chart(fig3, use_container_width=True)

# -----------------------------------
# CORRELATION HEATMAP (FIXED)
# -----------------------------------
st.subheader("🔥 Feature Relationship Heatmap")

num_df = df.select_dtypes(include=np.number)
corr = num_df.corr()

fig4 = px.imshow(
    corr,
    text_auto=False,
    aspect="auto",
    color_continuous_scale="RdBu_r",
    title="Correlation Heatmap (Numerical Features)"
)

st.plotly_chart(fig4, use_container_width=True)

st.divider()

# -----------------------------------
# PREDICTION SECTION (MODEL NOT TOUCHED)
# -----------------------------------
st.subheader("🤖 Live Candidate Placement Prediction")

input_df = df.drop(columns=["status"]).sample(1).copy()

for col in input_df.columns:
    if input_df[col].dtype == "object":
        input_df[col] = st.selectbox(col, sorted(df[col].unique()))
    else:
        input_df[col] = st.number_input(col, float(df[col].min()), float(df[col].max()), float(input_df[col].iloc[0]))

if st.button("🚀 Predict Placement"):
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df).max()

    if pred == 1:
        st.success("✅ Prediction: PLACED")
    else:
        st.error("❌ Prediction: NOT PLACED")

    st.info(f"📊 Probability: {round(prob*100,2)}%")

# -----------------------------------
# FOOTER
# -----------------------------------
st.markdown("---")
st.markdown("<center>🔥 Designed to be unique • Colorful • Professional • AI-powered</center>", unsafe_allow_html=True)