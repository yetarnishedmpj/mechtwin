import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path

st.set_page_config(page_title="Digital Twin - Rotating System Dashboard", layout="wide")

st.title("Digital Twin - Rotating System Dashboard")

# Paths for data and models
data_path = Path("outputs/simulated_rotating_system_data.csv")
model_path = Path("ml/saved_models/anomaly_detector.joblib")

if not data_path.exists():
    st.warning("No data found! Please run `python main.py` first to generate simulation data.")
else:
    df = pd.read_csv(data_path)
    
    # Metadata info
    fault_type = df["fault_type"].iloc[0]
    severity = df["fault_severity"].iloc[0]
    
    st.sidebar.header("Simulation Info")
    st.sidebar.write(f"**Fault Type:** {fault_type}")
    st.sidebar.write(f"**Severity:** {severity}")

    # ML Model Section
    if model_path.exists():
        model = joblib.load(model_path)
        features = ["rpm", "load", "temperature_c", "vibration_g"]
        X = df[features]
        
        # Predict anomalies (1 = normal, -1 = anomaly)
        df["anomaly"] = model.predict(X)
        df["anomaly"] = df["anomaly"].map({1: "Normal", -1: "Anomaly"})
        
        # Calculate health score (distance from decision boundary)
        scores = model.decision_function(X)
        df["health_score"] = (scores - scores.min()) / (scores.max() - scores.min()) * 100
        
        st.sidebar.success("Model Loaded Successfully!")
    else:
        st.sidebar.warning("No trained model found! Run `python train_model.py` to train the anomaly detector.")

    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Mean RPM", f"{df['rpm'].mean():.1f}")
    with col2:
        st.metric("Avg Temp (°C)", f"{df['temperature_c'].mean():.1f}")
    with col3:
        st.metric("Max Vibration (g)", f"{df['vibration_g'].max():.2f}")
    with col4:
        if "health_score" in df.columns:
            st.metric("Current Health Score", f"{df['health_score'].iloc[-1]:.1f}%")
        else:
            st.metric("Mean Load", f"{df['load'].mean():.2f}")

    # Plots
    st.subheader("Sensor Time Series")
    
    metrics = ["rpm", "temperature_c", "vibration_g", "load"]
    selected_metric = st.selectbox("Select metric to view over time:", metrics)
    
    if "anomaly" in df.columns:
        fig = px.scatter(df, x="timestamp", y=selected_metric, color="anomaly", 
                         title=f"{selected_metric.capitalize()} Over Time (with Anomaly Detection)",
                         color_discrete_map={"Normal": "blue", "Anomaly": "red"})
    else:
        fig = px.line(df, x="timestamp", y=selected_metric, title=f"{selected_metric.capitalize()} Over Time")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Health Indicators")
    colA, colB = st.columns(2)
    
    with colA:
        fig_deg = px.line(df, x="timestamp", y="degradation_index", title="Degradation Index Over Time", color_discrete_sequence=["red"])
        st.plotly_chart(fig_deg, use_container_width=True)
        
    with colB:
        if "health_score" in df.columns:
            fig_health = px.line(df, x="timestamp", y="health_score", title="System Health Score (%)", color_discrete_sequence=["green"])
            st.plotly_chart(fig_health, use_container_width=True)
        else:
            st.info("Train the model to see health scoring.")

    if st.checkbox("Show raw data"):
        st.dataframe(df)
