import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
import asyncio
from datetime import datetime
import json
import re
import os # Added for safety checks

# Import your custom modules
from gradcam_engine import extract_critical_frequency
from agentic_workflow import trigger_agentic_pipeline_async

# ==========================================
# PAGE CONFIGURATION & STATE
# ==========================================
st.set_page_config(page_title="Bearing Fault Diagnosis", page_icon="⚙️", layout="wide")
st.title("⚙️ Autonomous Data Driven Monitoring")
st.markdown("Real-time condition monitoring, CNN fault detection, and Agentic AI resolution.")

# Initialize Session States
if "db_logs" not in st.session_state:
    st.session_state.db_logs = pd.DataFrame(
        columns=["Timestamp", "Fault Class", "Severity", "Freq (Hz)", "Action Taken", "Full LLM Report"]
    )
if "telemetry" not in st.session_state:
    st.session_state.telemetry = pd.DataFrame({"Anomaly Score (%)": [], "Frequency (Hz)": []})


# ==========================================
# HELPER FUNCTIONS
# ==========================================
def clean_ui_report(raw_text):
    """Cleans up the LLM text for the UI."""
    if not isinstance(raw_text, str):
        return str(raw_text)
        
    if '```json' in raw_text:
        raw_text = re.sub(r'```json.*?```', '', raw_text, flags=re.DOTALL)
        
    return raw_text.replace('\\n', '\n').strip()


# ==========================================
# CACHING HEAVY ASSETS & SAFETY CHECKS
# ==========================================
@st.cache_resource
def load_cnn_model():
    return load_model('best_fault_diagnosis_model.keras')

@st.cache_data
def load_simulation_data():
    x_path = '../automation_data/sim_X.npy'
    y_path = '../automation_data/sim_y.npy'
    
    # THE FIX: Graceful safety check to ensure the new script has been run
    if not os.path.exists(x_path) or not os.path.exists(y_path):
        st.error("🚨 Simulation data not found!")
        st.warning("Please run `python automation_data.py` in your terminal to generate the data before starting the simulation.")
        st.stop() # Halts the Streamlit app gracefully
        
    X = np.load(x_path)
    y = np.load(y_path)
    return X, y

model = load_cnn_model()
sim_X, sim_y = load_simulation_data()

target_names = [
    'Normal', 'Ball_007', 'Ball_014', 'Ball_021', 
    'IR_007', 'IR_014', 'IR_021', 
    'OR_007', 'OR_014', 'OR_021'
]


# ==========================================
# DASHBOARD LAYOUT
# ==========================================
st.subheader("📊 Live Machine Health Metrics")

col1, col2, col3, col4 = st.columns(4)
status_metric = col1.empty()
conf_metric = col2.empty()
sev_metric = col3.empty()
freq_metric = col4.empty()

st.divider()

col_chart1, col_chart2 = st.columns(2)
with col_chart1:
    st.subheader("📈 Anomaly Telemetry (%)")
    anomaly_chart_placeholder = st.empty()
with col_chart2:
    st.subheader("⚡ Critical Frequency (Hz)")
    freq_chart_placeholder = st.empty()

st.divider()

col_db, col_report = st.columns([1.3, 1])

with col_db:
    st.subheader("🗄️ Diagnostic Logs")
    db_placeholder = st.empty()
    display_df = st.session_state.db_logs.drop(columns=["Full LLM Report"], errors='ignore')
    db_placeholder.dataframe(display_df, use_container_width=True, hide_index=True)

with col_report:
    st.subheader("📄 Latest Incident Report")
    report_viewer_placeholder = st.empty()
    if len(st.session_state.db_logs) == 0:
        report_viewer_placeholder.info("Awaiting diagnostic data... No critical reports generated yet.")

agent_log_placeholder = st.empty()


# ==========================================
# MAIN EXECUTION LOOP (ASYNC)
# ==========================================
async def run_live_simulation():
    # Reset charts on new run
    st.session_state.telemetry = pd.DataFrame(columns=["Anomaly Score (%)", "Frequency (Hz)"])
    last_known_freq = 0.0
    
    for i, img in enumerate(sim_X):
        # 1. Gatekeeper Inference
        input_tensor = np.expand_dims(img, axis=0)
        preds = model.predict(input_tensor, verbose=0)
        pred_idx = np.argmax(preds[0])
        predicted_label = target_names[pred_idx]
        confidence = float(preds[0][pred_idx] * 100)
        
        machine_id = "Motor_A1_Bearing"
        
        severity = "Normal"
        if "007" in predicted_label: severity = "Incipient"
        elif "014" in predicted_label: severity = "Developed"
        elif "021" in predicted_label: severity = "Critical"

        # 2. Calculate Frequency
        if predicted_label != 'Normal':
            critical_freq = extract_critical_frequency(
                model=model, img_array=input_tensor, sample_idx=i, sampling_frequency=6000 
            )
            last_known_freq = critical_freq
        else:
            critical_freq = 0.0 
        
        # 3. Update Charts
        anomaly_score = 0.0 if predicted_label == 'Normal' else confidence
        
        new_telemetry = pd.DataFrame({
            "Anomaly Score (%)": [anomaly_score], 
            "Frequency (Hz)": [critical_freq]
        })
        st.session_state.telemetry = pd.concat([st.session_state.telemetry, new_telemetry], ignore_index=True)
        
        anomaly_chart_placeholder.line_chart(st.session_state.telemetry["Anomaly Score (%)"], color="#FF4B4B", height=250)
        freq_chart_placeholder.bar_chart(st.session_state.telemetry["Frequency (Hz)"], color="#FFA500", height=250)
        
        # 4. Handle UI Updates & Agent Trigger
        if predicted_label == 'Normal':
            status_metric.success("**Status:** Normal (Healthy) ✅")
            conf_metric.metric("CNN Confidence", f"{confidence:.2f} %")
            sev_metric.metric("Severity Level", severity)
            freq_metric.metric("Last Critical Freq", f"{last_known_freq:.2f} Hz")
            
            await asyncio.sleep(0.4) 
            
        else:
            status_metric.error(f"**⚠️ FAULT DETECTED:** {predicted_label}")
            conf_metric.metric("CNN Confidence", f"{confidence:.2f} %", delta="-Anomaly", delta_color="inverse")
            sev_metric.metric("Severity Level", severity)
            freq_metric.metric("Last Critical Freq", f"{last_known_freq:.2f} Hz", delta="New Peak", delta_color="inverse")
            
            with agent_log_placeholder.container():
                st.info("⚠️ Anomaly breached. LangGraph Agent evaluating mechanical physics...")
                
            timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            action_taken = "Logged and Emailed" if severity in ["Developed", "Critical"] else "Logged Only"
            
            # DIRECT AWAIT: Simulation pauses here until LLM finishes, preventing UI context loss
            final_report = await trigger_agentic_pipeline_async(
                machine_id, predicted_label, critical_freq, confidence
            )
            
            # Update the Dataframe
            new_log = pd.DataFrame([{
                "Timestamp": timestamp_str,
                "Fault Class": predicted_label,
                "Severity": severity,
                "Freq (Hz)": round(critical_freq, 2),
                "Action Taken": action_taken,
                "Full LLM Report": final_report
            }])
            st.session_state.db_logs = pd.concat([st.session_state.db_logs, new_log], ignore_index=True)
            
            # Immediately update the UI Data Table
            display_df = st.session_state.db_logs.drop(columns=["Full LLM Report"], errors='ignore')
            db_placeholder.dataframe(display_df, use_container_width=True, hide_index=True)
            
            # OVERWRITE THE REPORT VIEW WITH ONLY THE LATEST REPORT
            with report_viewer_placeholder.container():
                latest_row = st.session_state.db_logs.iloc[-1]
                icon = "🔴" if latest_row["Severity"] == "Critical" else "🟠" if latest_row["Severity"] == "Developed" else "🟡"
                
                st.markdown(f"#### {icon} Alert: {latest_row['Fault Class']}")
                st.caption(f"Detected at {latest_row['Timestamp']}")
                
                cleaned_report_text = clean_ui_report(latest_row['Full LLM Report'])
                if not cleaned_report_text or cleaned_report_text.strip() == "":
                    st.error("⚠️ The AI Agent successfully logged the fault, but failed to format the report text during this execution. Check terminal for details.")
                else:
                    st.info(cleaned_report_text)
            
            agent_log_placeholder.empty()
            await asyncio.sleep(2.0) # Breathe before the next frame

    st.success("🏁 Simulation Timeline Complete!")

# Trigger the Async Event Loop
if st.button("▶️ Start Live Simulation", type="primary"):
    try:
        asyncio.run(run_live_simulation())
    except Exception as e:
        st.error(f"Simulation interrupted: {e}")