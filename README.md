# End-to-End Industrial Fault Diagnosis ⚙️🧠

**Real Time Fault Diagnosis detection Integrating CNNs, Explainable AI (Grad-CAM), and Agentic LangGraph Workflows.**

## 📌 Project Overview
Rolling element bearings are critical components in modern rotating machinery. Undetected faults can lead to catastrophic equipment failure and expensive downtime. This project introduces an automated, end-to-end predictive maintenance pipeline. It detects subtle fault patterns with high accuracy, mathematically explains its reasoning, and dispatches an autonomous AI Agent to evaluate mechanical physics, log database entries, and alert engineers in real-time.

### 🌟 Key Features
* **Time-Frequency Signal Processing:** Converts raw 1D vibration signals into 2D STFT spectrograms to capture transient fault impulses.
* **Robust Classification:** Utilizes a pre-trained VGG16 Convolutional Neural Network (CNN) to classify 10 distinct bearing states.
* **Explainable AI (XAI):** Implements Grad-CAM to visually verify that the model relies on physical fault signatures (frequencies) rather than background noise.
* **Agentic AI Workflow:** Leverages **LangGraph** and **Llama-3.1-8B** (via Groq's ultra-fast API) to autonomously evaluate the fault severity, determine required maintenance actions, and estimate equipment downtime.
* **Live Streamlit Dashboard:** A real-time monitoring UI that tracks anomaly telemetry, critical frequencies, and displays live AI incident reports.
* **Automated Tool Calling:** The AI agent autonomously logs diagnostic events to a **Supabase** cloud database and dispatches critical alerts via the **SendGrid** API.

---

## 🏗️ System Architecture Pipeline
1. **Data Simulation:** `automation_data.py` synthesizes a live telemetry timeline from CWRU data.
2. **Gatekeeper Inference:** The VGG16 CNN analyzes the incoming data stream for anomalies.
3. **Deep Diagnostics:** Upon fault detection, Grad-CAM extracts the exact critical frequency (Hz) responsible for the anomaly.
4. **Agentic Execution:** The LangGraph AI Copilot wakes up, ingests the CNN confidence and frequency data, and drafts a precise mechanical incident report.
5. **Action & Alerting:** The Agent executes Python tools to log the event to Supabase, email the maintenance team, and update the Streamlit UI.

---

## 📊 Dataset
This project uses the standard **Case Western Reserve University (CWRU) Bearing Data Center dataset**.
* **Classes:** 10 Operating Conditions (1 Healthy, 9 Fault States).
* **Fault Locations:** Inner Race, Outer Race, Ball.
* **Severities:** 0.007", 0.014", and 0.021".

---

## 📊 Evaluation Results

The framework was rigorously evaluated across three main dimensions: Classification Performance, Explainability (XAI) Faithfulness, and Agentic Reliability. 

### 1. Classification Performance (VGG16)
The CNN model categorizes 10 distinct operational states with high precision.
* **Overall Accuracy:** Achieved **~95% accuracy**, demonstrating the effectiveness of Transfer Learning on downsampled STFT spectrograms.
* **Robustness:** Successfully distinguishes between highly similar transient fault impulses without overfitting to background mechanical noise.

### 2. Explainable AI (XAI) Validation: The Faithfulness Metric
To prove the model learned actual mechanical physics rather than superficial dataset artifacts, a **Deletion (Faithfulness) Metric** was applied to the Grad-CAM heatmaps.
* **The Test:** The top 20% "hottest" pixels identified by Grad-CAM (the fault frequencies) were masked/deleted from the input STFT images.
* **The Result:** The model's average prediction confidence crashed by **76.07%**, dropping to near random-guessing levels.
* **Conclusion:** This mathematically proves that the model exclusively makes decisions based on specific physical fault features, ensuring industrial trustworthiness.

### 3. Agentic AI Resolution
* **Deterministic Logic:** The LangGraph pipeline strictly evaluates the mechanical physics based on severity tiers (Incipient, Developed, Critical).
* **Actionable Intelligence:** The Agent translates raw fault classes into highly structured engineering alerts (Summary, Action, Downtime) while explicitly avoiding conversational filler or hallucinations.
* **Zero-Human Intervention:** Successfully closes the loop via background tool-calling to cloud databases and SMTP relays.

---

## 💻 Installation & Setup

**1. Clone the repository:**
```bash
git clone [https://github.com/Aravind-Unni/End-to-End-Industrial-Fault-Diagnosis.git](https://github.com/Aravind-Unni/End-to-End-Industrial-Fault-Diagnosis.git)
cd End-to-End-Industrial-Fault-Diagnosis

```

**2. Install dependencies:**
```bash
pip install -r src/requirements.txt
```
**Environment Variables (API Keys)**
```bash
GROQ_API_KEY=your_groq_api_key
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_anon_key
SENDGRID_API_KEY=your_sendgrid_api_key
```
**4. Run the Live Dashboard**
```bash
cd src
streamlit run app.py
```


