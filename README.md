# End-to-End Industrial Fault Diagnosis ⚙️🧠

**End to End Fault Diagnosis Framework Integrating Explainable AI (Grad-CAM) and Generative LLM Reporting.**


## 📌 Project Overview
Rolling element bearings are critical components in modern rotating machinery. Undetected faults can lead to catastrophic equipment failure and expensive downtime. This project introduces an automated, end-to-end predictive maintenance pipeline that not only detects subtle fault patterns with high accuracy but also explains its reasoning and automatically generates human-readable diagnostic reports for engineers.

### 🌟 Key Features
* **Time-Frequency Signal Processing:** Converts raw 1D vibration signals into 2D STFT spectrograms to capture transient fault impulses.
* **Robust Classification:** Utilizes a pre-trained VGG16 Convolutional Neural Network (CNN) to classify 10 distinct bearing states.
* **Explainable AI (XAI):** Implements Grad-CAM to visually verify that the model relies on physical fault signatures (frequencies) rather than background noise.
* **Faithfulness Evaluation:** Validates the XAI mathematically using a Deletion Metric, proving the highlighted features are exclusively responsible for the model's confidence.
* **Generative AI Reporting:** Leverages a local Large Language Model (Llama 3.2 via Ollama) to synthesize diagnostic reports from numeric fault data.
* **Automated Alert System:** Closes the loop by sending real-time, expert-level diagnostic emails via the SendGrid API.

## 🏗️ System Architecture Pipeline
1. **Data Preprocessing:** Downsampling raw CWRU signals to 6kHz -> STFT Transformation.
2. **Feature Extraction & Classification:** VGG16 (Transfer Learning) + Custom Dense Head.
3. **Explainability Phase:** Grad-CAM Heatmap Generation -> Faithfulness Metric testing.
4. **Generative Reporting Phase:** Llama 3.2 Prompt Engineering -> Report Generation.
5. **Notification Phase:** SendGrid SMTP Relay -> Email to Maintenance Team.

## 📊 Dataset
This project uses the standard **Case Western Reserve University (CWRU) Bearing Data Center dataset**.
* **Classes:** 10 Operating Conditions (1 Healthy, 9 Fault States).
* **Fault Locations:** Inner Race, Outer Race, Ball.
* **Severities:** 0.007", 0.014", and 0.021".

## 📊 Evaluation Results

The framework was rigorously evaluated across three main dimensions: Classification Performance, Explainability (XAI) Faithfulness, and Generative Reporting utility. 

### 1. Classification Performance (VGG16)
The CNN model was trained and tested on the CWRU dataset, categorizing 10 distinct operational states (1 Normal, 9 Fault states of varying severities across the Inner Race, Outer Race, and Ball).
* **Overall Accuracy:** Achieved **~95% accuracy**, demonstrating the effectiveness of Transfer Learning (VGG16) on downsampled STFT spectrograms.
* **Robustness:** The model successfully distinguished between highly similar transient fault impulses (e.g., distinguishing a 0.007" inner race fault from a 0.014" inner race fault) without overfitting to background mechanical noise.

### 2. Explainable AI (XAI) Validation: The Faithfulness Metric
To prove the model learned actual mechanical physics rather than superficial dataset artifacts, a **Deletion (Faithfulness) Metric** was applied to the Grad-CAM heatmaps.
* **The Test:** The top 20% "hottest" pixels identified by Grad-CAM (the fault frequencies) were masked/deleted from the input STFT images.
* **The Result:** The model's average prediction confidence crashed by **76.07%**, dropping to an average remaining confidence of just **21.09%** (near random-guessing levels for a 10-class problem).
* **Conclusion:** This mathematically proves that the VGG16 model is exclusively making its decisions based on the specific fault features highlighted by the heatmap, ensuring industrial trustworthiness.

### 3. Generative Reporting & Alerting
* **Automated Synthesis:** Llama 3.2 successfully digested the numeric classification outputs and generated structured, human-readable maintenance reports.
* **Actionable Intelligence:** The reports accurately translated raw fault classifications (e.g., "OR_014") into descriptive engineering insights (e.g., "Outer Race Fault with 0.014-inch severity"), recommending specific maintenance actions.
* **Deployment:** The SendGrid API successfully closed the loop by routing these LLM-generated reports directly to simulated maintenance dashboards/emails with zero human intervention.

## 💻 Installation & Setup

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   
   Set up Generative AI (Ollama):

   Install Ollama on your local machine.

   Pull the Llama 3.2 model:
   
   ollama run llama3.2
   Environment Variables (API Keys):

   Create a .env file in the root directory.

   Add your SendGrid credentials to enable the email alert system:
   
   SENDGRID_API_KEY=your_sendgrid_api_key_here
   SENDER_EMAIL=your_verified_sender_email@example.com
