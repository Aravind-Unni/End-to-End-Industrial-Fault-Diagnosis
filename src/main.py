"""
End-to-End Bearing Fault Diagnosis System
1. Data Loading (CWRU Dataset)
2. Preprocessing (Signal -> STFT Images)
3. Model Training (VGG16 Transfer Learning)
4. Explainable AI (Grad-CAM)
5. Automated Reporting (LLaMA 3.2)
"""

import os
import numpy as np
import scipy.io
from scipy import signal
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
import ollama  # Requires: pip install ollama

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

# --- CONFIGURATION ---
DATA_DIR = './data'  # Folder containing .mat files
TARGET_FS = 6000     # Downsampling target frequency
IMG_SIZE = (128, 128) # Higher resolution for better Grad-CAM
BATCH_SIZE = 32
EPOCHS = 20

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# --- 1. DATA LOADING & LABELING ---
def load_data(data_dir):
    file_list = [f for f in os.listdir(data_dir) if f.endswith('.mat')]
    raw_signals = []
    labels = []
    
    # Map specifically for CWRU naming convention
    # 0:Normal, 1-3:Ball, 4-6:Inner, 7-9:Outer
    print(f"Loading {len(file_list)} files from {data_dir}...")
    
    for file_name in file_list:
        label = -1
        if 'Normal' in file_name or 'Time' in file_name: label = 0
        elif 'B007' in file_name: label = 1
        elif 'B014' in file_name: label = 2
        elif 'B021' in file_name: label = 3
        elif 'IR007' in file_name: label = 4
        elif 'IR014' in file_name: label = 5
        elif 'IR021' in file_name: label = 6
        elif 'OR007' in file_name: label = 7
        elif 'OR014' in file_name: label = 8
        elif 'OR021' in file_name: label = 9
        
        if label == -1: continue # Skip unknown files

        mat_data = scipy.io.loadmat(os.path.join(data_dir, file_name))
        # Find DE_time key
        key = next((k for k in mat_data.keys() if 'DE_time' in k), None)
        if key:
            raw_signals.append(mat_data[key].flatten())
            labels.append(label)
            print(f"  -> Loaded {file_name} as Class {label}")
            
    return raw_signals, labels

# --- 2. PREPROCESSING (STFT) ---
def preprocess_signals(signals, labels):
    print("Preprocessing signals...")
    stft_images = []
    stft_labels = []
    
    for idx, sig in enumerate(signals):
        # Downsample
        num_samples = int(len(sig) * (TARGET_FS / 12000)) # Assuming 12k original
        sig = signal.resample(sig, num_samples)
        
        # Segment and STFT
        segment_len = 1024
        overlap = 256
        
        for i in range(0, len(sig) - segment_len, overlap):
            seg = sig[i:i+segment_len]
            f, t, Zxx = signal.stft(seg, fs=TARGET_FS, nperseg=64)
            mag = np.abs(Zxx)
            # Normalize
            mag = (mag - mag.min()) / (mag.max() - mag.min())
            # Resize & Color
            img = cv2.resize(mag, IMG_SIZE)
            img = np.stack((img,)*3, axis=-1)
            
            stft_images.append(img)
            stft_labels.append(labels[idx])
            
    return np.array(stft_images), np.array(stft_labels)

# --- 3. MODEL TRAINING ---
def train_model(X_train, y_train, X_test, y_test):
    print("Building VGG16 Model...")
    base = VGG16(weights='imagenet', include_top=False, input_shape=IMG_SIZE+(3,))
    for layer in base.layers: layer.trainable = False
    
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.5)(x)
    preds = Dense(10, activation='softmax')(x)
    
    model = Model(inputs=base.input, outputs=preds)
    model.compile(optimizer=Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
    
    print("Training...")
    history = model.fit(X_train, y_train, validation_data=(X_test, y_test), 
                        epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)
    return model, history

# --- 4. EXPLAINABLE AI (GRAD-CAM) ---
def get_gradcam(model, img_array, layer_name="block5_conv3"):
    grad_model = Model([model.inputs], [model.get_layer(layer_name).output, model.output])
    
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
        
    grads = tape.gradient(class_channel, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out = conv_out[0]
    heatmap = conv_out @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# --- 5. LLM REPORTING ---
def generate_report(label_name, heatmap):
    # Extract Scientific Evidence
    # 1. Frequency Analysis (Y-axis centroid)
    freq_profile = np.sum(heatmap, axis=1)
    peak_freq_idx = np.argmax(freq_profile)
    dom_freq = (peak_freq_idx / heatmap.shape[0]) * (TARGET_FS/2) # Nyquist
    confidence = np.max(heatmap) * 100
    
    # Domain Knowledge Mapping
    if "Normal" in label_name:
        physics = "No fault. Smooth rotation."
        action = "Continue operation."
    elif "IR" in label_name:
        physics = "Spalling on inner raceway. Impacts create harmonics at BPFI (Ball Pass Frequency Inner)."
        action = "Schedule bearing replacement."
    elif "OR" in label_name:
        physics = "Outer raceway defect. Impacts at BPFO (Ball Pass Frequency Outer)."
        action = "Inspect housing and replace."
    elif "Ball" in label_name:
        physics = "Rolling element damage. Modulation at BSF (Ball Spin Frequency)."
        action = "Monitor vibration trends closely."
    else:
        physics = "Unknown anomaly."
        action = "Investigate."

    # LLaMA Prompt
    prompt = f"""
    You are a Senior Reliability Engineer. Write a short diagnostic report.
    
    DATA:
    - Fault Class: {label_name}
    - Detected Freq: {dom_freq:.1f} Hz (Visual AI Attention)
    - Confidence: {confidence:.1f}%
    
    CONTEXT:
    {physics}
    
    OUTPUT:
    1. Diagnosis
    2. Physics Analysis (Reference the detected frequency)
    3. Action Item: {action}
    """
    
    print(f"\nGenerative AI: Writing report for {label_name}...")
    response = ollama.chat(model='llama3.2', messages=[{'role': 'user', 'content': prompt}])
    return response['message']['content']

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # 1. Load
    sigs, lbls = load_data(DATA_DIR)
    
    # 2. Process
    X, y = preprocess_signals(sigs, lbls)
    y_cat = to_categorical(y, 10)
    X_train, X_test, y_train, y_test = train_test_split(X, y_cat, test_size=0.2)
    
    # 3. Train
    model, hist = train_model(X_train, y_train, X_test, y_test)
    
    # 4. Analyze a specific sample (e.g., Index 0 of test set)
    sample_idx = 0 
    img = X_test[sample_idx]
    true_label_idx = np.argmax(y_test[sample_idx])
    
    class_names = ['Normal', 'B007', 'B014', 'B021', 'IR007', 'IR014', 'IR021', 'OR007', 'OR014', 'OR021']
    label_str = class_names[true_label_idx]
    
    # 5. Grad-CAM & Report
    heatmap = get_gradcam(model, np.expand_dims(img, axis=0))
    report = generate_report(label_str, heatmap)
    
    print("\n" + "="*40)
    print("FINAL DIAGNOSTIC REPORT")
    print("="*40)
    print(report)