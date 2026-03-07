import cv2
import numpy as np
import tensorflow as tf
from typing import Tuple

def calculate_exact_frequency_hz(bin_index: int, num_freq_bins: int, fs: int) -> float:
    """
    Converts the physical Y-coordinate of the STFT image to its corresponding frequency in Hz.
    """
    nyquist_freq = fs / 2.0 
    normalized_bin = (num_freq_bins - 1 - bin_index) / (num_freq_bins - 1)
    freq_hz = normalized_bin * nyquist_freq
    return freq_hz

def extract_critical_frequency(
    model: tf.keras.Model, 
    img_array: np.ndarray, 
    sample_idx: int, 
    last_conv_layer_name: str = "block5_conv3", 
    sampling_frequency: int = 6000
) -> float:
    """
    Generates the Grad-CAM heatmap, applies it as an attention mask to the original STFT,
    and extracts the exact physical frequency (Hz) of the maximum energy peak.
    
    Default sampling_frequency is 6000 Hz based on the downsampled CWRU signal parameters.
    """
    # 1. Isolate the target convolutional layer for gradient extraction
    grad_model = tf.keras.models.Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )
    
    # 2. Compute the gradients for the predicted class
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    
    # 3. Generate the weighted Heatmap
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    heatmap = heatmap.numpy()

    # 4. Prepare the original STFT image for masking
    img = img_array[0] 
    
    if len(img.shape) == 3 and img.shape[2] == 3:
        img_uint8 = (img * 255).astype(np.uint8)
        stft_proxy = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY)
        stft_proxy = stft_proxy.astype(np.float32) / 255.0
    else:
        stft_proxy = img.copy()

    # 5. Create the AI Attention Mask (Threshold >= 75% of max heatmap intensity)
    threshold_value = 0.75 * np.max(heatmap)
    binary_mask = (heatmap >= threshold_value).astype(np.float32)
    mask_resized = cv2.resize(
        binary_mask, 
        (stft_proxy.shape[1], stft_proxy.shape[0]), 
        interpolation=cv2.INTER_NEAREST
    )

    # 6. Isolate Region of Interest (ROI) and locate True Energy Peak
    masked_stft = stft_proxy * mask_resized
    y_true_max, x_true_max = np.unravel_index(np.argmax(masked_stft), masked_stft.shape)

    # 7. Convert physical pixel coordinates back to Hz
    num_freq_bins = stft_proxy.shape[0]
    true_critical_freq_hz = calculate_exact_frequency_hz(y_true_max, num_freq_bins, sampling_frequency)

    # Logging output for the console/Streamlit
    print("-" * 30)
    print(f"Hybrid Analysis for Sample #{sample_idx}:")
    print("AI Mask Applied. Filtering out non-critical regions...")
    print(f"True Maximum Pixel Energy found at (Y={y_true_max}, X={x_true_max})")
    print(f"Accurate Critical Frequency: {true_critical_freq_hz:.2f} Hz")
    print("-" * 30)
    
    return true_critical_freq_hz