import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import asyncio

# Import custom pipeline modules
from gradcam_engine import extract_critical_frequency
from agentic_workflow import trigger_agentic_pipeline_async

async def run_simulation():
    print("Loading pre-computed simulation timeline...")
    sim_X = np.load('../automation_data/sim_X.npy')
    sim_y = np.load('../automation_data/sim_y.npy')

    print("Loading trained CNN model...")
    model = load_model('best_fault_diagnosis_model.keras')

    target_names = [
        'Normal', 'Ball_007', 'Ball_014', 'Ball_021', 
        'IR_007', 'IR_014', 'IR_021', 
        'OR_007', 'OR_014', 'OR_021'
    ]

    print("\n🚀 Starting Autonomous Digital Twin Simulation...\n")
    
    background_tasks = set()

    for i, img in enumerate(sim_X):
        # 1. Prepare image
        input_tensor = np.expand_dims(img, axis=0)
        
        # 2. Gatekeeper Inference (Compute-Bound, Synchronous)
        preds = model.predict(input_tensor, verbose=0)
        pred_idx = np.argmax(preds[0])
        predicted_label = target_names[pred_idx]
        confidence = float(preds[0][pred_idx] * 100)
        
        actual_idx = np.argmax(sim_y[i])
        actual_label = target_names[actual_idx]
        
        machine_id = "Motor_A1_Bearing"
        
        # 3. Decision Logic
        if predicted_label == 'Normal':
            print(f"[{i}] ✅ Heartbeat: Normal | Confidence: {confidence:.2f}% | (Actual: {actual_label})")
            
        else:
            print(f"\n[{i}] ⚠️ FAULT DETECTED: {predicted_label} | Confidence: {confidence:.2f}% | (Actual: {actual_label})")
            
            # 4. Deep Diagnostics (Grad-CAM - Compute-Bound, Synchronous)
            critical_freq = extract_critical_frequency(
                model=model, 
                img_array=input_tensor, 
                sample_idx=i, 
                sampling_frequency=6000 
            )
            
            # 5. AI Agentic Execution (I/O-Bound, Asynchronous)
            print(f"[{i}] ⚡ Dispatching LangGraph Agent to background task...")
            
            # FIRE AND FORGET! Track the task so it isn't killed prematurely.
            task = asyncio.create_task(
                trigger_agentic_pipeline_async(
                    machine_id=machine_id,
                    predicted_label=predicted_label,
                    exact_freq=critical_freq,
                    confidence=confidence
                )
            )
            background_tasks.add(task)
            task.add_done_callback(background_tasks.discard)

        await asyncio.sleep(0.5) 

    # THE SECOND FIX: Wait for any pending LLM API calls to finish before the script exits
    if background_tasks:
        print("\n⏳ Waiting for final background LangGraph tasks to complete...")
        await asyncio.gather(*background_tasks)
        print("✅ All background tasks finished.")

if __name__ == "__main__":
    # Start the asyncio event loop gracefully
    try:
        asyncio.run(run_simulation())
    except KeyboardInterrupt:
        print("\n🛑 Simulation stopped by user.")