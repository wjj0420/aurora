# -*- coding: utf-8 -*-
import numpy as np  
import sys  
import os  
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
sys.path.insert(0, 'src/udt-plugins/testing')  
sys.path.insert(0, 'src/common')  
  
from loaded_agent import LoadedModelAgent  
from sender_obs import SenderHistory, SenderMonitorInterval
  
def inference_example():  
    # Use the correct model path
    model_path = "pcc_saved_model/"
    
    print(f"Loading model from: {os.path.abspath(model_path)}")
    agent = LoadedModelAgent(model_path)  
    print("? Model loaded successfully!")
      
    # Configure observation parameters
    history_len = 10  
    features = ["sent latency inflation", "latency ratio", "send ratio"]  
    sender_id = 1  # Add sender_id
      
    # Create observation history with sender_id
    history = SenderHistory(history_len, features, sender_id)  
    print(f"? Created history with {history_len} steps and {len(features)} features")
      
    # Simulate observation data
    print("? Simulating network observations...")
    for i in range(history_len):  
        mi = create_mock_monitor_interval(i, sender_id)  
        history.step(mi)  
    print(f"? Completed {history_len} monitoring intervals")
      
    # Perform inference
    observation_array = history.as_array()  
    print(f"? Observation array shape: {observation_array.shape}")
    
    rate_delta = agent.act(observation_array)  
      
    print(f"\n{'='*60}")
    print(f"INFERENCE RESULT")
    print(f"{'='*60}")
    print(f"Rate delta: {rate_delta}")
    print(f"{'='*60}\n")
    return rate_delta  
  
def create_mock_monitor_interval(step, sender_id):  
    """Create mock network monitoring data"""
    
    # Create a SenderMonitorInterval with sender_id
    mi = SenderMonitorInterval(sender_id)
    
    # Set the attributes (these might need adjustment based on actual class definition)
    mi.bytes_sent = 1000 + step * 100
    mi.bytes_acked = 950 + step * 95
    mi.bytes_lost = 50 + step * 5
    mi.send_start = step * 0.1
    mi.send_end = (step + 1) * 0.1
    mi.recv_start = step * 0.1 + 0.05
    mi.recv_end = (step + 1) * 0.1 + 0.05
    mi.rtt_samples = [0.1 + step * 0.01]
    mi.packet_size = 1400
    
    return mi
  
if __name__ == "__main__":  
    try:
        result = inference_example()
        if result is not None:
            print("Inference completed successfully!")
    except Exception as e:
        print(f"\n? Error: {e}")
        import traceback
        traceback.print_exc()