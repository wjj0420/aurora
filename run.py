import os
import warnings

# --- 1. Configure to suppress warnings ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')
import tensorflow as tf
try:
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
except:
    pass

import numpy as np
import sysv_ipc
import time
import sys
import collections

# Add paths for imports
sys.path.insert(0, 'src/udt-plugins/testing')
sys.path.insert(0, 'src/common')

from loaded_agent import LoadedModelAgent
from sender_obs import SenderHistory, SenderMonitorInterval

# --- 2. Core configuration parameters ---
HISTORY_LEN = 10
FEATURES = ["sent latency inflation", "latency ratio", "send ratio"]
SENDER_ID = 1

MEM_KEY_READ = 123456     # Read state key
MEM_KEY_WRITE = 12345     # Write action key
MODEL_PATH = "pcc_saved_model/"

# --- 3. Define state processor class ---
class StateProcessor:
    """
    Process raw network monitoring data into features
    Compatible with SenderMonitorInterval format
    """
    def __init__(self):
        self.max_throughput = 1.0  # Initialize to 1 to avoid division by zero
        
    def calculate_features(self, mi, delta_t=0.1):
        """
        Calculate features from SenderMonitorInterval
        Returns a dictionary of computed features
        """
        # Calculate throughput (bytes per second)
        time_duration = mi.send_end - mi.send_start
        if time_duration > 0:
            throughput = mi.bytes_sent / time_duration
        else:
            throughput = 0
        
        # Update max throughput for normalization
        if throughput > self.max_throughput:
            self.max_throughput = throughput
        
        # Calculate RTT (use first sample if available)
        rtt = mi.rtt_samples[0] if mi.rtt_samples and len(mi.rtt_samples) > 0 else 0.1
        
        # Calculate loss rate
        total_bytes = mi.bytes_sent
        if total_bytes > 0:
            loss_rate = mi.bytes_lost / total_bytes
        else:
            loss_rate = 0
        
        return {
            'throughput': throughput,
            'loss_rate': loss_rate,
            'rtt': rtt,
            'bytes_acked': mi.bytes_acked,
            'bytes_sent': mi.bytes_sent,
            'delta_t': delta_t
        }
    
    def normalize_features(self, features):
        """
        Normalize features for model input
        Returns normalized feature vector
        """
        state = np.zeros(3)  # Match FEATURES dimension
        
        # 1. Normalized throughput
        state[0] = features['throughput'] / self.max_throughput if self.max_throughput > 0 else 0
        
        # 2. Loss rate (scaled)
        state[1] = min(features['loss_rate'] * 10.0, 10.0)
        
        # 3. RTT normalized
        state[2] = min(features['rtt'] / 0.1, 10.0)  # Normalize to 100ms baseline
        
        return state

# --- 4. Message parsing functions ---
def parse_state_message(msg_str):
    """
    Parse shared memory message
    Format: "ID bytes_sent bytes_acked bytes_lost send_start send_end recv_start recv_end rtt_sample packet_size"
    """
    parts = msg_str.strip().split()
    if len(parts) < 10:
        return None
    
    try:
        return {
            'id': int(parts[0]),
            'bytes_sent': int(float(parts[1])),
            'bytes_acked': int(float(parts[2])),
            'bytes_lost': int(float(parts[3])),
            'send_start': float(parts[4]),
            'send_end': float(parts[5]),
            'recv_start': float(parts[6]),
            'recv_end': float(parts[7]),
            'rtt_sample': float(parts[8]),
            'packet_size': int(float(parts[9]))
        }
    except Exception as e:
        print(f"Parse error: {e}")
        return None

def create_monitor_interval(state, sender_id):
    """Create SenderMonitorInterval from parsed state"""
    mi = SenderMonitorInterval(sender_id)
    mi.bytes_sent = state['bytes_sent']
    mi.bytes_acked = state['bytes_acked']
    mi.bytes_lost = state['bytes_lost']
    mi.send_start = state['send_start']
    mi.send_end = state['send_end']
    mi.recv_start = state['recv_start']
    mi.recv_end = state['recv_end']
    mi.rtt_samples = [state['rtt_sample']]
    mi.packet_size = state['packet_size']
    return mi

# --- 5. Main logic ---
def main():
    # === Initialize resources ===
    print("Connecting to shared memory...")
    while True:
        try:
            shm_r = sysv_ipc.SharedMemory(MEM_KEY_READ)
            # Create or connect to write memory
            try:
                shm_w = sysv_ipc.SharedMemory(MEM_KEY_WRITE)
            except sysv_ipc.ExistentialError:
                # Create if doesn't exist
                shm_w = sysv_ipc.SharedMemory(
                    MEM_KEY_WRITE, 
                    flags=sysv_ipc.IPC_CREAT, 
                    mode=0o666, 
                    size=512
                )
            print("Shared memory connected successfully!")
            break
        except sysv_ipc.ExistentialError:
            time.sleep(1)
            print(".", end="", flush=True)

    # === Initialize model ===
    print("Loading model...")
    agent = LoadedModelAgent(MODEL_PATH)
    print(f"Model loaded from: {MODEL_PATH}")

    # === Initialize history and processor ===
    history = SenderHistory(HISTORY_LEN, FEATURES, SENDER_ID)
    processor = StateProcessor()
    
    print(f"Created history buffer (length={HISTORY_LEN}, features={len(FEATURES)})")

    last_id = -1
    print("\n------- Inference loop started -------")

    # === 6. Main inference loop ===
    try:
        while True:
            # --- Step A: Read raw bytes ---
            try:
                raw_bytes = shm_r.read()
            except Exception:
                print("Shared memory read error")
                break
            
            # Decode string (remove trailing null characters)
            raw_str = raw_bytes.decode('utf-8', errors='ignore').split('\0')[0].strip()
            
            if not raw_str:
                time.sleep(0.001)
                continue

            # --- Step B: Parse message ---
            state = parse_state_message(raw_str)
            if state is None:
                time.sleep(0.001)
                continue

            curr_id = state['id']

            # --- Step C: Check for new data ---
            if curr_id == last_id:
                # No new data, wait
                time.sleep(0.001)
                continue

            # ==========================================
            #    Core integration: Data processing & inference
            # ==========================================

            # 1. Create monitor interval from parsed state
            mi = create_monitor_interval(state, SENDER_ID)

            # 2. Update history buffer
            history.step(mi)

            # 3. Get observation array (flattened features from history)
            observation = history.as_array()

            # 4. Run model inference
            # agent.act returns rate_delta (multiplier for sending rate)
            rate_delta = agent.act(observation)

            # 5. Convert to action format
            # PCC-RL uses rate_delta directly as a multiplier
            # Convert to integer action (scaled by 100 for precision)
            final_action_int = int(rate_delta * 100)

            # ==========================================

            # --- Step D: Write back to shared memory ---
            # Format: "ID Action\0"
            msg = f"{curr_id} {final_action_int}\0"
            shm_w.write(msg.encode('utf-8'))
            
            # --- Debug output (optional) ---
            if curr_id % 10 == 0:
                print(f"[Inference] ID={curr_id:4d} | Rate Delta={rate_delta:7.4f} | Action={final_action_int}")

            # Update ID
            last_id = curr_id

    except KeyboardInterrupt:
        print("\n\nStopping inference engine...")
    except Exception as e:
        print(f"\nError in inference loop: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("Cleaning up resources...")
        try:
            shm_w.remove()
            print("Shared memory cleaned up")
        except:
            pass

if __name__ == "__main__":
    main()