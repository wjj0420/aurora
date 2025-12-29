import sysv_ipc  
import time  
import numpy as np  
import sys  
import os  
import warnings

#配置屏蔽警告 
warnings.filterwarnings('ignore')

# 添加PCC-RL模块路径  
sys.path.insert(0, 'src/udt-plugins/testing')  
sys.path.insert(0, 'src/common')  
  
from loaded_agent import LoadedModelAgent  
from sender_obs import SenderHistory, SenderMonitorInterval  
  
# 共享内存密钥（必须与环境模拟器匹配）  
MEM_KEY_READ = 123456  # 读取环境状态  
MEM_KEY_WRITE = 12345  # 写入推理结果  
  
class PCCInferenceEngine:  
    def __init__(self, model_path="pcc_saved_model/"):  
        # 1. 加载PCC-RL模型  
        self.agent = LoadedModelAgent(model_path)  
          
        # 2. 初始化历史数据管理  
        self.history_len = 10  
        self.features = ["sent latency inflation", "latency ratio", "send ratio"]  
        self.history = SenderHistory(self.history_len, self.features, sender_id=1)  
          
        # 3. 连接共享内存  
        self.shm_state = sysv_ipc.SharedMemory(MEM_KEY_READ)  
        self.shm_action = sysv_ipc.SharedMemory(  
            MEM_KEY_WRITE,   
            flags=sysv_ipc.IPC_CREAT,   
            mode=0o666,   
            size=1024  
        )
          
        print(f"Inference engine started! Reading from {MEM_KEY_READ}, writing to {MEM_KEY_WRITE}")  
      
    def parse_shared_memory_data(self, raw_data):  
        """解析共享内存中的网络监控数据"""  
        try:  
            # 移除null终止符并分割  
            data_str = raw_data.decode('utf-8').rstrip('\0')  
            parts = data_str.split()  
              
            if len(parts) < 10:  
                return None  
                  
            # 解析各个字段  
            step_id = int(parts[0])  
            bytes_sent = int(parts[1])  
            bytes_acked = int(parts[2])  
            bytes_lost = int(parts[3])  
            send_start = float(parts[4])  
            send_end = float(parts[5])  
            recv_start = float(parts[6])  
            recv_end = float(parts[7])  
            rtt_sample = float(parts[8])  
            packet_size = int(parts[9])  
              
            return {  
                'step_id': step_id,  
                'bytes_sent': bytes_sent,  
                'bytes_acked': bytes_acked,  
                'bytes_lost': bytes_lost,  
                'send_start': send_start,  
                'send_end': send_end,  
                'recv_start': recv_start,  
                'recv_end': recv_end,  
                'rtt_samples': [rtt_sample],  
                'packet_size': packet_size  
            }  
        except Exception as e:  
            print(f"Error parsing data: {e}")  
            return None  
      
    def perform_inference(self, data):  
        """执行PCC-RL模型推理"""  
        try:  
            # 1. 创建SenderMonitorInterval对象  
            mi = SenderMonitorInterval(  
                sender_id=1,  
                bytes_sent=data['bytes_sent'],  
                bytes_acked=data['bytes_acked'],  
                bytes_lost=data['bytes_lost'],  
                send_start=data['send_start'],  
                send_end=data['send_end'],  
                recv_start=data['recv_start'],  
                recv_end=data['recv_end'],  
                rtt_samples=data['rtt_samples'],  
                packet_size=data['packet_size']  
            )  
              
            # 2. 更新历史数据  
            self.history.step(mi)  
              
            # 3. 获取观察数组并推理  
            observation = self.history.as_array()  
            rate_delta = self.agent.act(observation)  
              
            return rate_delta  
              
        except Exception as e:  
            print(f"Inference error: {e}")  
            return 0.0  
      
    def write_action_result(self, step_id, rate_delta):  
        """将推理结果写入共享内存"""  
        try:  
            # 格式化结果消息  
            result_msg = f"{step_id} {rate_delta:.6f}\0"  
            self.shm_action.write(result_msg.encode('utf-8'))  
        except Exception as e:  
            print(f"Error writing result: {e}")  
      
    def run(self):  
        """主推理循环"""  
        print("Starting inference loop...")  
        last_step = 0  
          
        try:  
            while True:  
                # 1. 读取环境状态  
                raw_data = self.shm_state.read()  
                  
                # 2. 解析数据  
                data = self.parse_shared_memory_data(raw_data)  
                  
                if data and data['step_id'] > last_step:  
                    # 3. 执行推理  
                    rate_delta = self.perform_inference(data)  
                      
                    # 4. 写入结果  
                    self.write_action_result(data['step_id'], rate_delta)  
                      
                    last_step = data['step_id']  
                      
                    # 5. 定期打印状态  
                    if data['step_id'] % 10 == 0:  
                        print(f"[Inference] Step={data['step_id']}, Rate Delta={rate_delta:.6f}")  
                  
                # 控制推理频率  
                time.sleep(0.05)  # 50ms检查间隔  
                  
        except KeyboardInterrupt:  
            print("\nShutting down inference engine...")  
        except Exception as e:  
            print(f"Runtime error: {e}")  
        finally:  
            self.cleanup()  
      
    def cleanup(self):  
        """清理资源"""  
        try:  
            self.shm_action.remove()  
            print("Cleaned up action shared memory")  
        except:  
            pass  
  
if __name__ == "__main__":  
    # 启动推理引擎  
    engine = PCCInferenceEngine()  
    engine.run()