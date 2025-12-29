import sysv_ipc
import time
import struct

# 必须与 run_inference.py 中的定义保持一致
MEM_KEY_READ = 123456  # 环境写入状态供模型读取
MEM_KEY_WRITE = 12345  # 模型写入动作供环境读取

def create_sender_monitor_data(step):
    """
    创建模拟的网络监控数据，兼容 SenderMonitorInterval 格式
    返回包含所需字段的字典
    """
    data = {
        'bytes_sent': 1000 + step * 100,      # 已发送字节数
        'bytes_acked': 950 + step * 95,       # 已确认字节数
        'bytes_lost': 50 + step * 5,          # 丢失字节数
        'send_start': step * 0.1,             # 发送开始时间
        'send_end': (step + 1) * 0.1,         # 发送结束时间
        'recv_start': step * 0.1 + 0.05,      # 接收开始时间
        'recv_end': (step + 1) * 0.1 + 0.05,  # 接收结束时间
        'rtt_samples': [0.1 + step * 0.01],   # RTT 样本（列表格式）
        'packet_size': 1400                    # 数据包大小
    }
    return data

def format_message(counter, data):
    """
    格式化消息：将数据转换为共享内存协议格式
    格式："ID bytes_sent bytes_acked bytes_lost send_start send_end recv_start recv_end rtt_sample packet_size\0"
    """
    # 如果 rtt_samples 是列表，提取第一个值
    rtt = data['rtt_samples'][0] if isinstance(data['rtt_samples'], list) else data['rtt_samples']
    
    msg_str = (
        f"{counter} "
        f"{data['bytes_sent']} "
        f"{data['bytes_acked']} "
        f"{data['bytes_lost']} "
        f"{data['send_start']:.6f} "
        f"{data['send_end']:.6f} "
        f"{data['recv_start']:.6f} "
        f"{data['recv_end']:.6f} "
        f"{rtt:.6f} "
        f"{data['packet_size']}"
        "\0"
    )
    return msg_str

def main():
    try:
        # 1. 创建共享内存用于写入环境状态
        shm_state = sysv_ipc.SharedMemory(
            MEM_KEY_READ, 
            flags=sysv_ipc.IPC_CREAT, 
            mode=0o666, 
            size=2048
        )
        print(f"环境模拟器已启动！状态共享内存 Key: {MEM_KEY_READ}")
        
        # 尝试连接到动作共享内存
        shm_action = None
        print("等待动作共享内存被创建...")

        step = 0
        
        while True:
            step += 1
            
            # 2. 生成模拟的网络监控数据
            data = create_sender_monitor_data(step)
            
            # 3. 格式化为共享内存协议格式
            msg_str = format_message(step, data)
            
            # 4. 写入共享内存
            shm_state.write(msg_str.encode('utf-8'))
            
            # 5. 定期打印日志并检查动作反馈
            if step % 10 == 0:
                # 尝试连接到动作共享内存
                if shm_action is None:
                    try:
                        shm_action = sysv_ipc.SharedMemory(MEM_KEY_WRITE)
                        print(f"成功连接到动作共享内存（Key: {MEM_KEY_WRITE}）！")
                    except:
                        pass
                
                # 读取模型的动作反馈
                action_feedback = "等待模型响应..."
                if shm_action:
                    try:
                        raw = shm_action.read().decode('utf-8').split('\0')[0]
                        if raw:
                            parts = raw.split()
                            if len(parts) >= 2:
                                action_id = int(parts[0])
                                if abs(action_id - step) <= 5:
                                    action_feedback = f"收到动作 ID={action_id}: {parts[1]}"
                    except Exception as e:
                        pass
                
                # 打印详细状态信息
                print(f"\n[环境] 步数={step} | {action_feedback}")
                print(f"  - 发送字节: {data['bytes_sent']}, 确认: {data['bytes_acked']}, 丢失: {data['bytes_lost']}")
                print(f"  - 发送时间: {data['send_start']:.3f}-{data['send_end']:.3f}秒")
                print(f"  - RTT: {data['rtt_samples'][0]:.3f}秒")

            # 控制发送频率（模拟网络延迟）
            time.sleep(0.1)  # 每 100ms 发送一次，匹配发送/接收间隔

    except KeyboardInterrupt:
        print("\n\n正在清理资源...")
        try:
            shm_state.remove()
            print("成功移除共享内存")
        except:
            print("共享内存已被清理")
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()