# -*- coding: gbk -*-
import tensorflow as tf

CKPT_PREFIX = "/home/wyq/桌面/PCC-RL/sim_model/pcc_model_5.ckpt"

def get_inference_nodes(ckpt_prefix):
    tf.reset_default_graph()
    with tf.Session() as sess:
        # 加载计算图
        saver = tf.train.import_meta_graph(f"{ckpt_prefix}.meta")
        saver.restore(sess, ckpt_prefix)
        
        print("===== 推理核心节点（排除save/restore）=====")
        for node in tf.get_default_graph().as_graph_def().node:
            # 过滤掉保存/加载相关节点
            if any(keyword in node.name for keyword in ["save", "restore", "Assign", "Adam", "train"]):
                continue
            # 只保留推理关键类型节点
            if node.op in ["Placeholder", "Identity", "MatMul", "Relu", "Softmax", "Conv2D", "Add", "Mul"]:
                print(f"节点名：{node.name} | 操作类型：{node.op}")

if __name__ == "__main__":
    get_inference_nodes(CKPT_PREFIX)