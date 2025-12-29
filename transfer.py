# -*- coding: gbk -*-
import os
import shutil
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)

import tensorflow as tf

# ================= 配置区域 =================
# 1. 输入：你的 Checkpoint 前缀 (确保路径正确)
input_checkpoint = "sim_model/pcc_model_5.ckpt" 

# 2. 输出：生成的 SavedModel 文件夹路径
# 注意：如果文件夹已存在，脚本会先删除它，请小心！
export_dir = "pcc_saved_model"

# 3. 节点映射 (根据之前的分析)
# 原始代码要求输入叫 "ob"，输出叫 "act"
input_node_name = "pi/Ob:0"
output_node_name = "pi/add_2:0"
# ===========================================

def convert_to_saved_model():
    # 检查输入文件
    if not os.path.exists(input_checkpoint + ".meta"):
        print(f"错误: 找不到文件 {input_checkpoint}.meta")
        return

    # 清理旧的输出目录
    if os.path.exists(export_dir):
        print(f"警告: 输出目录 {export_dir} 已存在，正在删除...")
        shutil.rmtree(export_dir)

    tf.reset_default_graph()
    
    with tf.Session() as sess:
        # 1. 加载 Checkpoint
        print("正在加载 Checkpoint...")
        saver = tf.train.import_meta_graph(input_checkpoint + '.meta', clear_devices=True)
        saver.restore(sess, input_checkpoint)

        # 2. 获取输入输出张量
        graph = tf.get_default_graph()
        try:
            input_tensor = graph.get_tensor_by_name(input_node_name)
            output_tensor = graph.get_tensor_by_name(output_node_name)
        except KeyError:
            print(f"错误: 找不到节点。请确认 {input_node_name} 和 {output_node_name} 是否存在。")
            return

        print("正在构建 SavedModel...")
        
        # 3. 配置 SavedModel Builder
        builder = tf.saved_model.builder.SavedModelBuilder(export_dir)

        # 4. 创建签名 (Signature)
        # 这里的 key ("ob", "act") 必须和你报错的那个原始代码里的一致
        tensor_info_input = tf.saved_model.utils.build_tensor_info(input_tensor)
        tensor_info_output = tf.saved_model.utils.build_tensor_info(output_tensor)

        prediction_signature = (
            tf.saved_model.signature_def_utils.build_signature_def(
                inputs={'ob': tensor_info_input},
                outputs={'act': tensor_info_output},
                method_name=tf.saved_model.signature_constants.PREDICT_METHOD_NAME
            )
        )

        # 5. 保存
        # tag 设为 "serve"，signature_key 设为 "serving_default"
        # 这正是原始代码 loaded_agent.py 所寻找的
        builder.add_meta_graph_and_variables(
            sess,
            [tf.saved_model.tag_constants.SERVING],
            signature_def_map={
                tf.saved_model.signature_constants.DEFAULT_SERVING_SIGNATURE_DEF_KEY: prediction_signature
            }
        )

        builder.save()
        print("-" * 30)
        print(f"转换成功！SavedModel 已保存在文件夹: ./{export_dir}")
        print("现在你可以使用原始的 loaded_agent.py 代码了。")

if __name__ == '__main__':
    convert_to_saved_model()