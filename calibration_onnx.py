      
import numpy as np
import cv2
# 加载地平线依赖库
from horizon_tc_ui.hb_runtime import HBRuntime
from tqdm import tqdm

from horizon_tc_ui.data.dataset import SingleImageDataset
from horizon_tc_ui.data.transformer import (
    BGR2NV12Transformer,
    CenterCropTransformer,
    HWC2CHWTransformer,
    MeanTransformer,
    RGB2BGRTransformer,
    ScaleTransformer,
    ShortSideResizeTransformer
)

# 使用该函数加载图像
data = np.load("calibration_data_rgb/bus.jpg.npy")
data = np.expand_dims(data, axis=0)
# print(f"data {data}")
# print(f"data shape {data.shape}")
# print(f"data type {type(data)}")

# 加载模型文件，根据实际模型进行设置
# ONNX模型
sess = HBRuntime("yolov8s-seg.onnx")
input_names = sess.input_names
output_names = sess.output_names
input_feed = {input_names[0]: data}
output1 = sess.run(output_names, input_feed)
print(f'origin model: {output1[0]}')

# data = SingleImageDataset(image_path="imgs/0.jpg",
#                                      imread_mode='PIL').perform()
# transformers = [
#             ShortSideResizeTransformer(short_size=228),
#             CenterCropTransformer(crop_size=112),
#             HWC2CHWTransformer(),
#             # RGB2BGRTransformer(data_format="CHW"),
#             ScaleTransformer(scale_value=2.0/255.0),  # 先缩放到[0, 2]
#             MeanTransformer(np.array([1.0, 1.0, 1.0])) # 再偏移到[-1, 1]
#         ]
# for trans in transformers:
#     data = trans(data)

# data = np.array(data[0], dtype=np.float32)  
# data = np.expand_dims(data, axis=0)

# print(f"data {data}")
# print(f"data shape {data[0].shape}")
# print(f"data type {type(data)}")

sess = HBRuntime("bpu_outputs/yolov8s_seg_nashe_640x640_nv12_quantized_model.bc")

input_names = sess.input_names
output_names = sess.output_names
input_feed = {input_names[0]: data}
output2 = sess.run(output_names, input_feed)
print(f'ptq model: {output2[0]}')

# 评估相似性
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error
from scipy.spatial.distance import euclidean
# 展平为一维向量
output1 = output1[0]
output2 = output2[0]
output1_flat = output1.flatten()
output2_flat = output2.flatten()

# 计算指标
cos_sim = cosine_similarity([output1_flat], [output2_flat])[0][0]
mse = mean_squared_error(output1_flat, output2_flat)
l2_dist = euclidean(output1_flat, output2_flat)
pearson_corr = np.corrcoef(output1_flat, output2_flat)[0, 1]

# 打印结果
print("🔍 模型输出相似度评估：")
print(f"✅ 余弦相似度:       {cos_sim:.4f}")
print(f"📉 均方误差 (MSE):   {mse:.6f}")
print(f"📏 欧氏距离 (L2):    {l2_dist:.4f}")
print(f"📊 皮尔逊相关系数:   {pearson_corr:.4f}")

    