#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright (c) 2025, AI Assistant.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


'''
    python onnx_pt.py --verify                    # 默认保存图像
    python onnx_pt.py --verify --no-save-images   # 不保存图像
'''

"""
PyTorch与ONNX模型转换和一致性验证工具
支持YOLO分割模型的PyTorch到ONNX转换，并验证两者推理结果的一致性
"""

import cv2
import numpy as np
import os
import time
import argparse
import logging

# PyTorch相关导入
try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as transforms
except ImportError:
    print("❌ PyTorch未安装，请安装：pip install torch torchvision")
    exit(1)

# YOLO相关导入
try:
    from ultralytics import YOLO
except ImportError:
    print("❌ Ultralytics未安装，请安装：pip install ultralytics")
    exit(1)

# ONNX相关导入
try:
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper, helper, TensorProto
except ImportError:
    print("❌ ONNX相关包未安装，请安装：pip install onnx onnxruntime")
    exit(1)

# 日志配置
logging.basicConfig(
    level=logging.DEBUG,
    format='[%(name)s] [%(asctime)s.%(msecs)03d] [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger("PT_ONNX_Converter")

# 可视化相关导入
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
except ImportError:
    logger.warning("matplotlib未安装，可视化功能不可用")

# COCO数据集类别名称
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", 
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", 
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", 
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", 
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", 
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", 
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", 
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]




def process_yolo_output(output, scale_info, conf_thres=0.1, iou_thres=0.45):
    """
    处理YOLO模型输出，进行后处理得到最终检测结果
    
    Args:
        output: YOLO模型原始输出，形状通常为(batch_size, 84, 8400)
        scale_info: 图像缩放信息字典
        conf_thres: 置信度阈值
        iou_thres: IoU阈值，用于NMS
        
    Returns:
        list: 检测结果列表，每个元素为[x1, y1, x2, y2, conf, class_id]
    """
    logger.info(f"🔍 开始处理YOLO输出，原始形状: {output.shape}")
    logger.info(f"🔍 置信度阈值: {conf_thres}, IoU阈值: {iou_thres}")
    
    # 确保输入是numpy数组
    if hasattr(output, 'cpu'):  # PyTorch tensor
        output = output.cpu().numpy()
    
    # 处理输出格式 - YOLOv8输出通常是(1, 84, 8400)
    if len(output.shape) == 3:
        output = output[0]  # 去掉batch维度，得到(84, 8400)

    # 转置为(8400, 84)方便处理
    if output.shape[0] < output.shape[1]:
        output = output.T

    # 动态确定类别数量
    expected_classes = 80  # COCO数据集标准类别数
    actual_features = output.shape[1] - 4  # 减去4个坐标特征
    
    logger.info(f"🔍 预期类别数: {expected_classes}, 实际特征数: {actual_features}")
    
    # 分离坐标和置信度
    # 前4个是坐标 [center_x, center_y, width, height]
    boxes = output[:, :4]  # (8400, 4)
    
    # 后面是类别置信度
    if actual_features != expected_classes:
        logger.warning(f"⚠️ 特征数量不匹配！期望{expected_classes}类，实际有{actual_features}个特征")
        # 截取或扩展到期望的类别数
        if actual_features > expected_classes:
            class_scores = output[:, 4:4+expected_classes]  # 截取前80个类别
            logger.info(f"🔧 截取前{expected_classes}个类别特征")
        else:
            class_scores = output[:, 4:]  # 使用所有可用特征
            logger.info(f"🔧 使用所有{actual_features}个类别特征")
    else:
        class_scores = output[:, 4:]  # (8400, 80)
    
    # 获取每个检测的最大置信度和对应类别
    max_scores = np.max(class_scores, axis=1)  # (8400,)
    class_ids = np.argmax(class_scores, axis=1)  # (8400,)
    

    # 应用置信度阈值过滤
    valid_indices = max_scores > conf_thres

    if not np.any(valid_indices):
        logger.warning(f"❌ 没有检测结果超过置信度阈值 {conf_thres}")
        return []
    
    boxes = boxes[valid_indices]
    max_scores = max_scores[valid_indices]
    class_ids = class_ids[valid_indices]
    
    # 确保类别ID在有效范围内
    valid_class_indices = class_ids < len(COCO_NAMES)
    if not np.all(valid_class_indices):
        logger.warning(f"⚠️ 发现{np.sum(~valid_class_indices)}个无效类别ID，将被过滤")
        boxes = boxes[valid_class_indices]
        max_scores = max_scores[valid_class_indices]
        class_ids = class_ids[valid_class_indices]
        logger.info(f"🔧 类别ID过滤后检测框数量: {len(boxes)}")
    
    if len(boxes) == 0:
        logger.warning("❌ 类别ID过滤后无有效检测")
        return []
    
    # 转换坐标格式：从 [center_x, center_y, width, height] 到 [x1, y1, x2, y2]
    x_center = boxes[:, 0]
    y_center = boxes[:, 1]
    width = boxes[:, 2]
    height = boxes[:, 3]
    
    x1 = x_center - width / 2
    y1 = y_center - height / 2
    x2 = x_center + width / 2
    y2 = y_center + height / 2
    
    # 坐标从模型输入尺寸转换回原始图像尺寸
    if 'x_scale' in scale_info and 'y_scale' in scale_info:
        if 'x_shift' in scale_info and 'y_shift' in scale_info:
            # Letterbox模式：先去掉padding，再缩放
            x1 = (x1 - scale_info['x_shift']) / scale_info['x_scale']
            y1 = (y1 - scale_info['y_shift']) / scale_info['y_scale']
            x2 = (x2 - scale_info['x_shift']) / scale_info['x_scale']
            y2 = (y2 - scale_info['y_shift']) / scale_info['y_scale']
        else:
            # 直接resize模式
            x1 = x1 / scale_info['x_scale']
            y1 = y1 / scale_info['y_scale']
            x2 = x2 / scale_info['x_scale']
            y2 = y2 / scale_info['y_scale']
    
    # 确保坐标在原始图像范围内
    orig_w = scale_info.get('orig_w', 640)
    orig_h = scale_info.get('orig_h', 640)
    
    x1 = np.clip(x1, 0, orig_w - 1)
    y1 = np.clip(y1, 0, orig_h - 1)
    x2 = np.clip(x2, 0, orig_w - 1)
    y2 = np.clip(y2, 0, orig_h - 1)
    
    # 准备NMS输入
    boxes_for_nms = np.column_stack([x1, y1, x2, y2])
    
    # 执行NMS
    keep_indices = non_max_suppression_numpy(boxes_for_nms, max_scores, iou_thres)
    
    logger.debug(f"NMS后保留检测框数量: {len(keep_indices)}")
    
    # 构建最终检测结果
    detections = []
    for i in keep_indices:
        detection = [x1[i], y1[i], x2[i], y2[i], max_scores[i], int(class_ids[i])]
        detections.append(detection)
    
    logger.debug(f"最终检测结果数量: {len(detections)}")
    
    return detections


def non_max_suppression_numpy(boxes, scores, iou_threshold):
    """
    使用numpy实现的非极大值抑制
    
    Args:
        boxes: 检测框坐标 (N, 4) - [x1, y1, x2, y2]
        scores: 检测框置信度 (N,)
        iou_threshold: IoU阈值
        
    Returns:
        list: 保留的检测框索引
    """
    if len(boxes) == 0:
        return []
    
    # 按置信度降序排序
    indices = np.argsort(scores)[::-1]
    
    keep = []
    while len(indices) > 0:
        # 选择置信度最高的框
        current = indices[0]
        keep.append(current)
        
        if len(indices) == 1:
            break
            
        # 计算当前框与其他框的IoU
        current_box = boxes[current:current+1]  # (1, 4)
        other_boxes = boxes[indices[1:]]  # (N-1, 4)
        
        ious = compute_iou_numpy(current_box, other_boxes)
        
        # 保留IoU小于阈值的框
        indices = indices[1:][ious[0] <= iou_threshold]
    
    return keep


def compute_iou_numpy(boxes1, boxes2):
    """
    计算两组框之间的IoU
    
    Args:
        boxes1: (M, 4) - [x1, y1, x2, y2]
        boxes2: (N, 4) - [x1, y1, x2, y2]
        
    Returns:
        (M, N) IoU矩阵
    """
    # 扩展维度以便广播计算
    boxes1 = np.expand_dims(boxes1, axis=1)  # (M, 1, 4)
    boxes2 = np.expand_dims(boxes2, axis=0)  # (1, N, 4)
    
    # 计算交集区域的坐标
    x1 = np.maximum(boxes1[..., 0], boxes2[..., 0])
    y1 = np.maximum(boxes1[..., 1], boxes2[..., 1])
    x2 = np.minimum(boxes1[..., 2], boxes2[..., 2])
    y2 = np.minimum(boxes1[..., 3], boxes2[..., 3])
    
    # 计算交集面积
    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    
    # 计算两个框的面积
    area1 = (boxes1[..., 2] - boxes1[..., 0]) * (boxes1[..., 3] - boxes1[..., 1])
    area2 = (boxes2[..., 2] - boxes2[..., 0]) * (boxes2[..., 3] - boxes2[..., 1])
    
    # 计算并集面积
    union = area1 + area2 - intersection
    
    # 计算IoU，避免除零
    iou = intersection / np.maximum(union, 1e-8)
    
    return iou


def draw_detections(image, detections, model_name="Model"):
    """
    在图像上绘制检测结果
    
    Args:
        image: 输入图像
        detections: 检测结果列表
        model_name: 模型名称
        
    Returns:
        numpy.ndarray: 绘制后的图像
    """
    logger.info(f"开始绘制检测结果，模型: {model_name}")
    logger.info(f"输入图像形状: {image.shape}")
    logger.info(f"检测结果数量: {len(detections)}")
    
    if len(detections) == 0:
        logger.warning("❌ 没有检测结果可绘制!")
        # 在图像上添加"无检测结果"的文本
        img_with_detections = image.copy()
        cv2.putText(img_with_detections, f"{model_name}: No Detections", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)  # 红色文字
        return img_with_detections
    
    img_with_detections = image.copy()
    img_h, img_w = image.shape[:2]
    
    # 生成颜色
    np.random.seed(42)  # 固定随机种子保证颜色一致
    colors = np.random.randint(0, 255, (len(COCO_NAMES), 3))
    
    drawn_count = 0
    for i, det in enumerate(detections):
        x1, y1, x2, y2, conf, class_id = det
        
        logger.info(f"  检测{i+1}: 类别{class_id}, 置信度{conf:.3f}, 坐标({x1},{y1},{x2},{y2})")
        
        # 确保坐标在图像范围内
        x1 = max(0, min(int(x1), img_w - 1))
        y1 = max(0, min(int(y1), img_h - 1))
        x2 = max(0, min(int(x2), img_w - 1))
        y2 = max(0, min(int(y2), img_h - 1))
        
        # 检查框的有效性
        if x2 <= x1 or y2 <= y1:
            logger.warning(f"    跳过无效框: ({x1},{y1},{x2},{y2})")
            continue
            
        if class_id < len(COCO_NAMES):
            class_name = COCO_NAMES[class_id]
            color = colors[class_id].tolist()
        else:
            class_name = f"Class_{class_id}"
            color = [255, 0, 0]  # 红色
            
        # 绘制边界框
        cv2.rectangle(img_with_detections, (x1, y1), (x2, y2), color, 2)
        
        # 绘制标签
        label = f"{class_name}: {conf:.2f}"
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        
        # 绘制标签背景
        cv2.rectangle(img_with_detections, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
        
        # 绘制标签文本
        cv2.putText(img_with_detections, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        drawn_count += 1
        logger.info(f"    ✅ 已绘制框 ({x1},{y1}) -> ({x2},{y2})")
    
    # 在图像左上角添加模型名称和统计
    stats_text = f"{model_name}: {drawn_count} detections"
    cv2.putText(img_with_detections, stats_text, (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    logger.info(f"✅ 绘制完成，共绘制{drawn_count}个检测框")
    
    return img_with_detections


def save_model_output_images(original_image, pytorch_outputs, onnx_outputs, scale_info, 
                           output_dir="output", conf_thres=0.1, iou_thres=0.45):
    """
    保存PyTorch和ONNX模型的输出对比图
    
    Args:
        original_image: 原始图像
        pytorch_outputs: PyTorch模型输出
        onnx_outputs: ONNX模型输出
        scale_info: 图像缩放信息
        output_dir: 输出目录
        conf_thres: 置信度阈值
        iou_thres: IoU阈值
    """
    try:
        logger.info("=" * 40)
        logger.info("开始保存模型输出对比图...")
        logger.info("=" * 40)
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 处理PyTorch输出
        logger.info("🔵 处理PyTorch模型输出...")
        pt_detections = process_yolo_output(pytorch_outputs, scale_info, conf_thres, iou_thres)
        pt_image = draw_detections(original_image, pt_detections, "PyTorch")
        
        # 处理ONNX输出
        logger.info("🟠 处理ONNX模型输出...")
        onnx_detections = process_yolo_output(onnx_outputs, scale_info, conf_thres, iou_thres)
        onnx_image = draw_detections(original_image, onnx_detections, "ONNX")
        
        # 保存单独的图像
        pt_path = os.path.join(output_dir, "pytorch_result.jpg")
        onnx_path = os.path.join(output_dir, "onnx_result.jpg")
        
        cv2.imwrite(pt_path, pt_image)
        cv2.imwrite(onnx_path, onnx_image)
        
        # 创建对比图
        # 调整图像尺寸以便并排显示
        h, w = original_image.shape[:2]
        comparison = np.zeros((h, w * 2, 3), dtype=np.uint8)
        comparison[:, :w] = pt_image
        comparison[:, w:] = onnx_image
        
        # 在中间绘制分割线
        cv2.line(comparison, (w, 0), (w, h), (255, 255, 255), 2)
        
        # 保存对比图
        comparison_path = os.path.join(output_dir, "comparison_result.jpg")
        cv2.imwrite(comparison_path, comparison)
        
        logger.info("=" * 40)
        logger.info(f"✅ 输出图像已保存:")
        logger.info(f"  - PyTorch结果: {pt_path}")
        logger.info(f"  - ONNX结果: {onnx_path}")
        logger.info(f"  - 对比图: {comparison_path}")
        
        # 输出检测统计
        logger.info(f"📊 检测统计:")
        logger.info(f"  - PyTorch检测到: {len(pt_detections)} 个目标")
        logger.info(f"  - ONNX检测到: {len(onnx_detections)} 个目标")
        logger.info("=" * 40)
        
        return True
        
    except Exception as e:
        logger.error(f"❌ 保存输出图像失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

class ImagePreprocessor:
    """图像预处理器"""
    
    def __init__(self, input_size=(640, 640), letterbox=True):
        """
        初始化预处理器
        
        Args:
            input_size: 输入图像尺寸 (width, height)
            letterbox: 是否使用letterbox预处理
        """
        self.input_w, self.input_h = input_size
        self.letterbox = letterbox
        self.orig_h = 0
        self.orig_w = 0
        logger.info(f"图像预处理器初始化: 输入尺寸={input_size}, letterbox={letterbox}")
    
    def preprocess(self, image):
        """
        图像预处理
        
        Args:
            image: 输入BGR图像
            
        Returns:
            tuple: (预处理后的tensor, 缩放信息)
        """
        self.orig_h, self.orig_w = image.shape[:2]
        
        if self.letterbox:
            return self._letterbox_preprocess(image)
        else:
            return self._resize_preprocess(image)
    
    def _resize_preprocess(self, image):
        """直接resize预处理"""
        # 直接resize
        resized = cv2.resize(image, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)
        
        # BGR -> RGB
        rgb_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # 归一化到[0,1]
        normalized = rgb_image.astype(np.float32) / 255.0
        
        # HWC -> CHW
        transposed = np.transpose(normalized, (2, 0, 1))
        
        # 添加batch维度
        tensor = np.expand_dims(transposed, axis=0)
        
        # 计算缩放信息
        scale_info = {
            'x_scale': self.input_w / self.orig_w,
            'y_scale': self.input_h / self.orig_h,
            'x_shift': 0,
            'y_shift': 0,
            'orig_h': self.orig_h,
            'orig_w': self.orig_w
        }
        
        logger.debug(f"Resize预处理: {self.orig_h}x{self.orig_w} -> {self.input_h}x{self.input_w}")
        return tensor, scale_info
    
    def _letterbox_preprocess(self, image):
        """letterbox预处理"""
        # 计算缩放比例
        scale = min(self.input_h / self.orig_h, self.input_w / self.orig_w)
        
        # 计算新尺寸
        new_w = int(self.orig_w * scale)
        new_h = int(self.orig_h * scale)
        
        # 计算padding
        x_shift = (self.input_w - new_w) // 2
        y_shift = (self.input_h - new_h) // 2
        x_pad_other = self.input_w - new_w - x_shift
        y_pad_other = self.input_h - new_h - y_shift
        
        # resize图像
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # 添加padding
        padded = cv2.copyMakeBorder(
            resized, y_shift, y_pad_other, x_shift, x_pad_other,
            cv2.BORDER_CONSTANT, value=[114, 114, 114]  # YOLO常用的灰色
        )
        
        # BGR -> RGB
        rgb_image = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        
        # 归一化到[0,1]
        normalized = rgb_image.astype(np.float32) / 255.0
        
        # HWC -> CHW
        transposed = np.transpose(normalized, (2, 0, 1))
        
        # 添加batch维度
        tensor = np.expand_dims(transposed, axis=0)
        
        # 缩放信息
        scale_info = {
            'x_scale': scale,
            'y_scale': scale,
            'x_shift': x_shift,
            'y_shift': y_shift,
            'orig_h': self.orig_h,
            'orig_w': self.orig_w
        }
        
        logger.debug(f"Letterbox预处理: {self.orig_h}x{self.orig_w} -> {new_h}x{new_w} -> {self.input_h}x{self.input_w}")
        logger.debug(f"缩放比例: {scale:.3f}, 偏移: ({x_shift}, {y_shift})")
        
        return tensor, scale_info

class PyTorchInference:
    """PyTorch模型推理类"""
    
    def __init__(self, model_path, device='cpu'):
        """
        初始化PyTorch推理器
        
        Args:
            model_path: PyTorch模型路径
            device: 计算设备
        """
        self.device = torch.device(device)
        self.model = self._load_model(model_path)
        logger.info(f"PyTorch模型加载完成: {model_path}, 设备: {device}")
    
    def _load_model(self, model_path):
        """加载PyTorch模型"""
        try:
            if model_path.endswith('.pt') or model_path.endswith('.pth'):
                # 使用ultralytics加载YOLO模型
                model = YOLO(model_path)
                # 设置设备
                if self.device.type == 'cuda':
                    model.to('cuda')
                else:
                    model.to('cpu')
                return model
            else:
                raise ValueError(f"不支持的模型格式: {model_path}")
            
        except Exception as e:
            logger.error(f"加载PyTorch模型失败: {e}")
            raise
    
    def forward(self, input_tensor):
        """
        前向推理
        
        Args:
            input_tensor: 输入tensor
            
        Returns:
            numpy array: 模型输出
        """
        try:
            # 转换为PyTorch tensor
            if isinstance(input_tensor, np.ndarray):
                input_tensor = torch.from_numpy(input_tensor).to(self.device)
            
            # 推理 - 使用原始模型获取未经后处理的输出
            start_time = time.time()
            
            # 获取原始模型（绕过ultralytics的后处理）
            with torch.no_grad():
                # 直接调用模型的forward方法获取原始输出
                raw_outputs = self.model.model(input_tensor)
                
            inference_time = (time.time() - start_time) * 1000
            logger.debug(f"PyTorch推理耗时: {inference_time:.2f}ms")
            
            # 调试信息：输出结构
            logger.debug(f"Raw outputs type: {type(raw_outputs)}")
            if isinstance(raw_outputs, (list, tuple)):
                logger.debug(f"Raw outputs length: {len(raw_outputs)}")
                for i, out in enumerate(raw_outputs):
                    logger.debug(f"  Output {i}: type={type(out)}, shape={out.shape if hasattr(out, 'shape') else 'N/A'}")
            
            # 转换为numpy并返回原始输出
            if isinstance(raw_outputs, (list, tuple)):
                # 多输出情况，返回所有输出
                outputs = []
                for out in raw_outputs:
                    if isinstance(out, torch.Tensor):
                        outputs.append(out.cpu().numpy())
                    else:
                        outputs.append(out)
                return outputs
            else:
                # 单输出情况
                if isinstance(raw_outputs, torch.Tensor):
                    return raw_outputs.cpu().numpy()
                else:
                    return raw_outputs
            
        except Exception as e:
            logger.error(f"PyTorch推理失败: {e}")
            raise


class ONNXInference:
    """ONNX模型推理类"""
    
    def __init__(self, model_path, providers=None):
        """
        初始化ONNX推理器
        
        Args:
            model_path: ONNX模型路径
            providers: 执行提供者列表
        """
        if providers is None:
            providers = ['CPUExecutionProvider']
        
        try:
            self.session = ort.InferenceSession(model_path, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [output.name for output in self.session.get_outputs()]
            
            logger.info(f"ONNX模型加载完成: {model_path}")
            logger.info(f"输入名称: {self.input_name}")
            logger.info(f"输出名称: {self.output_names}")
            
        except Exception as e:
            logger.error(f"加载ONNX模型失败: {e}")
            raise
    
    def forward(self, input_tensor):
        """
        前向推理
        
        Args:
            input_tensor: 输入tensor
            
        Returns:
            numpy array: 模型输出
        """
        try:
            if isinstance(input_tensor, torch.Tensor):
                input_tensor = input_tensor.cpu().numpy()
            
            start_time = time.time()
            outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
            inference_time = (time.time() - start_time) * 1000
            
            logger.debug(f"ONNX推理耗时: {inference_time:.2f}ms")
            
            return outputs
            
        except Exception as e:
            logger.error(f"ONNX推理失败: {e}")
            raise


def pytorch_to_onnx(pytorch_model_path, onnx_output_path, input_size=(1, 3, 640, 640)):
    """
    将PyTorch模型转换为ONNX格式
    
    Args:
        pytorch_model_path: PyTorch模型路径
        onnx_output_path: ONNX输出路径
        input_size: 输入尺寸 (N, C, H, W)
    """
    logger.info("=" * 50)
    logger.info("开始PyTorch到ONNX转换...")
    logger.info("=" * 50)
    
    try:
        # 使用ultralytics YOLO模型进行转换
        model = YOLO(pytorch_model_path)
        
        # 使用ultralytics内置的export功能
        start_time = time.time()
        model.export(
            format='onnx',
            imgsz=input_size[2:],  # (height, width)
            opset=11,
            simplify=True,
            dynamic=False
        )
        
        conversion_time = (time.time() - start_time) * 1000
        
        # ultralytics会自动生成ONNX文件，通常在同一目录下
        generated_onnx = pytorch_model_path.replace('.pt', '.onnx')
        
        # 如果输出路径不同，移动文件
        if generated_onnx != onnx_output_path:
            import shutil
            if os.path.exists(generated_onnx):
                shutil.move(generated_onnx, onnx_output_path)
                logger.info(f"ONNX模型已移动到: {onnx_output_path}")
        
        logger.info(f"✅ 转换完成! 耗时: {conversion_time:.2f}ms")
        logger.info(f"ONNX模型已保存到: {onnx_output_path}")
        
        # 验证转换后的模型
        if os.path.exists(onnx_output_path):
            onnx_model = onnx.load(onnx_output_path)
            onnx.checker.check_model(onnx_model)
            logger.info("✅ ONNX模型验证通过!")
            return True
        else:
            logger.error(f"❌ ONNX模型文件未生成: {onnx_output_path}")
            return False
        
    except Exception as e:
        logger.error(f"❌ PyTorch到ONNX转换失败: {e}")
        return False


def compare_model_outputs(pytorch_model_path, onnx_model_path, test_image_path, tolerance=9e-1, save_images=True):
    """
    比较PyTorch和ONNX模型的输出一致性
    
    Args:
        pytorch_model_path: PyTorch模型路径
        onnx_model_path: ONNX模型路径
        test_image_path: 测试图像路径
        tolerance: 容差范围
        save_images: 是否保存对比图像
        
    Returns:
        bool: True表示一致，False表示不一致
    """
    logger.info("=" * 50)
    logger.info("开始模型一致性验证...")
    logger.info("=" * 50)
    
    try:
        # 初始化预处理器
        preprocessor = ImagePreprocessor(input_size=(640, 640), letterbox=True)
        
        # 读取测试图像
        if not os.path.exists(test_image_path):
            logger.error(f"测试图像不存在: {test_image_path}")
            return False
            
        image = cv2.imread(test_image_path)
        if image is None:
            logger.error(f"无法读取图像: {test_image_path}")
            return False
            
        logger.info(f"测试图像: {test_image_path}, 尺寸: {image.shape}")
        
        # 图像预处理
        input_tensor, scale_info = preprocessor.preprocess(image)
        logger.info(f"预处理后tensor形状: {input_tensor.shape}")
        
        # PyTorch推理
        logger.info("1. 执行PyTorch模型推理...")
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        pytorch_inference = PyTorchInference(pytorch_model_path, device=device)
        pytorch_outputs = pytorch_inference.forward(input_tensor)
        
        # ONNX推理
        logger.info("2. 执行ONNX模型推理...")
        onnx_inference = ONNXInference(onnx_model_path)
        onnx_outputs = onnx_inference.forward(input_tensor)
        
        # 输出格式处理
        if isinstance(pytorch_outputs, (list, tuple)):
            if len(pytorch_outputs) == 1:
                pytorch_outputs = pytorch_outputs[0]
            else:
                # 如果有多个输出，使用第一个主要输出进行比较
                pytorch_outputs = pytorch_outputs[0]
                logger.info(f"PyTorch模型有多个输出，使用第一个进行比较")
                
        if isinstance(onnx_outputs, (list, tuple)):
            if len(onnx_outputs) == 1:
                onnx_outputs = onnx_outputs[0]
            else:
                # 如果有多个输出，使用第一个主要输出进行比较
                onnx_outputs = onnx_outputs[0]
                logger.info(f"ONNX模型有多个输出，使用第一个进行比较")
            
        logger.info("3. 比较推理结果...")
        
        # 确保都是numpy数组
        if not isinstance(pytorch_outputs, np.ndarray):
            logger.error(f"❌ PyTorch输出不是numpy数组: {type(pytorch_outputs)}")
            return False
            
        if not isinstance(onnx_outputs, np.ndarray):
            logger.error(f"❌ ONNX输出不是numpy数组: {type(onnx_outputs)}")
            return False
        
        # 检查输出形状
        if pytorch_outputs.shape != onnx_outputs.shape:
            logger.error(f"❌ 输出形状不匹配: PyTorch {pytorch_outputs.shape} vs ONNX {onnx_outputs.shape}")
            return False
        
        # 计算差异
        diff = np.abs(pytorch_outputs - onnx_outputs)
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)
        std_diff = np.std(diff)
        
        # 输出统计信息
        logger.info(f"输出形状: {pytorch_outputs.shape}")
        logger.info(f"最大差异: {max_diff:.8f}")
        logger.info(f"平均差异: {mean_diff:.8f}")
        logger.info(f"标准差: {std_diff:.8f}")
        logger.info(f"容差范围: {tolerance}")
        
        # 显示一些样本值对比
        logger.info("样本值对比 (前10个元素):")
        flat_pt = pytorch_outputs.flatten()[:10]
        flat_onnx = onnx_outputs.flatten()[:10]
        for i, (pt_val, onnx_val) in enumerate(zip(flat_pt, flat_onnx)):
            logger.info(f"  [{i}] PyTorch: {pt_val:.6f}, ONNX: {onnx_val:.6f}, Diff: {abs(pt_val-onnx_val):.6f}")
        
                    # 判断是否在容差范围内
        result = max_diff <= tolerance
        
        
        if result:
            logger.info("✅ 模型输出一致性验证通过!")
            logger.info(f"最大差异 {max_diff:.8f} 在容差范围 {tolerance} 内")
            
            # 保存输出图像对比
            if save_images:
                logger.info("4. 保存模型输出对比图...")
                save_success = save_model_output_images(
                    image, pytorch_outputs, onnx_outputs, scale_info, 
                    output_dir="output", conf_thres=0.25, iou_thres=0.45
                )
                
                if not save_success:
                    logger.warning("图像保存失败，但数值比较仍然有效")
            
            return True
        else:
            logger.warning("❌ 模型输出一致性验证失败!")
            logger.warning(f"最大差异 {max_diff:.8f} 超出容差范围 {tolerance}")
            
            # 详细差异分析
            percentile_95 = np.percentile(diff, 95)
            over_tolerance_count = np.sum(diff > tolerance)
            
            logger.info("详细差异分析:")
            logger.info(f"  - 95%分位数: {percentile_95:.8f}")
            logger.info(f"  - 超出容差的元素: {over_tolerance_count}/{diff.size} ({over_tolerance_count/diff.size*100:.2f}%)")
            
            
            # 保存输出图像对比
            if save_images:
                logger.info("4. 保存模型输出对比图...")
                save_success = save_model_output_images(
                    image, pytorch_outputs, onnx_outputs, scale_info, 
                    output_dir="output", conf_thres=0.25, iou_thres=0.45
                )
                
                if not save_success:
                    logger.warning("图像保存失败，但数值比较仍然有效")
            
            return False
            
    except Exception as e:
        logger.error(f"❌ 一致性验证过程中出现错误: {str(e)}")
        return False


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="PyTorch与ONNX模型转换和一致性验证工具")
    parser.add_argument('--pytorch-model', type=str, default='./yolov8s-seg.pt', 
                        help='PyTorch模型路径')
    parser.add_argument('--onnx-model', type=str, default='./yolov8s-seg.onnx', 
                        help='ONNX模型路径')
    parser.add_argument('--test-image', type=str, default='imgs/bus.jpg', 
                        help='测试图像路径')
    parser.add_argument('--tolerance', type=float, default=1e-4, 
                        help='一致性验证容差')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='计算设备 (cpu/cuda)')
    parser.add_argument('--convert', action='store_true', 
                        help='执行PyTorch到ONNX转换')
    parser.add_argument('--verify', action='store_true', default=True,
                        help='执行一致性验证')
    parser.add_argument('--save-images', action='store_true', default=True,
                        help='保存模型输出对比图像')
    parser.add_argument('--no-save-images', dest='save_images', action='store_false',
                        help='不保存对比图像')
    
    args = parser.parse_args()
    
    logger.info("PyTorch与ONNX模型转换和一致性验证工具启动")
    logger.info(f"配置参数: {args}")
    logger.info(f"使用设备: {args.device}")
    
    # 执行转换
    if args.convert:
        success = pytorch_to_onnx(args.pytorch_model, args.onnx_model)
        if not success:
            logger.error("转换失败，退出")
            return
    
    # 执行一致性验证
    if args.verify:
        success = compare_model_outputs(
            args.pytorch_model, 
            args.onnx_model, 
            args.test_image, 
            args.tolerance,
            args.save_images
        )
        if success:
            logger.info("✅ 所有验证通过!")
        else:
            logger.error("❌ 验证失败!")
    
    logger.info("程序执行完成")


if __name__ == '__main__':
    # 默认执行流程（如果没有命令行参数）
    if len(os.sys.argv) == 1:
        logger.info("使用默认配置执行完整流程...")
        
        # 检查必要文件
        pytorch_model = './yolov8s-seg.pt'
        onnx_model = './yolov8s-seg.onnx'
        test_image = 'imgs/bus.jpg'
        
        # 如果PyTorch模型存在但ONNX不存在，则转换
        if os.path.exists(pytorch_model) and not os.path.exists(onnx_model):
            logger.info("发现PyTorch模型，开始转换...")
            pytorch_to_onnx(pytorch_model, onnx_model)
        
        # 如果两个模型都存在，执行一致性验证
        if os.path.exists(pytorch_model) and os.path.exists(onnx_model) and os.path.exists(test_image):
            logger.info("开始一致性验证...")
            compare_model_outputs(pytorch_model, onnx_model, test_image, save_images=True)
        else:
            logger.warning("缺少必要文件，无法执行验证")
            logger.info("请确保以下文件存在：")
            logger.info(f"  - PyTorch模型: {pytorch_model}")
            logger.info(f"  - 测试图像: {test_image}")
    else:
        main()
    
    
    
