#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2023 Horizon Robotics.All Rights Reserved.
#
# The material in this file is confidential and contains trade secrets
# of Horizon Robotics Inc. This is proprietary information owned by
# Horizon Robotics Inc. No part of this work may be disclosed,
# reproduced, copied, transmitted, or used in any way for any purpose,
# without the express written permission of Horizon Robotics Inc.



# python3 yolo_seg_simple.py -m yolov8s-seg.onnx -i imgs/bus.jpg -o output.jpg

# python3 yolo_seg_simple.py -m yolov8s-seg.onnx -i imgs/bus.jpg -o output.jpg

import logging
import os
import argparse
from pathlib import Path

import cv2
import numpy as np
import time

from typing import Iterable

from horizon_tc_ui import HB_ONNXRuntime, HBRuntime
from horizon_tc_ui.data.transformer import (
    CenterCropTransformer,
    HWC2CHWTransformer,
    RGB2BGRTransformer,
    ScaleTransformer,
    ShortSideResizeTransformer,
    MeanTransformer,
    BGR2NV12Transformer,
    RGB2NV12Transformer,
    ResizeTransformer
)

from horizon_tc_ui.utils.tool_utils import (init_root_logger,
                                            on_exception_exit)

# YOLO模型参数配置
INPUT_H = 640
INPUT_W = 640
INPUT_C = 3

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
    logging.info(f"开始处理YOLO输出，原始形状: {output.shape}")
    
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
    
    # 分离坐标和置信度
    boxes = output[:, :4]  # (8400, 4)
    
    # 后面是类别置信度
    if actual_features != expected_classes:
        if actual_features > expected_classes:
            class_scores = output[:, 4:4+expected_classes]  # 截取前80个类别
        else:
            class_scores = output[:, 4:]  # 使用所有可用特征
    else:
        class_scores = output[:, 4:]  # (8400, 80)
    
    # 获取每个检测的最大置信度和对应类别
    max_scores = np.max(class_scores, axis=1)
    class_ids = np.argmax(class_scores, axis=1)
    
    # 应用置信度阈值过滤
    valid_indices = max_scores > conf_thres
    
    if not np.any(valid_indices):
        logging.warning(f"没有检测结果超过置信度阈值 {conf_thres}")
        return []
    
    boxes = boxes[valid_indices]
    max_scores = max_scores[valid_indices]
    class_ids = class_ids[valid_indices]
    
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
            # Letterbox模式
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
    
    # 构建最终检测结果
    detections = []
    for i in keep_indices:
        detection = [x1[i], y1[i], x2[i], y2[i], max_scores[i], int(class_ids[i])]
        detections.append(detection)
    
    return detections


def non_max_suppression_numpy(boxes, scores, iou_threshold):
    """使用numpy实现的非极大值抑制"""
    if len(boxes) == 0:
        return []
    
    indices = np.argsort(scores)[::-1]
    
    keep = []
    while len(indices) > 0:
        current = indices[0]
        keep.append(current)
        
        if len(indices) == 1:
            break
            
        current_box = boxes[current:current+1]
        other_boxes = boxes[indices[1:]]
        
        ious = compute_iou_numpy(current_box, other_boxes)
        
        indices = indices[1:][ious[0] <= iou_threshold]
    
    return keep


def compute_iou_numpy(boxes1, boxes2):
    """计算两组框之间的IoU"""
    boxes1 = np.expand_dims(boxes1, axis=1)
    boxes2 = np.expand_dims(boxes2, axis=0)
    
    x1 = np.maximum(boxes1[..., 0], boxes2[..., 0])
    y1 = np.maximum(boxes1[..., 1], boxes2[..., 1])
    x2 = np.minimum(boxes1[..., 2], boxes2[..., 2])
    y2 = np.minimum(boxes1[..., 3], boxes2[..., 3])
    
    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    
    area1 = (boxes1[..., 2] - boxes1[..., 0]) * (boxes1[..., 3] - boxes1[..., 1])
    area2 = (boxes2[..., 2] - boxes2[..., 0]) * (boxes2[..., 3] - boxes2[..., 1])
    
    union = area1 + area2 - intersection
    
    iou = intersection / np.maximum(union, 1e-8)
    
    return iou


def draw_detections(image, detections, model_name="YOLO"):
    """在图像上绘制检测结果"""
    logging.info(f"开始绘制检测结果，模型: {model_name}")
    logging.info(f"输入图像形状: {image.shape}")
    logging.info(f"检测结果数量: {len(detections)}")
    
    if len(detections) == 0:
        logging.warning("没有检测结果可绘制!")
        img_with_detections = image.copy()
        cv2.putText(img_with_detections, f"{model_name}: No Detections", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return img_with_detections
    
    img_with_detections = image.copy()
    img_h, img_w = image.shape[:2]
    
    # 生成颜色
    np.random.seed(42)
    colors = np.random.randint(0, 255, (len(COCO_NAMES), 3))
    
    drawn_count = 0
    for i, det in enumerate(detections):
        x1, y1, x2, y2, conf, class_id = det
        
        logging.info(f"  检测{i+1}: 类别{class_id}, 置信度{conf:.3f}, 坐标({x1},{y1},{x2},{y2})")
        
        # 确保坐标在图像范围内
        x1 = max(0, min(int(x1), img_w - 1))
        y1 = max(0, min(int(y1), img_h - 1))
        x2 = max(0, min(int(x2), img_w - 1))
        y2 = max(0, min(int(y2), img_h - 1))
        
        # 检查框的有效性
        if x2 <= x1 or y2 <= y1:
            logging.warning(f"    跳过无效框: ({x1},{y1},{x2},{y2})")
            continue
            
        if class_id < len(COCO_NAMES):
            class_name = COCO_NAMES[class_id]
            color = colors[class_id].tolist()
        else:
            class_name = f"Class_{class_id}"
            color = [255, 0, 0]
            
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
    
    # 在图像左上角添加模型名称和统计
    stats_text = f"{model_name}: {drawn_count} detections"
    cv2.putText(img_with_detections, stats_text, (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    logging.info(f"绘制完成，共绘制{drawn_count}个检测框")
    
    return img_with_detections


class YOLOInference:
    """YOLO模型推理类"""
    
    def __init__(self, model_path, args):
        """
        初始化YOLO模型推理
        :param model_path: 模型文件路径
        """
        self.model_path = model_path
        self.sess = None
        self.input_layout = "NCHW"
        self.initialized = False
        self.args = args
        
    def initialize(self):
        """初始化模型，对应cls_inference.py中的main函数"""
        if self.initialized:
            return True
            
        try:
            # 初始化logging
            init_root_logger("yolo_inference",
                            console_level=logging.INFO,
                            file_level=logging.DEBUG)
            
            # 检查模型文件扩展名
            if self.model_path.endswith('.onnx'):
                print("Loading ONNX model...")
            elif self.model_path.endswith('.hbm'):
                print("Loading HBM model...")
            else:
                print(f"Unknown model format: {self.model_path}")
            
            self.sess = HBRuntime(model=self.model_path)
            self.input_layout = self.args.layout
            self.initialized = True
            
            # 打印模型信息
            print(f"Model type: {getattr(self.sess, 'model_type', 'Unknown')}")
            print(f"Input names: {self.sess.input_names}")
            print(f"Output names: {self.sess.output_names}")
            print(f"Model layout: {getattr(self.sess, 'layout', 'Unknown')}")
            
            logging.info(f"YOLO model initialized successfully with layout: {self.input_layout}")
            return True
        except Exception as e:
            logging.error(f"Failed to initialize YOLO model: {e}")
            return False
    
    def calibration_transformers(self):
        """
        YOLO分割模型校准数据转换器，基于batch_calibration_preprocess.py的逻辑
        处理步骤（针对YOLO 640x640）：
            1. 将短边调整为640，保持长宽比
            2. 中心裁剪到640x640
            3. 转换HWC到CHW
            4. 归一化到[0,1]范围 (除以255.0)
        """
        transformers = [
            ShortSideResizeTransformer(short_size=INPUT_H),  # 640
            CenterCropTransformer(crop_size=INPUT_W),        # 640x640裁剪
            HWC2CHWTransformer(),                           # HWC -> CHW
            ScaleTransformer(scale_value=1.0/255.0),        # 归一化到[0,1]
        ]
        return transformers

    def infer_transformers(self, input_layout="NHWC"):
        """
        根据输入的layout，选择不同的预处理方式,对应preprocess.py中的infer_transformers函数
        :param input_layout: input layout
        :return: 预处理方式
        1. 调整短边到112，使用双线性插值
        2. 中心裁剪到112x112
        3. 转换RGB到NV12
        """
        transformers = [
            ShortSideResizeTransformer(short_size=INPUT_H),
            CenterCropTransformer(crop_size=INPUT_W),
            RGB2NV12Transformer(data_format="HWC"),
        ]
        return transformers
    
    def custom_single_image_data_loader(self, transformers, face_image, imread_mode='opencv'):
        """
        自定义单张图像数据加载器，替代地平线的SingleImageDataLoader
        完全仿照dataloader.py中的SingleImageDataLoader函数实现
        :param transformers: 变换器列表
        :param face_image: 输入图像数据（可以是路径或numpy数组）
        :param imread_mode: 图像读取模式
        :return: 处理后的图像数据
        """
        # 步骤1：处理输入图像，仿照SingleImageDataset.perform()
        if isinstance(face_image, str):
            # 如果是文件路径，按照SingleImageDataset的方式读取
            image_read_method = self._get_image_read_method(imread_mode)
            
            if imread_mode == 'skimage':
                # _get_image_read_method 已经返回 float32 的 numpy 数组，无需再转换
                image = image_read_method(face_image)
            elif imread_mode == 'opencv':
                image = image_read_method(face_image)
                if image is None:
                    raise ValueError(f"Cannot read image from {face_image}")
                image = image.astype(np.uint8)
            elif imread_mode == 'PIL':
                image = image_read_method(face_image)
                image = np.array(image).astype(np.uint8)
            else:
                raise ValueError(
                    f"The image read mode {imread_mode} is invalid. "
                    "Only opencv, skimage and PIL are supported.")
        else:
            # 如果是numpy数组或PIL图像对象，转换为numpy数组
            if hasattr(face_image, 'mode'):  # PIL图像对象
                image = np.array(face_image).astype(np.uint8)
            else:
                # 假设是numpy数组，直接使用
                image = face_image
        
        # 确保 image 是 numpy 数组
        if not isinstance(image, np.ndarray):
            image = np.array(image)
        
        # 步骤2：处理灰度图像，仿照SingleImageDataset.perform()
        if image.ndim != 3:  # 扩展灰度图像为三通道
            image = image[..., np.newaxis]
            image = np.concatenate([image, image, image], axis=-1)
        
        # 步骤3：将图像包装为列表格式，仿照SingleImageDataset.perform()
        data = [image]
        # 步骤4：应用变换器，仿照_TransformDataset.perform()
        for transformer in transformers:
            data[0] = transformer([data[0]])[0]

        # 步骤5：批处理，仿照_BatchDataset.perform()
        # 由于batch_size=1，直接处理单个数据
        data[0] = np.array([data[0]])  # 添加batch维度
        
        # 步骤6：返回处理后的数据，仿照SingleImageDataLoader的返回
        return data[0]  # 返回numpy数组格式
    
    def _get_image_read_method(self, mode):
        """
        获取图像读取方法，仿照dataset.py中的_get_image_read_method函数
        :param mode: 读取模式
        :return: 读取方法
        """
        if mode == 'opencv':
            return lambda x: cv2.imread(x)
        elif mode == 'skimage' or mode == 'caffe':
            import skimage.io
            return lambda x: skimage.img_as_float(skimage.io.imread(x)).astype(np.float32)
        elif mode == 'PIL':
            import PIL.Image
            return lambda x: PIL.Image.open(x)
        else:
            raise ValueError(f"The image read mode {mode} is unsupported. "
                           "Only opencv, skimage, caffe and PIL are supported.")




    def preprocess(self, image_input):
        """
        YOLO图像预处理，基于onnx_pt.py中的ImagePreprocessor类逻辑
        :param image_input: 输入的图像 (numpy array 或 文件路径)
        :return: (预处理后的图像数据, 缩放信息)
        """
        if isinstance(image_input, str):
            # 如果是文件路径，读取图像
            image = cv2.imread(image_input)
            if image is None:
                raise ValueError(f"Cannot read image from {image_input}")
            # 转换为RGB
            image_input = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = image_input
        
        # 记录原始图像尺寸
        orig_h, orig_w = image.shape[:2]
        
        # 使用地平线的数据处理流程进行预处理
        transformers = self.calibration_transformers()
        
        # 使用自定义的单张图像数据加载器
        processed_image = self.custom_single_image_data_loader(transformers, image_input)
        
        # 计算缩放信息（简化版本，假设使用了letterbox预处理）
        scale_info = {
            'x_scale': INPUT_W / orig_w,
            'y_scale': INPUT_H / orig_h,
            'x_shift': 0,
            'y_shift': 0,
            'orig_h': orig_h,
            'orig_w': orig_w
        }
        
        return processed_image, scale_info
    
    def postprocess(self, model_output, scale_info, conf_thres=0.25, iou_thres=0.45):
        """
        YOLO后处理：使用process_yolo_output进行检测框解析
        :param model_output: 模型输出
        :param scale_info: 图像缩放信息
        :param conf_thres: 置信度阈值
        :param iou_thres: NMS IoU阈值
        :return: 检测结果列表
        """
        # 获取第一个输出（通常是检测结果）
        if isinstance(model_output, (list, tuple)):
            yolo_output = model_output[0]
        else:
            yolo_output = model_output
            
        # 使用YOLO后处理函数
        detections = process_yolo_output(yolo_output, scale_info, conf_thres, iou_thres)
        
        return detections
    
    def detect_objects(self, image_input, conf_thres=0.25, iou_thres=0.45):
        """
        检测图像中的对象
        :param image_input: 图像输入（文件路径或numpy数组）
        :param conf_thres: 置信度阈值
        :param iou_thres: NMS IoU阈值
        :return: 检测结果列表
        """
        if not self.initialized:
            if not self.initialize():
                return None
        
        try:
            # 预处理
            processed_image, scale_info = self.preprocess(image_input)
            
            # 推理
            output = self.inference(processed_image)
            
            # 后处理
            detections = self.postprocess(output, scale_info, conf_thres, iou_thres)
            
            return detections
        except Exception as e:
            logging.error(f"Failed to detect objects: {e}")
            return None
    
    def detect_and_draw(self, image_input, output_path=None, conf_thres=0.25, iou_thres=0.45):
        """
        检测对象并绘制结果
        :param image_input: 图像输入
        :param output_path: 输出图像路径
        :param conf_thres: 置信度阈值
        :param iou_thres: NMS IoU阈值
        :return: 绘制后的图像
        """
        # 读取原始图像用于绘制
        if isinstance(image_input, str):
            original_image = cv2.imread(image_input)
        else:
            original_image = image_input
            
        if original_image is None:
            logging.error("Failed to load image")
            return None
        
        # 检测对象
        detections = self.detect_objects(image_input, conf_thres, iou_thres)
        
        if detections is None:
            logging.error("Failed to detect objects")
            return None
        
        # 绘制检测结果
        result_image = draw_detections(original_image, detections, "YOLO")
        
        # 保存结果图像
        if output_path:
            cv2.imwrite(output_path, result_image)
            logging.info(f"Result image saved to: {output_path}")
        
        return result_image
    
    def nv12_split_yuv(self, target_size: Iterable, input_shapes: list,
                    input_data: np.ndarray) -> list:
        width, height = target_size
        image = input_data.flatten()
        y_data = image[:width * height].reshape(input_shapes[0])
        uv_data = image[width * height:].reshape(input_shapes[1])
        return [y_data, uv_data]


    def inference(self, input_data):
        """
        执行推理，对应cls_inference.py中的inference函数
        :param input_data: 输入数据
        :return: 推理结果
        """
        if not self.initialized:
            raise RuntimeError("Model not initialized")
            
        input_names = self.sess.input_names
        output_names = self.sess.output_names
        
        # 构造输入数据
        if isinstance(self.sess.sess, HB_ONNXRuntime):
            print("Using ONNX Runtime for inference")
            feed_data = {input_names[0]: input_data}
            # with open("input_data.txt", "w") as f:
            #     image_data_processed_flat = input_data.flatten()
            #     for i in range(len(image_data_processed_flat)):
            #         f.write(f"{image_data_processed_flat[i]} ")
        else:
            # print("Using HBRuntime for inference") # nv12才需要，否则直接和onnx保持一致
            # # 如果是量化模型，可能需要特殊处理
            # image_data_processed = self.nv12_split_yuv(target_size=self.sess.sess.get_hw(),
            #                             input_shapes=self.sess.sess.input_shapes,
            #                             input_data=input_data)
            # feed_data = dict(zip(input_names, image_data_processed))
            # with open("image_data_processed.txt", "w") as f:
            #     image_data_processed_flat = image_data_processed
            #     for i in range(len(image_data_processed_flat)):
            #         f.write(f"{image_data_processed_flat[i]} ")

            feed_data = {input_names[0]: input_data}
        # 执行推理
        start_time = time.time()
        output = self.sess.run(output_names, feed_data)
        #记录模型推理时间
        print(f"Model inference time: {time.time() - start_time} seconds")
        return output
    
    def cleanup(self):
        """清理资源"""
        self.sess = None
        self.initialized = False


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="YOLO分割模型验证工具")
    parser.add_argument('-m', '--model', type=str, required=True,
                       help='模型文件路径')
    parser.add_argument('-i', '--image', type=str, required=True,
                       help='输入图像路径')
    parser.add_argument('-o', '--output', type=str,
                       help='输出结果图像路径')
    parser.add_argument('-v', '--verbose', action='store_true',
                       help='显示详细信息')
    parser.add_argument('-l', '--layout', type=str, default="NHWC",
                       help='输入布局')
    parser.add_argument('--conf-thres', type=float, default=0.25,
                       help='置信度阈值')
    parser.add_argument('--iou-thres', type=float, default=0.45,
                       help='NMS IoU阈值')
    args = parser.parse_args()
    
    # 创建YOLO推理实例
    yolo_detector = YOLOInference(args.model, args)
    
    # 初始化
    if not yolo_detector.initialize():
        logging.error("Failed to initialize YOLO detector")
        return
    
    # 检测并绘制结果
    logging.info(f"Processing image: {args.image}")
    result_image = yolo_detector.detect_and_draw(
        args.image, 
        args.output, 
        args.conf_thres, 
        args.iou_thres
    )
    
    if result_image is None:
        logging.error("Failed to process image")
        return
    
    # 如果开启详细模式，显示检测信息
    if args.verbose:
        detections = yolo_detector.detect_objects(args.image, args.conf_thres, args.iou_thres)
        if detections:
            logging.info(f"Detected {len(detections)} objects:")
            for i, det in enumerate(detections):
                x1, y1, x2, y2, conf, class_id = det
                class_name = COCO_NAMES[class_id] if class_id < len(COCO_NAMES) else f"Class_{class_id}"
                logging.info(f"  {i+1}: {class_name} ({conf:.3f}) at [{int(x1)}, {int(y1)}, {int(x2)}, {int(y2)}]")
        else:
            logging.info("No objects detected")
    
    logging.info("Detection completed successfully")
    
    # 清理资源
    yolo_detector.cleanup()


if __name__ == '__main__':
    main() 