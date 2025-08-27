#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2023 Horizon Robotics.All Rights Reserved.
#
# The material in this file is confidential and contains trade secrets
# of Horizon Robotics Inc. This is proprietary information owned by
# Horizon Robotics Inc. No part of this work may be disclosed,
# reproduced, copied, transmitted, or used in any way for any purpose,
# without the express written permission of Horizon Robotics Inc.

import os
import argparse
import numpy as np
from pathlib import Path
import glob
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


class BatchCalibrationPreprocessor:
    """批量校准数据预处理器"""
    
    def __init__(self, args):
        self.src_dir = args.src_dir
        self.dst_dir = args.dst_dir
        self.pic_ext = args.pic_ext
        self.read_mode = args.read_mode
        self.cal_img_num = args.cal_img_num
        
        # 处理saved_data_type参数，与data_preprocess.py保持一致
        if not args.saved_data_type:
            print(
                '\033[1;33mWarning\033[0m please note that the data type is now determined by the name of the folder suffix'  # noqa
            )
            print(
                '\033[1;33mWarning\033[0m if you need to set it explicitly, please configure the value of saved_data_type in the preprocess shell script'  # noqa
            )
            self.saved_data_type = 'float32' if self.dst_dir.endswith("_f32") else 'uint8'
        else:
            self.saved_data_type = args.saved_data_type
        
        # 图像处理参数
        self.short_size = 640  # 修改为YOLO输入尺寸
        self.crop_size = 640   # 修改为YOLO输入尺寸
        self.model_input_height = 640  # 修改为YOLO输入尺寸
        self.model_input_width = 640   # 修改为YOLO输入尺寸
        
        # 创建输出目录
        self.output_dir = Path(self.dst_dir) / "calibration_data_rgb"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"源目录: {self.src_dir}")
        print(f"目标目录: {self.output_dir}")
        print(f"图片扩展名: {self.pic_ext}")
        print(f"读取模式: {self.read_mode}")
        print(f"校准图像数量: {self.cal_img_num}")
        print(f"保存数据类型: {self.saved_data_type}")
    
    def calibration_transformers(self):
        """
        YOLO分割模型校准数据转换器
        处理步骤(基于onnx_pt.py的预处理逻辑):
            1. 将短边调整为640，保持长宽比
            2. 执行640x640的中心裁剪
            3. 转换HWC到CHW
            4. 归一化像素值到[0,1]范围 (除以255.0)
        """
        transformers = [
            ShortSideResizeTransformer(short_size=self.crop_size),  # 640
            CenterCropTransformer(crop_size=self.crop_size),        # 640x640裁剪
            HWC2CHWTransformer(),                                   # HWC -> CHW
            ScaleTransformer(scale_value=1.0/255.0),               # 归一化到[0,1]
        ]
        return transformers
    
    def get_image_files(self):
        """获取图像文件列表"""
        image_files = []
        
        # 支持多种图像格式
        extensions = self.pic_ext.split(',') if ',' in self.pic_ext else [self.pic_ext]
        
        for ext in extensions:
            ext = ext.strip()
            if not ext.startswith('.'):
                ext = '.' + ext
            
            pattern = os.path.join(self.src_dir, f"**/*{ext}")
            files = glob.glob(pattern, recursive=True)
            image_files.extend(files)
        
        # 排序并限制数量
        image_files.sort()
        if self.cal_img_num > 0:
            image_files = image_files[:self.cal_img_num]
        
        print(f"找到 {len(image_files)} 个图像文件")
        return image_files
    
    def process_single_image(self, image_path):
        """处理单个图像"""
        try:
            # 与data_preprocess.py保持一致的处理方式
            transformers = self.calibration_transformers()
            
            # 使用SingleImageDataset加载图像
            image = SingleImageDataset(image_path=image_path,
                                     imread_mode=self.read_mode).perform()
            
            # 应用变换器
            for trans in transformers:
                image = trans(image)
            
            return image
            
        except Exception as e:
            print(f"处理图像 {image_path} 时出错: {e}")
            return None
    
    def save_processed_data(self, data, original_path, index):
        """保存处理后的数据"""
        if data is None:
            return False
        
        # 生成输出文件名，与data_preprocess.py完全一致
        filename = os.path.basename(original_path)
        short_name, _ext = os.path.splitext(filename)
        pic_name = os.path.join(str(self.output_dir), short_name + self.pic_ext + '.npy')
        
        try:
            # 根据saved_data_type确定数据类型，与data_preprocess.py保持一致
            dtype = np.float32 if self.saved_data_type == 'float32' else np.uint8
            np.save(pic_name, data[0].astype(dtype))
            
            print("write:", pic_name)
            return True
            
        except Exception as e:
            print(f"保存数据时出错: {e}")
            return False
    
    def process_batch(self):
        """批量处理图像"""
        image_files = self.get_image_files()
        
        if not image_files:
            print("没有找到图像文件")
            return
        
        success_count = 0
        
        print("开始批量处理...")
        for i, image_path in enumerate(tqdm(image_files, desc="处理图像")):
            # 处理图像
            processed_data = self.process_single_image(image_path)
            
            # 保存处理后的数据
            if self.save_processed_data(processed_data, image_path, i):
                success_count += 1
        
        print(f"处理完成! 成功处理 {success_count}/{len(image_files)} 个图像")
        print(f"输出目录: {self.output_dir}")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="批量图像校准数据预处理")
    
    parser.add_argument(
        '--src_dir',
        type=str,
        required=True,
        help='源图像目录路径'
    )
    
    parser.add_argument(
        '--dst_dir',
        type=str,
        required=True,
        help='目标输出目录路径'
    )
    
    parser.add_argument(
        '--pic_ext',
        type=str,
        default='jpg,jpeg,png,bmp',
        help='图片文件扩展名，多个用逗号分隔 (默认: jpg,jpeg,png,bmp)'
    )
    
    parser.add_argument(
        '--read_mode',
        type=str,
        choices=['opencv', 'skimage', 'PIL'],
        default='PIL',
        help='图像读取模式 (默认: PIL)'
    )
    
    parser.add_argument(
        '--cal_img_num',
        type=int,
        default=0,
        help='校准图像数量，0表示处理所有图像 (默认: 0)'
    )
    
    parser.add_argument(
        '--saved_data_type',
        required=False,
        type=str,
        choices=['float32', 'uint8'],
        help='calibration data binary file save type'
    )
    
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()
    
    # 验证输入参数
    if not os.path.exists(args.src_dir):
        print(f"错误: 源目录不存在: {args.src_dir}")
        return
    
    if not os.path.isdir(args.src_dir):
        print(f"错误: 源路径不是目录: {args.src_dir}")
        return
    
    # 创建预处理器并执行批量处理
    preprocessor = BatchCalibrationPreprocessor(args)
    preprocessor.process_batch()


if __name__ == "__main__":
    main() 