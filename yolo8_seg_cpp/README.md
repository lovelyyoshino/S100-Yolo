# YOLO目标检测Python模块

基于Horizon BPU的高性能YOLO目标检测Python模块，使用C++后端实现。

## 功能特性

- ✅ 支持 `.hbm` 格式的地平线YOLO分割模型文件
- ✅ 高性能C++后端，Python友好接口
- ✅ 支持图像文件和numpy数组输入
- ✅ 目标检测和边界框绘制
- ✅ 自动图像预处理（640x640 resize、裁剪、格式转换）
- ✅ 可视化结果输出和保存
- ✅ 支持COCO 80类目标检测
- ✅ 可配置置信度和NMS阈值
- ✅ 详细的日志和错误处理

## 系统要求

- Linux ARM64 系统（如地平线RDK系列开发板）
- Python 3.6+
- OpenCV（必需，用于图像处理和可视化）
- NumPy
- pybind11
- 地平线BPU运行时库

## 构建步骤

### 1. 安装依赖

```bash
# 安装Python依赖
pip install numpy opencv-python pybind11

# 确保地平线BPU库已安装
# 通常在 /usr/hobot/lib/ 目录下
```

### 2. 构建Python模块

```bash
# 进入项目目录
cd yolo8_seg_cpp

# 给构建脚本执行权限
chmod +x build_python.sh

# 执行构建
./build_python.sh
```

构建成功后会生成 `libyolodetector.so` 文件。

### 3. 验证安装

```bash
python3 -c "import libyolodetector; print('YOLO检测模块导入成功')"
```

## 使用方法

### C++ 命令行接口

```bash
# 编译C++程序
bash build.sh
cd build_arm

# YOLO目标检测
./yolo_seg_s100 -m yolov8s-seg.hbm -i test_image.jpg

# 检测并保存可视化结果
./yolo_seg_s100 -m yolov8s-seg.hbm -i test_image.jpg -o result.jpg

# 自定义阈值检测
./yolo_seg_s100 -m yolov8s-seg.hbm -i test_image.jpg -o result.jpg --conf-thres 0.3 --iou-thres 0.5

# 显示详细检测信息
./yolo_seg_s100 -m yolov8s-seg.hbm -i test_image.jpg -o result.jpg -v
```

### Python API接口

```python
import libyolodetector
import cv2
import numpy as np

# 创建YOLO检测器
detector = libyolodetector.YOLODetector("path/to/yolo_model.hbm")

# 初始化检测器
if not detector.initialize():
    print("检测器初始化失败")
    exit(1)

# 从文件检测对象
success, detections = detector.detect_objects("test_image.jpg", conf_thres=0.25, iou_thres=0.45)

if success:
    print(f"检测到 {len(detections)} 个对象:")
    for i, det in enumerate(detections):
        class_name = libyolodetector.COCO_NAMES[det.class_id] if det.class_id < len(libyolodetector.COCO_NAMES) else "unknown"
        print(f"  {i+1}: {class_name} ({det.confidence:.3f}) at [{int(det.x1)}, {int(det.y1)}, {int(det.x2)}, {int(det.y2)}]")

# 检测并保存可视化结果
detector.detect_and_draw("test_image.jpg", "result_with_boxes.jpg")

# 从numpy数组检测
image = cv2.imread("test_image.jpg")
h, w, c = image.shape
detections = detector.detect_objects_from_array(image, w, h, c)

# 释放资源
detector.release()
```

### 参数说明

- `-m, --model`: YOLO模型文件路径 (.hbm格式)
- `-i, --image`: 输入图像路径
- `-o, --output`: 输出图像路径（带检测框）
- `-v, --verbose`: 显示详细检测信息
- `--conf-thres`: 置信度阈值 (默认: 0.25)
- `--iou-thres`: NMS IoU阈值 (默认: 0.45)

## 模型支持

- 支持YOLOv8分割模型(.hbm格式)
- 输入尺寸：640x640
- 支持COCO 80类目标检测
- 自动进行letterbox预处理

## 性能优化

- 使用地平线BPU硬件加速
- C++后端高效实现
- 优化的图像预处理流水线
- 智能内存管理

## 故障排除

1. **模块导入失败**：检查地平线BPU库是否正确安装
2. **检测结果为空**：尝试降低置信度阈值
3. **编译失败**：确保OpenCV和pybind11已正确安装
4. **推理速度慢**：检查BPU驱动是否正确加载