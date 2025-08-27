#include "yolo_seg.h"
#include "image_processor.h"
#include <iostream>
#include <cstring>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <map>
#include <numeric>


// 内存对齐宏定义（参考官方代码）
#define ALIGN(value, alignment) (((value) + ((alignment) - 1)) & ~((alignment) - 1))
#define ALIGN_32(value) ALIGN(value, 32)

// COCO数据集类别名称定义
const std::vector<std::string> COCO_NAMES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
};

YOLODetector::YOLODetector(const std::string& model_path)
    : model_path_(model_path)
    , packed_dnn_handle_(nullptr)
    , dnn_handle_(nullptr)
    , initialized_(false) {
}

YOLODetector::~YOLODetector() {
    Release();
}

bool YOLODetector::Initialize() {
    if (initialized_) {
        return true;
    }
    
    std::cout << "正在初始化YOLO目标检测模型：" << model_path_ << std::endl;
    
    // Step 1: 加载模型
    const char* model_file_name = model_path_.c_str();
    int ret = hbDNNInitializeFromFiles(&packed_dnn_handle_, &model_file_name, 1);
    if (ret != 0) {
        std::cerr << "加载模型失败，错误代码：" << ret << std::endl;
        return false;
    }
    
    // Step 2: 获取模型名称列表
    const char** model_name_list;
    int model_count = 0;
    ret = hbDNNGetModelNameList(&model_name_list, &model_count, packed_dnn_handle_);
    if (ret != 0 || model_count == 0) {
        std::cerr << "获取模型名称列表失败，错误代码：" << ret << std::endl;
        hbDNNRelease(packed_dnn_handle_);
        return false;
    }
    
    std::cout << "发现 " << model_count << " 个模型" << std::endl;
    
    // Step 3: 获取模型句柄
    ret = hbDNNGetModelHandle(&dnn_handle_, packed_dnn_handle_, model_name_list[0]);
    if (ret != 0) {
        std::cerr << "获取模型句柄失败，错误代码：" << ret << std::endl;
        hbDNNRelease(packed_dnn_handle_);
        return false;
    }
    
    // Step 4: 准备输入张量
    int input_count = 0;
    ret = hbDNNGetInputCount(&input_count, dnn_handle_);
    if (ret != 0) {
        std::cerr << "获取输入数量失败，错误代码：" << ret << std::endl;
        hbDNNRelease(packed_dnn_handle_);
        return false;
    }
    
    input_tensors_.resize(input_count);
    std::cout << "输入张量数量: " << input_count << std::endl;
    for (int i = 0; i < input_count; i++) {
        ret = hbDNNGetInputTensorProperties(&input_tensors_[i].properties, dnn_handle_, i);
        if (ret != 0) {
            std::cerr << "获取输入张量属性失败，索引：" << i << "，错误代码：" << ret << std::endl;
            hbDNNRelease(packed_dnn_handle_);
            return false;
        }
        
        // 为输入张量分配内存
        ret = hbUCPMallocCached(&input_tensors_[i].sysMem, input_tensors_[i].properties.alignedByteSize, 0);
        if (ret != 0) {
            std::cerr << "分配输入张量内存失败，索引：" << i << "，错误代码：" << ret << std::endl;
            hbDNNRelease(packed_dnn_handle_);
            return false;
        }
        
        // 打印输入张量详细信息
        auto& props = input_tensors_[i].properties;
        // std::cout << "输入张量[" << i << "]属性：" << std::endl;
        // std::cout << "  - alignedByteSize: " << props.alignedByteSize << std::endl;
        // std::cout << "  - tensorType: " << props.tensorType << std::endl;
        // std::cout << "  - validShape: ";
        for (int j = 0; j < props.validShape.numDimensions; j++) {
            std::cout << props.validShape.dimensionSize[j];
            if (j < props.validShape.numDimensions - 1) std::cout << "x";
        }
        std::cout << std::endl;
    }
    
    // Step 5: 准备输出张量
    int output_count = 0;
    ret = hbDNNGetOutputCount(&output_count, dnn_handle_);
    if (ret != 0) {
        std::cerr << "获取输出数量失败，错误代码：" << ret << std::endl;
        hbDNNRelease(packed_dnn_handle_);
        return false;
    }
    
    output_tensors_.resize(output_count);
    std::cout << "输出张量数量: " << output_count << std::endl;
    for (int i = 0; i < output_count; i++) {
        ret = hbDNNGetOutputTensorProperties(&output_tensors_[i].properties, dnn_handle_, i);
        if (ret != 0) {
            std::cerr << "获取输出张量属性失败，索引：" << i << "，错误代码：" << ret << std::endl;
            hbDNNRelease(packed_dnn_handle_);
            return false;
        }
        
        // 为输出张量分配内存
        ret = hbUCPMallocCached(&output_tensors_[i].sysMem, output_tensors_[i].properties.alignedByteSize, 0);
        if (ret != 0) {
            std::cerr << "分配输出张量内存失败，索引：" << i << "，错误代码：" << ret << std::endl;
            hbDNNRelease(packed_dnn_handle_);
            return false;
        }
        
        // 打印输出张量详细信息
        auto& props = output_tensors_[i].properties;
        std::cout << "输出张量[" << i << "]属性：" << std::endl;
        std::cout << "  - alignedByteSize: " << props.alignedByteSize << std::endl;
        std::cout << "  - tensorType: " << props.tensorType << std::endl;
        std::cout << "  - validShape: ";
        for (int j = 0; j < props.validShape.numDimensions; j++) {
            std::cout << props.validShape.dimensionSize[j];
            if (j < props.validShape.numDimensions - 1) std::cout << "x";
        }
        std::cout << std::endl;
    }
    
    initialized_ = true;
    std::cout << "YOLO模型初始化成功！" << std::endl;
    std::cout << "输入数量：" << input_count << "，输出数量：" << output_count << std::endl;
    
    return true;
}

bool YOLODetector::DetectObjects(const std::string& image_path, std::vector<Detection>& detections,
                                float conf_thres, float iou_thres) {
    if (!initialized_) {
        std::cerr << "YOLO模型未初始化" << std::endl;
        return false;
    }
    
    // 加载图像
    std::vector<unsigned char> image_data;
    int width, height, channels;
    if (!ImageProcessor::LoadImage(image_path, image_data, width, height, channels)) {
        std::cerr << "加载图像失败：" << image_path << std::endl;
        return false;
    }
    
    return DetectObjects(image_data.data(), width, height, channels, detections, conf_thres, iou_thres);
}

bool YOLODetector::DetectObjects(const unsigned char* image_data, int width, int height, int channels,
                                std::vector<Detection>& detections, float conf_thres, float iou_thres) {
    if (!initialized_) {
        std::cerr << "YOLO模型未初始化" << std::endl;
        return false;
    }
    
    // 预处理图像
    std::vector<float> processed_data;
    ScaleInfo scale_info;
    if (!PreprocessImage(image_data, width, height, channels, processed_data, scale_info)) {
        std::cerr << "图像预处理失败" << std::endl;
        return false;
    }
    
    // 执行推理
    std::vector<std::vector<float>> output_data;
    if (!RunInference(processed_data, output_data)) {
        std::cerr << "模型推理失败" << std::endl;
        return false;
    }
    
    // 后处理
    if (!PostprocessOutput(output_data, scale_info, detections, conf_thres, iou_thres)) {
        std::cerr << "检测结果后处理失败" << std::endl;
        return false;
    }
    
    return true;
}

bool YOLODetector::DetectAndDraw(const std::string& image_path, const std::string& output_path,
                                float conf_thres, float iou_thres) {
    // 加载图像
    cv::Mat image = cv::imread(image_path);
    if (image.empty()) {
        std::cerr << "无法读取图像：" << image_path << std::endl;
        return false;
    }
    
    // 检测对象
    std::vector<Detection> detections;
    if (!DetectObjects(image_path, detections, conf_thres, iou_thres)) {
        return false;
    }
    
    // 绘制检测结果
    cv::Mat result_image = DrawDetections(image, detections, "YOLO");
    
    // 保存结果
    if (!cv::imwrite(output_path, result_image)) {
        std::cerr << "无法保存结果图像：" << output_path << std::endl;
        return false;
    }
    
    return true;
}

cv::Mat YOLODetector::DrawDetections(const cv::Mat& image, const std::vector<Detection>& detections,
                                    const std::string& model_name) {
    cv::Mat result = image.clone();
    
    if (detections.empty()) {
        cv::putText(result, model_name + ": No Detections", cv::Point(10, 30),
                   cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 0, 255), 2);
        return result;
    }
    
    // 生成颜色
    cv::RNG rng(42);  // 固定随机种子
    std::vector<cv::Scalar> colors;
    for (size_t i = 0; i < COCO_NAMES.size(); ++i) {
        colors.push_back(cv::Scalar(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256)));
    }
    
    int drawn_count = 0;
    for (const auto& det : detections) {
        int x1 = static_cast<int>(det.x1);
        int y1 = static_cast<int>(det.y1);
        int x2 = static_cast<int>(det.x2);
        int y2 = static_cast<int>(det.y2);
        
        // 确保坐标在图像范围内
        x1 = std::max(0, std::min(x1, image.cols - 1));
        y1 = std::max(0, std::min(y1, image.rows - 1));
        x2 = std::max(0, std::min(x2, image.cols - 1));
        y2 = std::max(0, std::min(y2, image.rows - 1));
        
        if (x2 <= x1 || y2 <= y1) continue;
        
        // 获取类别名称和颜色
        std::string class_name = "unknown";
        cv::Scalar color = cv::Scalar(255, 0, 0);  // 默认红色
        
        if (det.class_id >= 0 && det.class_id < static_cast<int>(COCO_NAMES.size())) {
            class_name = COCO_NAMES[det.class_id];
            color = colors[det.class_id];
        }
        
        // 绘制边界框
        cv::rectangle(result, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);
        
        // 绘制标签
        std::string label = class_name + ": " + std::to_string(det.confidence).substr(0, 4);
        int baseline = 0;
        cv::Size label_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        
        // 绘制标签背景
        cv::rectangle(result, cv::Point(x1, y1 - label_size.height - 10),
                     cv::Point(x1 + label_size.width, y1), color, -1);
        
        // 绘制标签文本
        cv::putText(result, label, cv::Point(x1, y1 - 5),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
        
        drawn_count++;
    }
    
    // 在图像左上角添加统计信息
    std::string stats_text = model_name + ": " + std::to_string(drawn_count) + " detections";
    cv::putText(result, stats_text, cv::Point(10, 30),
               cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 255, 0), 2);
    
    std::cout << "绘制完成，共绘制" << drawn_count << "个检测框" << std::endl;
    
    return result;
}

void YOLODetector::Release() {
    if (initialized_) {
        // 释放输出张量内存
        for (auto& tensor : output_tensors_) {
            hbUCPFree(&tensor.sysMem);
        }
        output_tensors_.clear();
        
        // 释放输入张量内存
        for (auto& tensor : input_tensors_) {
            hbUCPFree(&tensor.sysMem);
        }
        input_tensors_.clear();
        
        // 释放模型
        if (packed_dnn_handle_) {
            hbDNNRelease(packed_dnn_handle_);
            packed_dnn_handle_ = nullptr;
        }
        
        dnn_handle_ = nullptr;
        initialized_ = false;
        
        std::cout << "YOLO资源已释放" << std::endl;
    }
}

bool YOLODetector::PreprocessImage(const unsigned char* image_data, int width, int height, int channels,
                                  std::vector<float>& processed_data, ScaleInfo& scale_info) {
    // 记录原始尺寸
    scale_info.orig_w = width;
    scale_info.orig_h = height;
    
    std::vector<unsigned char> temp_data;
    
    // Step 1: 转换BGR为RGB（如果需要）
    if (channels == 3) {
        if (!ImageProcessor::BGR2RGB(image_data, width, height, temp_data)) {
            return false;
        }
    } else {
        temp_data.assign(image_data, image_data + width * height * channels);
    }
    
    // Step 2: 短边调整到640（YOLO输入尺寸）
    std::vector<unsigned char> resized_data;
    int resized_width, resized_height;
    if (!ImageProcessor::ShortSideResize(temp_data.data(), width, height, channels, 
                                        INPUT_WIDTH, resized_data, resized_width, resized_height)) {
        return false;
    }
    
    // Step 3: 中心裁剪到640x640
    std::vector<unsigned char> cropped_data;
    if (!ImageProcessor::CenterCrop(resized_data.data(), resized_width, resized_height, channels,
                                   INPUT_WIDTH, INPUT_HEIGHT, cropped_data)) {
        return false;
    }
    
    // 计算缩放信息（简化版，实际应该基于letterbox预处理）
    scale_info.x_scale = static_cast<float>(INPUT_WIDTH) / width;
    scale_info.y_scale = static_cast<float>(INPUT_HEIGHT) / height;
    scale_info.x_shift = 0;
    scale_info.y_shift = 0;
    
    // Step 4: HWC2CHW转换并转为float32，同时归一化到[0,1]
    if (!ImageProcessor::HWC2CHWFloat32(cropped_data.data(), INPUT_WIDTH, INPUT_HEIGHT, channels, processed_data)) {
        return false;
    }
    
    // 归一化到[0,1]范围（除以255）
    for (auto& val : processed_data) {
        val /= 255.0f;
    }
    
    std::cout << "YOLO图像预处理完成：" << width << "x" << height << " -> " 
              << INPUT_WIDTH << "x" << INPUT_HEIGHT << "x" << channels 
              << " (CHW格式，float32)" << std::endl;
    
    return true;
}

bool YOLODetector::RunInference(const std::vector<float>& input_data, 
                               std::vector<std::vector<float>>& output_data) {
    // 准备输入数据
    int required_input_size = input_tensors_[0].properties.alignedByteSize;
    int actual_input_size = input_data.size() * sizeof(float);
    
    std::cout << "模型期望输入大小：" << required_input_size << " 字节" << std::endl;
    std::cout << "实际输入数据大小：" << actual_input_size << " 字节" << std::endl;
    
    // 复制输入数据
    std::memset(input_tensors_[0].sysMem.virAddr, 0, required_input_size);
    float* tensor_ptr = reinterpret_cast<float*>(input_tensors_[0].sysMem.virAddr);
    int copy_elements = std::min(static_cast<int>(input_data.size()), required_input_size / static_cast<int>(sizeof(float)));
    std::memcpy(tensor_ptr, input_data.data(), copy_elements * sizeof(float));
    
    // 刷新输入缓存
    int ret = hbUCPMemFlush(&input_tensors_[0].sysMem, HB_SYS_MEM_CACHE_INVALIDATE);
    if (ret != 0) {
        std::cerr << "刷新输入缓存失败，错误代码：" << ret << std::endl;
        return false;
    }
    
    // 创建并执行推理任务
    hbUCPTaskHandle_t task_handle = nullptr;
    auto start_time = std::chrono::high_resolution_clock::now();
    
    ret = hbDNNInferV2(&task_handle, output_tensors_.data(), input_tensors_.data(), dnn_handle_);
    if (ret != 0) {
        std::cerr << "创建推理任务失败，错误代码：" << ret << std::endl;
        return false;
    }
    
    hbUCPSchedParam infer_sched_param;
    HB_UCP_INITIALIZE_SCHED_PARAM(&infer_sched_param);
    ret = hbUCPSubmitTask(task_handle, &infer_sched_param);
    if (ret != 0) {
        std::cerr << "提交推理任务失败，错误代码：" << ret << std::endl;
        hbUCPReleaseTask(task_handle);
        return false;
    }
    
    ret = hbUCPWaitTaskDone(task_handle, 0);
    if (ret != 0) {
        std::cerr << "等待推理任务完成失败，错误代码：" << ret << std::endl;
        hbUCPReleaseTask(task_handle);
        return false;
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    std::cout << "YOLO模型推理时间：" << duration.count() << " ms" << std::endl;
    
    // 刷新输出缓存并提取数据
    output_data.resize(output_tensors_.size());
    for (size_t i = 0; i < output_tensors_.size(); ++i) {
        ret = hbUCPMemFlush(&output_tensors_[i].sysMem, HB_SYS_MEM_CACHE_INVALIDATE);
        if (ret != 0) {
            std::cerr << "刷新输出缓存失败，错误代码：" << ret << std::endl;
            hbUCPReleaseTask(task_handle);
            return false;
        }
        
        // 提取输出数据
        float* output_ptr = reinterpret_cast<float*>(output_tensors_[i].sysMem.virAddr);
        int output_size = output_tensors_[i].properties.alignedByteSize / sizeof(float);
        output_data[i].assign(output_ptr, output_ptr + output_size);
        
        std::cout << "输出张量[" << i << "]大小: " << output_data[i].size() << " 元素" << std::endl;
    }
    
    hbUCPReleaseTask(task_handle);
    return true;
}

bool YOLODetector::PostprocessOutput(const std::vector<std::vector<float>>& output_data,
                                    const ScaleInfo& scale_info, std::vector<Detection>& detections,
                                    float conf_thres, float iou_thres) {
    if (output_data.empty()) {
        return false;
    }
    
    // 获取第一个输出（通常是检测结果）
    const auto& yolo_output = output_data[0];
    
    std::cout << "开始处理YOLO输出，数据大小: " << yolo_output.size() << std::endl;
    
    // YOLOv8分割模型输出格式: (116, 8400)
    // 116 = 4(坐标) + 80(类别) + 32(分割掩码)
    // 数据排列可能是CHW格式：前8400个是cx，接下来8400个是cy，依此类推
    const int num_classes = 80;
    const int num_coords = 4;
    const int detection_features = num_coords + num_classes;  // 84 (检测相关特征)
    const int total_features = 116;  // 总特征数（包含分割掩码）
    const int num_anchors = 8400;  // 固定的锚点数量
    
    std::cout << "检测参数: 类别数=" << num_classes << ", 检测特征数=" << detection_features 
              << ", 总特征数=" << total_features << ", 锚点数=" << num_anchors << std::endl;
    
    if (yolo_output.size() != total_features * num_anchors) {
        std::cerr << "无效的输出尺寸，期望: " << total_features * num_anchors 
                  << ", 实际: " << yolo_output.size() << std::endl;
        return false;
    }
    
    std::vector<std::vector<float>> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;
    
    // 解析YOLO输出 - 假设数据是CHW格式（特征优先）
    for (int i = 0; i < num_anchors; ++i) {
        // 提取坐标（CHW格式：每个特征的所有锚点连续存储）
        float cx = yolo_output[0 * num_anchors + i];  // 第0个特征的第i个锚点
        float cy = yolo_output[1 * num_anchors + i];  // 第1个特征的第i个锚点
        float w  = yolo_output[2 * num_anchors + i];  // 第2个特征的第i个锚点
        float h  = yolo_output[3 * num_anchors + i];  // 第3个特征的第i个锚点
        
        // 提取类别置信度（第4-83个特征）
        float max_score = 0.0f;
        int best_class = -1;
        
        for (int c = 0; c < num_classes; ++c) {
            int feature_idx = num_coords + c;  // 特征索引 4, 5, 6, ..., 83
            float score = yolo_output[feature_idx * num_anchors + i];
            if (score > max_score) {
                max_score = score;
                best_class = c;
            }
        }
        
        // 应用置信度阈值
        if (max_score > conf_thres && best_class >= 0) {
            // 转换坐标格式：从中心点格式到左上右下格式
            float x1 = cx - w / 2.0f;
            float y1 = cy - h / 2.0f;
            float x2 = cx + w / 2.0f;
            float y2 = cy + h / 2.0f;
            
            // 坐标转换回原始图像尺寸
            x1 = x1 / scale_info.x_scale;
            y1 = y1 / scale_info.y_scale;
            x2 = x2 / scale_info.x_scale;
            y2 = y2 / scale_info.y_scale;
            
            // 限制在原始图像范围内
            x1 = std::max(0.0f, std::min(x1, static_cast<float>(scale_info.orig_w - 1)));
            y1 = std::max(0.0f, std::min(y1, static_cast<float>(scale_info.orig_h - 1)));
            x2 = std::max(0.0f, std::min(x2, static_cast<float>(scale_info.orig_w - 1)));
            y2 = std::max(0.0f, std::min(y2, static_cast<float>(scale_info.orig_h - 1)));
            
            // 验证边界框的有效性
            if (x2 > x1 && y2 > y1) {
                boxes.push_back({x1, y1, x2, y2});
                scores.push_back(max_score);
                class_ids.push_back(best_class);
            }
        }
    }
    
    std::cout << "阈值过滤后候选框数量: " << boxes.size() << std::endl;
    
    if (boxes.empty()) {
        std::cout << "没有满足置信度阈值的检测结果" << std::endl;
        return true;
    }
    
    // 执行非极大值抑制
    std::vector<int> keep_indices = NonMaxSuppression(boxes, scores, iou_thres);
    
    std::cout << "NMS后保留框数量: " << keep_indices.size() << std::endl;
    
    // 构建最终检测结果
    detections.clear();
    for (int idx : keep_indices) {
        detections.emplace_back(boxes[idx][0], boxes[idx][1], boxes[idx][2], boxes[idx][3],
                               scores[idx], class_ids[idx]);
    }
    
    return true;
}

std::vector<int> YOLODetector::NonMaxSuppression(const std::vector<std::vector<float>>& boxes,
                                                const std::vector<float>& scores, 
                                                float iou_threshold) {
    if (boxes.empty()) {
        return {};
    }
    
    // 创建索引并按置信度降序排序
    std::vector<int> indices(boxes.size());
    std::iota(indices.begin(), indices.end(), 0);
    
    std::sort(indices.begin(), indices.end(), [&scores](int i, int j) {
        return scores[i] > scores[j];
    });
    
    std::vector<int> keep;
    while (!indices.empty()) {
        int current = indices[0];
        keep.push_back(current);
        
        if (indices.size() == 1) break;
        
        // 计算与其他框的IoU
        std::vector<int> remaining;
        for (size_t i = 1; i < indices.size(); ++i) {
            int other = indices[i];
            float iou = ComputeIoU(boxes[current], boxes[other]);
            if (iou <= iou_threshold) {
                remaining.push_back(other);
            }
        }
        
        indices = remaining;
    }
    
    return keep;
}

float YOLODetector::ComputeIoU(const std::vector<float>& box1, const std::vector<float>& box2) {
    float x1 = std::max(box1[0], box2[0]);
    float y1 = std::max(box1[1], box2[1]);
    float x2 = std::min(box1[2], box2[2]);
    float y2 = std::min(box1[3], box2[3]);
    
    if (x2 <= x1 || y2 <= y1) {
        return 0.0f;
    }
    
    float intersection = (x2 - x1) * (y2 - y1);
    float area1 = (box1[2] - box1[0]) * (box1[3] - box1[1]);
    float area2 = (box2[2] - box2[0]) * (box2[3] - box2[1]);
    float union_area = area1 + area2 - intersection;
    
    return intersection / std::max(union_area, 1e-8f);
} 