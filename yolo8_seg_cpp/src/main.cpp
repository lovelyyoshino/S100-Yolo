#include <iostream>
#include <string>
#include <vector>
#include <iomanip>
#include "yolo_seg.h"

void printUsage(const char* program_name) {
    std::cout << "用法：" << std::endl;
    std::cout << "  # YOLO目标检测" << std::endl;
    std::cout << "  " << program_name << " -m model.hbm -i image.jpg" << std::endl;
    std::cout << std::endl;
    std::cout << "  # YOLO目标检测并保存结果图像" << std::endl;
    std::cout << "  " << program_name << " -m model.hbm -i image.jpg -o output.jpg" << std::endl;
    std::cout << std::endl;
    std::cout << "参数说明：" << std::endl;
    std::cout << "  -m, --model      模型文件路径 (.hbm格式)" << std::endl;
    std::cout << "  -i, --image      输入图像路径" << std::endl;
    std::cout << "  -o, --output     输出图像路径" << std::endl;
    std::cout << "  -v, --verbose    显示详细信息" << std::endl;
    std::cout << "  --conf-thres     置信度阈值 (默认: 0.25)" << std::endl;
    std::cout << "  --iou-thres      NMS IoU阈值 (默认: 0.45)" << std::endl;
    std::cout << "  -h, --help       显示帮助信息" << std::endl;
}

int main(int argc, char* argv[]) {
    std::string model_path;
    std::string image_path;
    std::string output_path;
    // bool verbose = false;
    float conf_thres = 0.25f;
    float iou_thres = 0.45f;
    
    // 解析命令行参数
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "-m" || arg == "--model") {
            if (i + 1 < argc) {
                model_path = argv[++i];
            } else {
                std::cerr << "错误：-m 选项需要指定模型文件路径" << std::endl;
                return 1;
            }
        } else if (arg == "-i" || arg == "--image") {
            if (i + 1 < argc) {
                image_path = argv[++i];
            } else {
                std::cerr << "错误：-i 选项需要指定图像文件路径" << std::endl;
                return 1;
            }
        } else if (arg == "-o" || arg == "--output") {
            if (i + 1 < argc) {
                output_path = argv[++i];
            } else {
                std::cerr << "错误：-o 选项需要指定输出图像文件路径" << std::endl;
                return 1;
            }
        // } else if (arg == "-v" || arg == "--verbose") {
        //     verbose = true;
        } else if (arg == "--conf-thres") {
            if (i + 1 < argc) {
                conf_thres = std::stof(argv[++i]);
            } else {
                std::cerr << "错误：--conf-thres 选项需要指定置信度阈值" << std::endl;
                return 1;
            }
        } else if (arg == "--iou-thres") {
            if (i + 1 < argc) {
                iou_thres = std::stof(argv[++i]);
            } else {
                std::cerr << "错误：--iou-thres 选项需要指定IoU阈值" << std::endl;
                return 1;
            }
        } else {
            std::cerr << "错误：未知选项 " << arg << std::endl;
            printUsage(argv[0]);
            return 1;
        }
    }
    
    // 检查必需参数
    if (model_path.empty()) {
        std::cerr << "错误：未指定模型文件路径，请使用 -m 选项" << std::endl;
        printUsage(argv[0]);
        return 1;
    }
    
    if (image_path.empty()) {
        std::cerr << "错误：未指定输入图像路径，请使用 -i 选项" << std::endl;
        printUsage(argv[0]);
        return 1;
    }
    
    std::cout << "========================================" << std::endl;
    std::cout << "       S100 YOLO目标检测工具 v1.0" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << std::endl;
    
    // 创建YOLO检测器实例
    YOLODetector detector(model_path);
    
    // 初始化模型
    if (!detector.Initialize()) {
        std::cerr << "错误：模型初始化失败" << std::endl;
        return 1;
    }
    
    std::cout << "模型加载成功！开始处理..." << std::endl;
    std::cout << "置信度阈值: " << conf_thres << std::endl;
    std::cout << "NMS IoU阈值: " << iou_thres << std::endl;
    std::cout << std::endl;
    
    try {
        // 检测对象
        std::cout << "正在处理图像：" << image_path << std::endl;
        std::vector<Detection> detections;
        
        if (!detector.DetectObjects(image_path, detections, conf_thres, iou_thres)) {
            std::cerr << "错误：检测失败" << std::endl;
            return 1;
        }
        
        std::cout << "检测完成！检测到 " << detections.size() << " 个对象" << std::endl;
        
        // 显示检测结果
        if (detections.empty()) {
            std::cout << "没有检测到任何对象" << std::endl;
        } else {
            std::cout << std::endl;
            std::cout << "检测结果：" << std::endl;
            for (size_t i = 0; i < detections.size(); ++i) {
                const auto& det = detections[i];
                std::string class_name = "unknown";
                
                if (det.class_id >= 0 && det.class_id < static_cast<int>(COCO_NAMES.size())) {
                    class_name = COCO_NAMES[det.class_id];
                }
                
                std::cout << "  " << (i + 1) << ": " << class_name 
                         << " (" << std::fixed << std::setprecision(3) << det.confidence << ") "
                         << "at [" << static_cast<int>(det.x1) << ", " << static_cast<int>(det.y1) 
                         << ", " << static_cast<int>(det.x2) << ", " << static_cast<int>(det.y2) << "]" << std::endl;
            }
        }
        
        // 保存可视化结果
        if (!output_path.empty()) {
            std::cout << std::endl;
            std::cout << "正在保存结果图像..." << std::endl;
            
            if (detector.DetectAndDraw(image_path, output_path, conf_thres, iou_thres)) {
                std::cout << "结果图像已保存至：" << output_path << std::endl;
            } else {
                std::cerr << "错误：保存结果图像失败" << std::endl;
                return 1;
            }
        } else if (!detections.empty()) {
            std::cout << std::endl;
            std::cout << "提示：使用 -o 选项可保存带检测框的结果图像" << std::endl;
        }
        
        // // 详细信息
        // if (verbose && !detections.empty()) {
        //     std::cout << std::endl;
        //     std::cout << "详细检测信息：" << std::endl;
        //     std::cout << "置信度分布：" << std::endl;
            
        //     float max_conf = 0.0f, min_conf = 1.0f, sum_conf = 0.0f;
        //     for (const auto& det : detections) {
        //         max_conf = std::max(max_conf, det.confidence);
        //         min_conf = std::min(min_conf, det.confidence);
        //         sum_conf += det.confidence;
        //     }
            
        //     std::cout << "  - 最高置信度: " << std::fixed << std::setprecision(3) << max_conf << std::endl;
        //     std::cout << "  - 最低置信度: " << std::fixed << std::setprecision(3) << min_conf << std::endl;
        //     std::cout << "  - 平均置信度: " << std::fixed << std::setprecision(3) << (sum_conf / detections.size()) << std::endl;
            
        //     // 统计各类别数量
        //     std::map<int, int> class_counts;
        //     for (const auto& det : detections) {
        //         class_counts[det.class_id]++;
        //     }
            
        //     std::cout << "类别统计：" << std::endl;
        //     for (const auto& pair : class_counts) {
        //         std::string class_name = "unknown";
        //         if (pair.first >= 0 && pair.first < static_cast<int>(COCO_NAMES.size())) {
        //             class_name = COCO_NAMES[pair.first];
        //         }
        //         std::cout << "  - " << class_name << ": " << pair.second << " 个" << std::endl;
        //     }
        // }
        
    } catch (const std::exception& e) {
        std::cerr << "错误：" << e.what() << std::endl;
        return 1;
    }
    
    std::cout << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "处理完成！" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << std::endl;
    
    return 0;
} 