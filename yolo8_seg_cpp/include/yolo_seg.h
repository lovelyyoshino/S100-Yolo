#ifndef YOLO_DETECTOR_H
#define YOLO_DETECTOR_H

#include <vector>
#include <string>
#include <memory>
#include <opencv2/opencv.hpp>
#include "hobot/dnn/hb_dnn.h"
#include "hobot/hb_ucp.h"

// 检测结果结构体
struct Detection {
    float x1, y1, x2, y2;  // 边界框坐标
    float confidence;      // 置信度
    int class_id;         // 类别ID
    
    Detection(float x1, float y1, float x2, float y2, float conf, int cls)
        : x1(x1), y1(y1), x2(x2), y2(y2), confidence(conf), class_id(cls) {}
};

// 缩放信息结构体
struct ScaleInfo {
    float x_scale, y_scale;
    float x_shift, y_shift;
    int orig_w, orig_h;
    
    ScaleInfo() : x_scale(1.0f), y_scale(1.0f), x_shift(0), y_shift(0), orig_w(640), orig_h(640) {}
};

// COCO数据集类别名称
extern const std::vector<std::string> COCO_NAMES;

/**
 * @brief YOLO目标检测器类，用于加载模型并进行目标检测
 */
class YOLODetector {
public:
    /**
     * @brief 构造函数
     * @param model_path 模型文件路径(.hbm格式)
     */
    explicit YOLODetector(const std::string& model_path);
    
    /**
     * @brief 析构函数
     */
    ~YOLODetector();
    
    /**
     * @brief 初始化模型
     * @return true 初始化成功，false 初始化失败
     */
    bool Initialize();
    
    /**
     * @brief 检测图像中的对象
     * @param image_path 图像文件路径
     * @param detections 输出的检测结果
     * @param conf_thres 置信度阈值
     * @param iou_thres IoU阈值
     * @return true 成功，false 失败
     */
    bool DetectObjects(const std::string& image_path, std::vector<Detection>& detections,
                      float conf_thres = 0.25f, float iou_thres = 0.45f);
    
    /**
     * @brief 从内存中的图像数据检测对象
     * @param image_data 图像数据指针
     * @param width 图像宽度
     * @param height 图像高度
     * @param channels 图像通道数
     * @param detections 输出的检测结果
     * @param conf_thres 置信度阈值
     * @param iou_thres IoU阈值
     * @return true 成功，false 失败
     */
    bool DetectObjects(const unsigned char* image_data, int width, int height, int channels,
                      std::vector<Detection>& detections, float conf_thres = 0.25f, 
                      float iou_thres = 0.45f);
    
    /**
     * @brief 检测并绘制结果
     * @param image_path 输入图像路径
     * @param output_path 输出图像路径
     * @param conf_thres 置信度阈值
     * @param iou_thres IoU阈值
     * @return true 成功，false 失败
     */
    bool DetectAndDraw(const std::string& image_path, const std::string& output_path,
                      float conf_thres = 0.25f, float iou_thres = 0.45f);
    
    /**
     * @brief 在图像上绘制检测结果
     * @param image 输入图像
     * @param detections 检测结果
     * @param model_name 模型名称
     * @return 绘制后的图像
     */
    static cv::Mat DrawDetections(const cv::Mat& image, const std::vector<Detection>& detections,
                                 const std::string& model_name = "YOLO");
    
    /**
     * @brief 释放资源
     */
    void Release();
    
    /**
     * @brief 检查是否已初始化
     * @return true 已初始化，false 未初始化
     */
    bool IsInitialized() const { return initialized_; }

private:
    // 模型相关
    std::string model_path_;
    hbDNNPackedHandle_t packed_dnn_handle_;
    hbDNNHandle_t dnn_handle_;
    bool initialized_;
    
    // 输入输出张量
    std::vector<hbDNNTensor> input_tensors_;
    std::vector<hbDNNTensor> output_tensors_;
    
    // 模型参数
    static const int INPUT_WIDTH = 640;
    static const int INPUT_HEIGHT = 640;
    static const int INPUT_CHANNELS = 3;
    
    /**
     * @brief 预处理输入图像
     * @param image_data 原始图像数据
     * @param width 图像宽度
     * @param height 图像高度
     * @param channels 图像通道数
     * @param processed_data 预处理后的数据
     * @param scale_info 输出的缩放信息
     * @return true 成功，false 失败
     */
    bool PreprocessImage(const unsigned char* image_data, int width, int height, int channels,
                        std::vector<float>& processed_data, ScaleInfo& scale_info);
    
    /**
     * @brief 执行模型推理
     * @param input_data 输入数据
     * @param output_data 输出数据
     * @return true 成功，false 失败
     */
    bool RunInference(const std::vector<float>& input_data, std::vector<std::vector<float>>& output_data);
    
    /**
     * @brief 后处理模型输出，获取检测结果
     * @param output_data 模型原始输出
     * @param scale_info 缩放信息
     * @param detections 输出的检测结果
     * @param conf_thres 置信度阈值
     * @param iou_thres IoU阈值
     * @return true 成功，false 失败
     */
    bool PostprocessOutput(const std::vector<std::vector<float>>& output_data, 
                          const ScaleInfo& scale_info, std::vector<Detection>& detections,
                          float conf_thres, float iou_thres);
    
    /**
     * @brief 非极大值抑制
     * @param boxes 边界框
     * @param scores 置信度
     * @param iou_threshold IoU阈值
     * @return 保留的索引
     */
    static std::vector<int> NonMaxSuppression(const std::vector<std::vector<float>>& boxes,
                                             const std::vector<float>& scores, 
                                             float iou_threshold);
    
    /**
     * @brief 计算两个框的IoU
     * @param box1 第一个框 [x1, y1, x2, y2]
     * @param box2 第二个框 [x1, y1, x2, y2]
     * @return IoU值
     */
    static float ComputeIoU(const std::vector<float>& box1, const std::vector<float>& box2);
    
    // 禁用拷贝构造函数和赋值操作符
    YOLODetector(const YOLODetector&) = delete;
    YOLODetector& operator=(const YOLODetector&) = delete;
};

#endif // YOLO_DETECTOR_H 