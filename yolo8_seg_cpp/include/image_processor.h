#ifndef IMAGE_PROCESSOR_H
#define IMAGE_PROCESSOR_H

#include <vector>
#include <string>

/**
 * @brief 图像处理工具类，提供图像预处理功能
 */
class ImageProcessor {
public:
    /**
     * @brief 从文件读取图像
     * @param image_path 图像文件路径
     * @param image_data 输出的图像数据
     * @param width 输出的图像宽度
     * @param height 输出的图像高度
     * @param channels 输出的图像通道数
     * @return true 成功，false 失败
     */
    static bool LoadImage(const std::string& image_path, std::vector<unsigned char>& image_data,
                         int& width, int& height, int& channels);
    
    /**
     * @brief 调整图像大小
     * @param input_data 输入图像数据
     * @param input_width 输入图像宽度
     * @param input_height 输入图像高度
     * @param channels 图像通道数
     * @param output_width 输出图像宽度
     * @param output_height 输出图像高度
     * @param output_data 输出图像数据
     * @return true 成功，false 失败
     */
    static bool ResizeImage(const unsigned char* input_data, int input_width, int input_height,
                           int channels, int output_width, int output_height,
                           std::vector<unsigned char>& output_data);
    
    /**
     * @brief 保持宽高比的情况下调整短边到目标大小
     * @param input_data 输入图像数据
     * @param input_width 输入图像宽度
     * @param input_height 输入图像高度
     * @param channels 图像通道数
     * @param target_size 目标短边大小
     * @param output_data 输出图像数据
     * @param output_width 输出图像宽度
     * @param output_height 输出图像高度
     * @return true 成功，false 失败
     */
    static bool ShortSideResize(const unsigned char* input_data, int input_width, int input_height,
                               int channels, int target_size,
                               std::vector<unsigned char>& output_data,
                               int& output_width, int& output_height);
    
    /**
     * @brief 中心裁剪图像
     * @param input_data 输入图像数据
     * @param input_width 输入图像宽度
     * @param input_height 输入图像高度
     * @param channels 图像通道数
     * @param crop_width 裁剪宽度
     * @param crop_height 裁剪高度
     * @param output_data 输出图像数据
     * @return true 成功，false 失败
     */
    static bool CenterCrop(const unsigned char* input_data, int input_width, int input_height,
                          int channels, int crop_width, int crop_height,
                          std::vector<unsigned char>& output_data);
    
    /**
     * @brief 将图像从BGR格式转换为RGB格式
     * @param input_data 输入图像数据
     * @param width 图像宽度
     * @param height 图像高度
     * @param output_data 输出图像数据
     * @return true 成功，false 失败
     */
    static bool BGR2RGB(const unsigned char* input_data, int width, int height,
                       std::vector<unsigned char>& output_data);
    
    /**
     * @brief 将图像从HWC格式转换为CHW格式
     * @param input_data 输入图像数据 (Height x Width x Channels)
     * @param width 图像宽度
     * @param height 图像高度
     * @param channels 图像通道数
     * @param output_data 输出图像数据 (Channels x Height x Width)
     * @return true 成功，false 失败
     */
    static bool HWC2CHW(const unsigned char* input_data, int width, int height, int channels,
                       std::vector<unsigned char>& output_data);
    
    /**
     * @brief 将图像从HWC格式转换为CHW格式并归一化为float32
     * @param input_data 输入图像数据 (Height x Width x Channels)
     * @param width 图像宽度
     * @param height 图像高度
     * @param channels 图像通道数
     * @param output_data 输出float32图像数据 (Channels x Height x Width)
     * @return true 成功，false 失败
     */
    static bool HWC2CHWFloat32(const unsigned char* input_data, int width, int height, int channels,
                              std::vector<float>& output_data);
    
    /**
     * @brief 将RGB图像转换为NV12格式
     * @param input_data 输入RGB图像数据
     * @param width 图像宽度
     * @param height 图像高度
     * @param output_data 输出NV12数据
     * @return true 成功，false 失败
     */
    static bool RGB2NV12(const unsigned char* input_data, int width, int height,
                        std::vector<unsigned char>& output_data);
    
    /**
     * @brief 将NV12数据分离为Y和UV分量
     * @param nv12_data NV12数据
     * @param width 图像宽度
     * @param height 图像高度
     * @param y_data Y分量数据
     * @param uv_data UV分量数据
     * @return true 成功，false 失败
     */
    static bool SplitNV12(const std::vector<unsigned char>& nv12_data, int width, int height,
                         std::vector<unsigned char>& y_data, std::vector<unsigned char>& uv_data);

private:
    /**
     * @brief 双线性插值辅助函数
     */
    static unsigned char BilinearInterpolate(const unsigned char* data, int width, int height,
                                           int channels, float x, float y, int channel);
    
    /**
     * @brief RGB到YUV颜色空间转换
     */
    static void RGB2YUV(unsigned char r, unsigned char g, unsigned char b,
                       unsigned char& y, unsigned char& u, unsigned char& v);
};

#endif // IMAGE_PROCESSOR_H 