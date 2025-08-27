#include "image_processor.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <cstring>
#include <cmath>

#define OpenCV_FOUND 1
#ifdef OpenCV_FOUND
#include <opencv2/opencv.hpp>
#endif

bool ImageProcessor::LoadImage(const std::string& image_path, std::vector<unsigned char>& image_data,
                              int& width, int& height, int& channels) {
#ifdef OpenCV_FOUND
    // 使用OpenCV加载图像
    cv::Mat image = cv::imread(image_path, cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "无法加载图像：" << image_path << std::endl;
        return false;
    }
    
    width = image.cols;
    height = image.rows;
    channels = image.channels();
    
    // 复制图像数据
    size_t total_size = width * height * channels;
    image_data.resize(total_size);
    std::memcpy(image_data.data(), image.data, total_size);
    
    return true;
#else
    // 简单的BMP图像加载器（仅支持24位RGB）
    std::ifstream file(image_path, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "无法打开图像文件：" << image_path << std::endl;
        return false;
    }
    
    // 读取BMP头
    unsigned char header[54];
    file.read(reinterpret_cast<char*>(header), 54);
    
    if (header[0] != 'B' || header[1] != 'M') {
        std::cerr << "不支持的图像格式，仅支持BMP" << std::endl;
        return false;
    }
    
    width = *reinterpret_cast<int*>(&header[18]);
    height = *reinterpret_cast<int*>(&header[22]);
    int bits_per_pixel = *reinterpret_cast<short*>(&header[28]);
    
    if (bits_per_pixel != 24) {
        std::cerr << "仅支持24位BMP图像" << std::endl;
        return false;
    }
    
    channels = 3;
    
    // 读取像素数据
    int row_padded = (width * 3 + 3) & (~3);
    std::vector<unsigned char> temp_data(row_padded * height);
    file.read(reinterpret_cast<char*>(temp_data.data()), temp_data.size());
    
    // 复制数据并去掉填充，同时翻转行（BMP是从下到上存储的）
    image_data.resize(width * height * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int src_idx = (height - 1 - y) * row_padded + x * 3;
            int dst_idx = y * width * 3 + x * 3;
            image_data[dst_idx] = temp_data[src_idx];     // B
            image_data[dst_idx + 1] = temp_data[src_idx + 1]; // G
            image_data[dst_idx + 2] = temp_data[src_idx + 2]; // R
        }
    }
    
    return true;
#endif
}

bool ImageProcessor::ResizeImage(const unsigned char* input_data, int input_width, int input_height,
                                int channels, int output_width, int output_height,
                                std::vector<unsigned char>& output_data) {
    output_data.resize(output_width * output_height * channels);
    
    float x_scale = static_cast<float>(input_width) / output_width;
    float y_scale = static_cast<float>(input_height) / output_height;
    
    for (int y = 0; y < output_height; ++y) {
        for (int x = 0; x < output_width; ++x) {
            float src_x = x * x_scale;
            float src_y = y * y_scale;
            
            for (int c = 0; c < channels; ++c) {
                unsigned char pixel_value = BilinearInterpolate(input_data, input_width, 
                                                               input_height, channels, src_x, src_y, c);
                int dst_idx = (y * output_width + x) * channels + c;
                output_data[dst_idx] = pixel_value;
            }
        }
    }
    
    return true;
}

bool ImageProcessor::ShortSideResize(const unsigned char* input_data, int input_width, int input_height,
                                    int channels, int target_size,
                                    std::vector<unsigned char>& output_data,
                                    int& output_width, int& output_height) {
    // 计算缩放比例
    int short_side = std::min(input_width, input_height);
    float scale = static_cast<float>(target_size) / short_side;
    
    output_width = static_cast<int>(input_width * scale);
    output_height = static_cast<int>(input_height * scale);
    
    return ResizeImage(input_data, input_width, input_height, channels,
                      output_width, output_height, output_data);
}

bool ImageProcessor::CenterCrop(const unsigned char* input_data, int input_width, int input_height,
                               int channels, int crop_width, int crop_height,
                               std::vector<unsigned char>& output_data) {
    if (crop_width > input_width || crop_height > input_height) {
        std::cerr << "裁剪尺寸超出输入图像尺寸" << std::endl;
        return false;
    }
    
    int start_x = (input_width - crop_width) / 2;
    int start_y = (input_height - crop_height) / 2;
    
    output_data.resize(crop_width * crop_height * channels);
    
    for (int y = 0; y < crop_height; ++y) {
        for (int x = 0; x < crop_width; ++x) {
            for (int c = 0; c < channels; ++c) {
                int src_idx = ((start_y + y) * input_width + (start_x + x)) * channels + c;
                int dst_idx = (y * crop_width + x) * channels + c;
                output_data[dst_idx] = input_data[src_idx];
            }
        }
    }
    
    return true;
}

bool ImageProcessor::BGR2RGB(const unsigned char* input_data, int width, int height,
                            std::vector<unsigned char>& output_data) {
    size_t total_size = width * height * 3;
    output_data.resize(total_size);
    
    for (int i = 0; i < width * height; ++i) {
        int idx = i * 3;
        output_data[idx] = input_data[idx + 2];     // R = B
        output_data[idx + 1] = input_data[idx + 1]; // G = G
        output_data[idx + 2] = input_data[idx];     // B = R
    }
    
    return true;
}

bool ImageProcessor::HWC2CHW(const unsigned char* input_data, int width, int height, int channels,
                            std::vector<unsigned char>& output_data) {
    size_t total_size = width * height * channels;
    output_data.resize(total_size);
    
    for (int c = 0; c < channels; ++c) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                int src_idx = (h * width + w) * channels + c;
                int dst_idx = c * width * height + h * width + w;
                output_data[dst_idx] = input_data[src_idx];
            }
        }
    }
    
    return true;
}

bool ImageProcessor::HWC2CHWFloat32(const unsigned char* input_data, int width, int height, int channels,
                                   std::vector<float>& output_data) {
    size_t total_size = width * height * channels;
    output_data.resize(total_size);
    
    for (int c = 0; c < channels; ++c) {
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                int src_idx = (h * width + w) * channels + c;
                int dst_idx = c * width * height + h * width + w;
                
                // 直接转换为float，保持[0, 255]范围
                output_data[dst_idx] = static_cast<float>(input_data[src_idx]);
            }
        }
    }
    
    return true;
}

bool ImageProcessor::RGB2NV12(const unsigned char* input_data, int width, int height,
                             std::vector<unsigned char>& output_data) {
    // NV12格式：Y平面 + 交错UV平面
    size_t y_size = static_cast<size_t>(width * height);
    size_t uv_size = y_size / 2;
    output_data.resize(y_size + uv_size);
    
    unsigned char* y_plane = output_data.data();
    unsigned char* uv_plane = output_data.data() + y_size;
    
    // 转换Y分量
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int rgb_idx = (y * width + x) * 3;
            unsigned char r = input_data[rgb_idx];
            unsigned char g = input_data[rgb_idx + 1];
            unsigned char b = input_data[rgb_idx + 2];
            
            unsigned char y_val, u_val, v_val;
            RGB2YUV(r, g, b, y_val, u_val, v_val);
            
            y_plane[y * width + x] = y_val;
        }
    }
    
    // 转换UV分量（4:2:0采样）
    for (int y = 0; y < height; y += 2) {
        for (int x = 0; x < width; x += 2) {
            // 取2x2区域的平均值
            unsigned char r_sum = 0, g_sum = 0, b_sum = 0;
            for (int dy = 0; dy < 2 && (y + dy) < height; ++dy) {
                for (int dx = 0; dx < 2 && (x + dx) < width; ++dx) {
                    int rgb_idx = ((y + dy) * width + (x + dx)) * 3;
                    r_sum += input_data[rgb_idx];
                    g_sum += input_data[rgb_idx + 1];
                    b_sum += input_data[rgb_idx + 2];
                }
            }
            
            unsigned char r_avg = r_sum / 4;
            unsigned char g_avg = g_sum / 4;
            unsigned char b_avg = b_sum / 4;
            
            unsigned char y_val, u_val, v_val;
            RGB2YUV(r_avg, g_avg, b_avg, y_val, u_val, v_val);
            
            int uv_idx = (y / 2) * width + x;
            uv_plane[uv_idx] = u_val;
            uv_plane[uv_idx + 1] = v_val;
        }
    }
    
    return true;
}

bool ImageProcessor::SplitNV12(const std::vector<unsigned char>& nv12_data, int width, int height,
                              std::vector<unsigned char>& y_data, std::vector<unsigned char>& uv_data) {
    size_t y_size = static_cast<size_t>(width * height);
    size_t uv_size = y_size / 2;
    
    if (nv12_data.size() < y_size + uv_size) {
        std::cerr << "NV12数据大小不足" << std::endl;
        return false;
    }
    
    y_data.assign(nv12_data.begin(), nv12_data.begin() + y_size);
    uv_data.assign(nv12_data.begin() + y_size, nv12_data.end());
    
    return true;
}

unsigned char ImageProcessor::BilinearInterpolate(const unsigned char* data, int width, int height,
                                                 int channels, float x, float y, int channel) {
    int x1 = static_cast<int>(x);
    int y1 = static_cast<int>(y);
    int x2 = std::min(x1 + 1, width - 1);
    int y2 = std::min(y1 + 1, height - 1);
    
    float dx = x - x1;
    float dy = y - y1;
    
    // 获取四个角点的像素值
    unsigned char p11 = data[(y1 * width + x1) * channels + channel];
    unsigned char p12 = data[(y1 * width + x2) * channels + channel];
    unsigned char p21 = data[(y2 * width + x1) * channels + channel];
    unsigned char p22 = data[(y2 * width + x2) * channels + channel];
    
    // 双线性插值
    float interpolated = p11 * (1 - dx) * (1 - dy) +
                        p12 * dx * (1 - dy) +
                        p21 * (1 - dx) * dy +
                        p22 * dx * dy;
    
    return static_cast<unsigned char>(std::round(interpolated));
}

void ImageProcessor::RGB2YUV(unsigned char r, unsigned char g, unsigned char b,
                            unsigned char& y, unsigned char& u, unsigned char& v) {
    // ITU-R BT.601标准的RGB到YUV转换
    float y_f = 0.299f * r + 0.587f * g + 0.114f * b;
    float u_f = -0.14713f * r - 0.28886f * g + 0.436f * b + 128;
    float v_f = 0.615f * r - 0.51499f * g - 0.10001f * b + 128;
    
    y = static_cast<unsigned char>(std::max(0.0f, std::min(255.0f, y_f)));
    u = static_cast<unsigned char>(std::max(0.0f, std::min(255.0f, u_f)));
    v = static_cast<unsigned char>(std::max(0.0f, std::min(255.0f, v_f)));
} 