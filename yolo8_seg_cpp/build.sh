#!/bin/bash

# S100 YOLO目标检测C++项目编译脚本
# 使用方法: ./build.sh [clean|debug|release]

set -e  # 出错时退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}    S100 YOLO目标检测项目编译脚本 v1.0${NC}"
echo -e "${BLUE}========================================${NC}"


# 定义交叉编译器路径
LINARO_GCC_ROOT=${LINARO_GCC_ROOT:-"/usr"}
DIR=$(cd "$(dirname "$0")"; pwd)

# 解析命令行参数
BUILD_TYPE="Release"
CLEAN_BUILD=false

case "${1:-}" in
    clean)
        echo -e "${YELLOW}执行清理构建${NC}"
        CLEAN_BUILD=true
        ;;
    debug)
        echo -e "${YELLOW}构建调试版本${NC}"
        BUILD_TYPE="Debug"
        ;;
    release)
        echo -e "${YELLOW}构建发布版本${NC}"
        BUILD_TYPE="Release"
        ;;
    "")
        echo -e "${YELLOW}使用默认构建类型: Release${NC}"
        ;;
    *)
        echo -e "${RED}错误: 未知参数 $1${NC}"
        echo "用法: $0 [clean|debug|release]"
        exit 1
        ;;
esac

# 清理构建目录
if [ "$CLEAN_BUILD" = true ] || [ ! -d "build_arm" ]; then
    echo -e "${YELLOW}清理构建目录...${NC}"
    rm -rf build_arm
fi

# 创建构建目录
mkdir -p build_arm
cd build_arm

echo -e "${YELLOW}配置CMake...${NC}"
cmake ${DIR} \
    -DCMAKE_BUILD_TYPE=${BUILD_TYPE}

if [ $? -ne 0 ]; then
    echo -e "${RED}CMake配置失败${NC}"
    exit 1
fi

echo -e "${YELLOW}开始编译...${NC}"
make -j$(nproc)

if [ $? -eq 0 ]; then
    echo ""
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}          编译成功完成！${NC}"
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}可执行文件位置: build_arm/yolo_seg_s100${NC}"
    echo ""
    echo -e "${BLUE}部署说明:${NC}"
    echo "1. 将以下文件上传到S100开发板:"
    echo "   - build_arm/yolo_seg_s100 (主程序)"
    echo "   - your_yolo_model.hbm (YOLO模型文件)"
    echo "   - test_images/ (测试图像)"
    echo ""
    echo "2. 在开发板上设置环境变量:"
    echo "   export LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:/userdata/lib"
    echo ""
    echo "3. 运行示例:"
    echo "   ./yolo_seg_s100 -m yolov8s_seg_nashe_640x640_nv12.hbm -i bus.jpg"
    echo "   ./yolo_seg_s100 -m yolov8s_seg_nashe_640x640_nv12.hbm -i bus.jpg -o bus.jpg -v"
    echo "   ./yolo_seg_s100 -m yolov8s_seg_nashe_640x640_nv12.hbm -i bus.jpg --conf-thres 0.3 --iou-thres 0.5"
    echo ""
else
    echo ""
    echo -e "${RED}========================================${NC}"
    echo -e "${RED}            编译失败${NC}"
    echo -e "${RED}========================================${NC}"
    echo "请检查编译错误信息并修复问题"
    exit 1
fi 