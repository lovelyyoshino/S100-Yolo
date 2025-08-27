#!/bin/bash

# S100 YOLO目标检测C++项目交叉编译脚本
# 使用方法: ./build_x86.sh [clean|debug|release]

set -e  # 出错时退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}   S100 YOLO目标检测项目交叉编译脚本 v1.0${NC}"
echo -e "${BLUE}========================================${NC}"

# 检查OE_DIR环境变量
if [ -z "$OE_DIR" ]; then
    echo -e "${YELLOW}警告: OE_DIR环境变量未设置${NC}"
    echo -e "${YELLOW}请设置OE_DIR指向地平线OE包路径${NC}"
    echo -e "${YELLOW}例如: export OE_DIR=/open_explorer/${NC}"
    echo ""
    echo "是否继续编译？(将使用默认路径) [y/N]"
    read -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo -e "${RED}编译已取消${NC}"
        exit 1
    fi
    # 设置默认OE_DIR（用户需要根据实际情况修改）
    export OE_DIR="/open_explorer"
    echo -e "${YELLOW}使用默认OE_DIR: $OE_DIR${NC}"
fi

echo -e "${GREEN}OE_DIR: $OE_DIR${NC}"

# 定义交叉编译器路径
LINARO_GCC_ROOT=${LINARO_GCC_ROOT:-"/usr"}
DIR=$(cd "$(dirname "$0")"; pwd)

# 设置交叉编译器
export CC=${LINARO_GCC_ROOT}/bin/aarch64-none-linux-gnu-gcc
export CXX=${LINARO_GCC_ROOT}/bin/aarch64-none-linux-gnu-g++

echo -e "${GREEN}编译器配置:${NC}"
echo "  CC: $CC"
echo "  CXX: $CXX"

# 检查编译器是否存在
if [ ! -f "$CC" ]; then
    echo -e "${RED}错误: 找不到C编译器: $CC${NC}"
    echo "请安装aarch64交叉编译器或设置正确的LINARO_GCC_ROOT环境变量"
    exit 1
fi

if [ ! -f "$CXX" ]; then
    echo -e "${RED}错误: 找不到C++编译器: $CXX${NC}"
    echo "请安装aarch64交叉编译器或设置正确的LINARO_GCC_ROOT环境变量"
    exit 1
fi

echo -e "${GREEN}编译器检查通过${NC}"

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
    -DCMAKE_BUILD_TYPE=${BUILD_TYPE} \
    -DOE_DIR=${OE_DIR}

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
    echo "   - \$OE_DIR/samples/ucp_tutorial/deps_aarch64/ucp/lib/* (依赖库)"
    echo ""
    echo "2. 在开发板上设置环境变量:"
    echo "   export LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:/userdata/lib"
    echo ""
    echo "3. 运行示例:"
    echo "   ./yolo_seg_s100 -m yolov8s-seg.hbm -i test_image.jpg"
    echo "   ./yolo_seg_s100 -m yolov8s-seg.hbm -i test_image.jpg -o result.jpg -v"
    echo "   ./yolo_seg_s100 -m yolov8s-seg.hbm -i test_image.jpg --conf-thres 0.3 --iou-thres 0.5"
    echo ""
else
    echo ""
    echo -e "${RED}========================================${NC}"
    echo -e "${RED}            编译失败${NC}"
    echo -e "${RED}========================================${NC}"
    echo "请检查编译错误信息并修复问题"
    exit 1
fi 