#!/bin/bash

# Python模块构建脚本
echo "开始构建YOLO目标检测Python模块..."

# 设置环境变量
export PYTHONPATH=/usr/local/lib/python3.8/dist-packages:$PYTHONPATH

# 清理之前的构建
echo "清理之前的构建文件..."
rm -rf build/
rm -rf dist/
rm -rf *.egg-info/
rm -f libyolodetector*.so

# 使用CMake构建（推荐方式）
echo "使用CMake构建Python模块..."
mkdir -p build_python
cd build_python

cmake -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
      -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc ..

make -j4

if [ $? -eq 0 ]; then
    echo "CMake构建成功！"
    # 复制生成的.so文件到上级目录
    cp libyolodetector*.so ../
    cd ..
else
    echo "CMake构建失败！尝试使用setup.py构建..."
    cd ..
    
    # 使用setup.py构建（备选方式）
    echo "使用setup.py构建Python模块..."
    python3 setup.py build_ext --inplace
    
    if [ $? -eq 0 ]; then
        echo "setup.py构建成功！"
    else
        echo "构建失败！请检查依赖和配置。"
        exit 1
    fi
fi

echo "构建完成！生成的模块文件："
ls -la libyolodetector*.so

echo ""
echo "测试模块导入："
python -c "
try:
    import libyolodetector
    print('✓ YOLO检测模块导入成功！')
    print(f'版本: {libyolodetector.__version__}')
    print(f'作者: {libyolodetector.__author__}')
    print(f'描述: {libyolodetector.__doc__}')
    print(f'支持的类别数: {len(libyolodetector.COCO_NAMES)}')
except ImportError as e:
    print('✗ 模块导入失败:', e)
except Exception as e:
    print('✗ 其他错误:', e)
"

echo "构建脚本完成！" 