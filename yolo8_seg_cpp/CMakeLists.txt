cmake_minimum_required(VERSION 3.0)
#设置c++14
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

project(yolo_seg_s100)

# libdnn.so depends on system software dynamic link library, use -Wl,-unresolved-symbols=ignore-in-shared-libs to shield during compilation
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11 -Wl,-unresolved-symbols=ignore-in-shared-libs")

set(CMAKE_CXX_FLAGS_DEBUG " -Wall -Werror -g -O0 ")
set(CMAKE_C_FLAGS_DEBUG " -Wall -Werror -g -O0 ")
set(CMAKE_CXX_FLAGS_RELEASE " -Wall -Werror -O3 ")
set(CMAKE_C_FLAGS_RELEASE " -Wall -Werror -O3 ")
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif ()

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# define dnn lib path
set(DNN_PATH "/usr/hobot/")
# set(OpenCV_DIR "${OE_DIR}/samples/ucp_tutorial/deps_aarch64/opencv")
set(DNN_LIB_PATH ${DNN_PATH}/lib)
message(STATUS "OE_DIR: ${OE_DIR}")
message(STATUS "DNN_PATH: ${DNN_PATH}")
message(STATUS "DNN_LIB_PATH: ${DNN_LIB_PATH}")

# set(OpenCV_FOUND TRUE)
# message(STATUS "OpenCV_FOUND: ${OpenCV_FOUND}")

# include directories
include_directories(${DNN_PATH}/include)
include_directories(include)

# link directories
link_directories(${DNN_LIB_PATH})

# Find OpenCV (required for YOLO visualization)
find_package(OpenCV REQUIRED)
if(OpenCV_FOUND)
    include_directories(${OpenCV_INCLUDE_DIRS})
    message(STATUS "OpenCV found, version: ${OpenCV_VERSION}")
else()
    message(FATAL_ERROR "OpenCV is required for YOLO detection and visualization")
endif()

# source files
set(SOURCES
    src/yolo_seg.cpp
    src/image_processor.cpp
    src/main.cpp
)

# Create executable
add_executable(yolo_seg_s100 ${SOURCES})

# 参考添加：https://zhuanlan.zhihu.com/p/716269644
# list(APPEND CMAKE_PREFIX_PATH "/usr/local/lib/python3.10/dist-packages/pybind11/share/cmake/pybind11")
find_package(pybind11 REQUIRED)
find_package(Python3 COMPONENTS Development REQUIRED)
include_directories(${Python3_INCLUDE_DIRS})

# Link libraries (OpenCV is required for YOLO)
message(STATUS "------------------OpenCV_LIBS: ${OpenCV_LIBS}")
set(LINK_LIBS 
    dnn
    hbucp
    pthread
    rt
    dl
    ${OpenCV_LIBS}
    ${Python3_LIBRARIES}
)

# Link libraries
target_link_libraries(yolo_seg_s100
                      ${LINK_LIBS})

# 创建Python模块
pybind11_add_module(libyolodetector MODULE
    src/yolo_seg_bindings.cpp
    src/yolo_seg.cpp
    src/image_processor.cpp
)

# 链接库
target_link_libraries(libyolodetector PRIVATE ${LINK_LIBS})

# 编译器特定的属性
target_compile_definitions(libyolodetector PRIVATE VERSION_INFO=${EXAMPLE_VERSION_INFO})

# 设置输出目录
set_target_properties(libyolodetector PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
) 