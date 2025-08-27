#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import subprocess
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from pybind11 import get_cmake_dir
import pybind11
from setuptools import setup, Extension

__version__ = "1.0.0"

# 定义源文件
ext_modules = [
    Pybind11Extension(
        "libfacerecognizer",
        [
            "src/face_recognizer_bindings.cpp",
            "src/face_recognizer.cpp", 
            "src/image_processor.cpp",
        ],
        include_dirs=[
            "include",
            "/usr/include/hobot",
            pybind11.get_include(),
        ],
        libraries=["hbucp", "dnn", "opencv_core", "opencv_imgproc", "opencv_imgcodecs"],
        library_dirs=[
            "/usr/local/lib",
            "/usr/lib/aarch64-linux-gnu", 
            "/usr/hobot/lib",
        ],
        language='c++',
        cxx_std=14,
    ),
]

setup(
    name="facerecognizer",
    version=__version__,
    author="Face Recognition Team",
    author_email="team@example.com",
    url="https://github.com/example/face-recognizer",
    description="Face recognition module using Horizon BPU",
    long_description="",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
    python_requires=">=3.6",
    install_requires=[
        "numpy",
        "opencv-python",
    ],
) 