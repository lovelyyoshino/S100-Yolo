#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "yolo_seg.h"
#include "image_processor.h"

namespace py = pybind11;

PYBIND11_MODULE(libyolodetector, m) {
    // 添加模块元信息
    m.attr("__version__") = "1.0.0";
    m.attr("__author__") = "Pony";
    m.attr("__date__") = "2025-08-20";
    m.attr("__doc__") = "libyolodetector: YOLO object detection module using Horizon BPU";

    // Detection结构体
    py::class_<Detection>(m, "Detection")
        .def(py::init<float, float, float, float, float, int>(),
             py::arg("x1"), py::arg("y1"), py::arg("x2"), py::arg("y2"), 
             py::arg("confidence"), py::arg("class_id"))
        .def_readwrite("x1", &Detection::x1)
        .def_readwrite("y1", &Detection::y1)
        .def_readwrite("x2", &Detection::x2)
        .def_readwrite("y2", &Detection::y2)
        .def_readwrite("confidence", &Detection::confidence)
        .def_readwrite("class_id", &Detection::class_id);

    py::class_<YOLODetector>(m, "YOLODetector")
        .def(py::init<const std::string&>(), 
             py::arg("model_path"), 
             "Initialize YOLO detector with model path")
        
        .def("initialize", &YOLODetector::Initialize,
             "Initialize the YOLO detection model")
        
        .def("detect_objects", 
             [](YOLODetector& self, const std::string& image_path, float conf_thres, float iou_thres) {
                 std::vector<Detection> detections;
                 bool success = self.DetectObjects(image_path, detections, conf_thres, iou_thres);
                 return py::make_tuple(success, detections);
             },
             py::arg("image_path"), py::arg("conf_thres") = 0.25f, py::arg("iou_thres") = 0.45f,
             "Detect objects from image file, returns (success, detections)")
        
        .def("detect_objects_from_array", 
             [](YOLODetector& self, py::array_t<uint8_t> image_array, int width, int height, int channels, 
                float conf_thres, float iou_thres) {
                 std::vector<Detection> detections;
                 py::buffer_info buf = image_array.request();
                 
                 if (buf.ndim != 3 || buf.shape[0] != height || buf.shape[1] != width || buf.shape[2] != channels) {
                     throw std::runtime_error("Input array must be (height, width, channels)");
                 }
                 
                 unsigned char* ptr = static_cast<unsigned char*>(buf.ptr);
                 bool success = self.DetectObjects(ptr, width, height, channels, detections, conf_thres, iou_thres);
                 
                 if (!success) {
                     throw std::runtime_error("Failed to detect objects");
                 }
                 
                 return detections;
             },
             py::arg("image_array"), py::arg("width"), py::arg("height"), py::arg("channels"),
             py::arg("conf_thres") = 0.25f, py::arg("iou_thres") = 0.45f,
             "Detect objects from numpy array, returns detections")
        
        .def("detect_and_draw", &YOLODetector::DetectAndDraw,
             py::arg("image_path"), py::arg("output_path"), 
             py::arg("conf_thres") = 0.25f, py::arg("iou_thres") = 0.45f,
             "Detect objects and save visualization result")
        
        .def("is_initialized", &YOLODetector::IsInitialized,
             "Check if the detector is initialized")
        
        .def("release", &YOLODetector::Release,
             "Release model resources");

    // COCO类别名称
    m.attr("COCO_NAMES") = COCO_NAMES;
} 