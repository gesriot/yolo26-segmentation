cmake_minimum_required(VERSION 3.24)

project(
    yolo_segmentation
    VERSION 0.1.0
    LANGUAGES CXX
)

option(YOLO_SEG_BUILD_SMOKE_TEST "Build the OpenCV link/runtime smoke test" ON)
option(YOLO_SEG_BUILD_MODEL_INSPECT "Build the generic OpenCV DNN model inspector" ON)
option(YOLO_SEG_BUILD_YOLO26 "Build the YOLO26 segmentation library and CLI" ON)

include(CTest)

add_subdirectory(cpp)
