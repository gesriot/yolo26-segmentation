find_package(
    OpenCV REQUIRED
    COMPONENTS core imgproc imgcodecs dnn highgui videoio
)

if(OpenCV_VERSION VERSION_LESS 5.0)
    message(FATAL_ERROR "OpenCV 5.0 or newer is required; found ${OpenCV_VERSION}")
endif()

if(YOLO_SEG_BUILD_SMOKE_TEST)
    add_executable(yolo-seg-opencv-smoke app/opencv_smoke.cpp)

    target_compile_features(yolo-seg-opencv-smoke PRIVATE cxx_std_20)
    target_include_directories(yolo-seg-opencv-smoke SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(yolo-seg-opencv-smoke PRIVATE ${OpenCV_LIBS})

    if(BUILD_TESTING)
        add_test(NAME opencv-smoke COMMAND yolo-seg-opencv-smoke)
    endif()
endif()

if(YOLO_SEG_BUILD_MODEL_INSPECT)
    add_executable(yolo-model-inspect app/model_inspect.cpp)
    target_compile_features(yolo-model-inspect PRIVATE cxx_std_20)
    target_include_directories(yolo-model-inspect SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(yolo-model-inspect PRIVATE ${OpenCV_LIBS})
endif()

if(YOLO_SEG_BUILD_YOLO26)
    add_library(yolo-seg-cpp src/yolo26_segmentation.cpp)
    target_compile_features(yolo-seg-cpp PUBLIC cxx_std_20)
    target_include_directories(
        yolo-seg-cpp
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
        SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(yolo-seg-cpp PUBLIC ${OpenCV_LIBS})

    add_executable(yolo26-seg app/yolo26_main.cpp)
    target_compile_features(yolo26-seg PRIVATE cxx_std_20)
    target_link_libraries(yolo26-seg PRIVATE yolo-seg-cpp)

    if(BUILD_TESTING)
        set(LOCAL_YOLO26S_MODEL "${PROJECT_SOURCE_DIR}/models/yolo26/yolo26s-seg.onnx")
        set(LOCAL_YOLO26M_MODEL "${PROJECT_SOURCE_DIR}/models/yolo26/yolo26m-seg.onnx")
        set(LOCAL_YOLO26_IMAGE "${PROJECT_SOURCE_DIR}/shared/testdata/bus.jpg")
        set(LOCAL_COCO_CLASSES "${PROJECT_SOURCE_DIR}/shared/classes/coco80.txt")
        file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/test-output")

        foreach(model_size IN ITEMS s m)
            string(TOUPPER "${model_size}" model_size_upper)
            set(model_path "${LOCAL_YOLO26${model_size_upper}_MODEL}")
            if(EXISTS "${model_path}" AND EXISTS "${LOCAL_YOLO26_IMAGE}")
                add_test(
                    NAME "yolo26${model_size}-seg-bus"
                    COMMAND yolo26-seg
                        --model "${model_path}"
                        --input "${LOCAL_YOLO26_IMAGE}"
                        --classes "${LOCAL_COCO_CLASSES}"
                        --output "${CMAKE_BINARY_DIR}/test-output/yolo26${model_size}-bus.png"
                        --json "${CMAKE_BINARY_DIR}/test-output/yolo26${model_size}-bus.json"
                        --warmup 0
                        --iterations 1
                )
                set_tests_properties("yolo26${model_size}-seg-bus" PROPERTIES TIMEOUT 180)
            endif()
        endforeach()
    endif()
endif()
