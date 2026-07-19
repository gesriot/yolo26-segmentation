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
    set(YOLO_SEG_ORT_VERSION "1.27.1" CACHE STRING "Pinned ONNX Runtime version")
    set(YOLO_SEG_ORT_ROOT
        "${PROJECT_SOURCE_DIR}/third_party/onnxruntime/${YOLO_SEG_ORT_VERSION}")

    set(yolo_seg_sources
        src/inference.cpp
        src/engine_opencv.cpp
        src/yolo26_segmentation.cpp
    )

    if(EXISTS "${YOLO_SEG_ORT_ROOT}/lib/onnxruntime.dll")
        add_library(onnxruntime SHARED IMPORTED)
        set_target_properties(
            onnxruntime
            PROPERTIES
                IMPORTED_LOCATION "${YOLO_SEG_ORT_ROOT}/lib/onnxruntime.dll"
                IMPORTED_IMPLIB "${YOLO_SEG_ORT_ROOT}/lib/onnxruntime.lib"
                INTERFACE_INCLUDE_DIRECTORIES "${YOLO_SEG_ORT_ROOT}/include"
        )
        list(APPEND yolo_seg_sources src/engine_onnxruntime.cpp)
        set(YOLO_SEG_HAVE_ORT TRUE)
    else()
        message(WARNING
            "ONNX Runtime was not found in ${YOLO_SEG_ORT_ROOT}; building without it. "
            "Run scripts/get_onnxruntime_windows.ps1 to fetch it.")
        set(YOLO_SEG_HAVE_ORT FALSE)
    endif()

    add_library(yolo-seg-cpp ${yolo_seg_sources})
    target_compile_features(yolo-seg-cpp PUBLIC cxx_std_20)
    target_include_directories(
        yolo-seg-cpp
        PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
        SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(yolo-seg-cpp PUBLIC ${OpenCV_LIBS})

    if(YOLO_SEG_HAVE_ORT)
        target_compile_definitions(yolo-seg-cpp PRIVATE YOLO_SEG_WITH_ONNXRUNTIME)
        target_link_libraries(yolo-seg-cpp PRIVATE onnxruntime)
    endif()

    add_executable(yolo26-seg app/yolo26_main.cpp)
    target_compile_features(yolo26-seg PRIVATE cxx_std_20)
    target_link_libraries(yolo26-seg PRIVATE yolo-seg-cpp)

    if(YOLO_SEG_HAVE_ORT)
        add_custom_command(
            TARGET yolo26-seg POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:onnxruntime>" "$<TARGET_FILE_DIR:yolo26-seg>"
        )
    endif()

    if(BUILD_TESTING)
        set(LOCAL_YOLO26_IMAGE "${PROJECT_SOURCE_DIR}/shared/testdata/bus.jpg")
        set(LOCAL_COCO_CLASSES "${PROJECT_SOURCE_DIR}/shared/classes/coco80.txt")
        file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/test-output")

        set(yolo_seg_test_engines opencv)
        if(YOLO_SEG_HAVE_ORT)
            list(PREPEND yolo_seg_test_engines ort)
        endif()

        foreach(model_size IN ITEMS n s m)
            set(model_path "${PROJECT_SOURCE_DIR}/models/yolo26/yolo26${model_size}-seg.onnx")
            if(EXISTS "${model_path}" AND EXISTS "${LOCAL_YOLO26_IMAGE}")
                foreach(engine IN LISTS yolo_seg_test_engines)
                    add_test(
                        NAME "yolo26${model_size}-seg-bus-${engine}"
                        COMMAND yolo26-seg
                            --model "${model_path}"
                            --input "${LOCAL_YOLO26_IMAGE}"
                            --classes "${LOCAL_COCO_CLASSES}"
                            --engine "${engine}"
                            --output "${CMAKE_BINARY_DIR}/test-output/yolo26${model_size}-bus-${engine}.png"
                            --json "${CMAKE_BINARY_DIR}/test-output/yolo26${model_size}-bus-${engine}.json"
                            --warmup 0
                            --iterations 1
                    )
                    set_tests_properties(
                        "yolo26${model_size}-seg-bus-${engine}" PROPERTIES TIMEOUT 180)
                endforeach()
            endif()
        endforeach()
    endif()
endif()
