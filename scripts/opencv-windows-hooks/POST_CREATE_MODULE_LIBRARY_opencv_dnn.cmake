if(WIN32 AND BUILD_SHARED_LIBS AND TARGET opencv_dnn)
    target_sources(
        opencv_dnn
        PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../opencv-windows-compat/dnn_missing.cpp"
    )
endif()
