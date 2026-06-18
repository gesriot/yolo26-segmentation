if(WIN32 AND BUILD_SHARED_LIBS AND TARGET opencv_core)
    target_sources(
        opencv_core
        PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../opencv-windows-compat/core_missing.cpp"
    )
endif()
