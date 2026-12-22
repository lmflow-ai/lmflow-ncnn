cmake_minimum_required(VERSION 3.22)
project(lmflow_yolov8_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED LMFLOW_ANDROID_SDK_DIR OR NOT EXISTS "${LMFLOW_ANDROID_SDK_DIR}/lib/cmake/lmflow/lmflowConfig.cmake")
    message(FATAL_ERROR "LMFLOW_ANDROID_SDK_DIR must point to an extracted LMFlow Android SDK")
endif()
if(NOT DEFINED NCNN_ANDROID_DIR OR NOT EXISTS "${NCNN_ANDROID_DIR}/lib/cmake/ncnn/ncnnConfig.cmake")
    message(FATAL_ERROR "NCNN_ANDROID_DIR must point to an extracted NCNN Android Vulkan arm64-v8a SDK")
endif()
if(NOT DEFINED LMFLOW_NCNN_SRC_DIR OR NOT EXISTS "${LMFLOW_NCNN_SRC_DIR}/ncnn_infer.hpp")
    message(FATAL_ERROR "LMFLOW_NCNN_SRC_DIR must point to lmflow-ncnn/src containing ncnn_infer.hpp")
endif()

list(APPEND CMAKE_FIND_ROOT_PATH
    "${LMFLOW_ANDROID_SDK_DIR}"
    "${NCNN_ANDROID_DIR}"
)

find_package(lmflow REQUIRED CONFIG
    PATHS "${LMFLOW_ANDROID_SDK_DIR}/lib/cmake/lmflow"
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH
)
find_package(ncnn REQUIRED CONFIG
    PATHS "${NCNN_ANDROID_DIR}/lib/cmake/ncnn"
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH
)

# Prebuilt Android NCNN exports -fno-rtti/-fno-exceptions as INTERFACE_COMPILE_OPTIONS;
# strip them so C++17 lmflow::kernels and std::shared_mutex compile cleanly.
if(TARGET ncnn)
    get_target_property(_ncnn_opts ncnn INTERFACE_COMPILE_OPTIONS)
    if(_ncnn_opts)
        list(REMOVE_ITEM _ncnn_opts "-fno-rtti" "-fno-exceptions")
        set_target_properties(ncnn PROPERTIES INTERFACE_COMPILE_OPTIONS "${_ncnn_opts}")
    endif()
endif()

add_library(lmflow_yolov8_jni SHARED
    ndk_compat.cc
    yolo_kernels.cc
    yolo_engine.cc
    jni_bridge.cc
)

target_include_directories(lmflow_yolov8_jni PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${LMFLOW_NCNN_SRC_DIR}"
)

target_compile_options(lmflow_yolov8_jni PRIVATE -O3 -Wall -Wextra)

target_link_libraries(lmflow_yolov8_jni PRIVATE
    lmflow::core
    lmflow::kernels
    ncnn
    log
    android
)
