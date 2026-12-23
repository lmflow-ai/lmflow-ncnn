cmake_minimum_required(VERSION 3.18)
project(lmflow_ncnn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(LMFLOW_NCNN_BUILD_SHARED_PLUGIN "Build Plugin ABI v3 shared module (liblmflow_ncnn)" ON)
option(LMFLOW_NCNN_BUILD_STATIC "Build static link library (lmflow_ncnn_static) for mobile/embedded" ON)
option(LMFLOW_NCNN_BUILD_TESTS "Build KernelRunner C++ and CLI smoke tests" ON)

if(CMAKE_CROSSCOMPILING)
  set(LMFLOW_NCNN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
endif()

find_package(lmflow CONFIG REQUIRED)

# Homebrew ncnn on macOS links OpenMP::OpenMP_CXX via keg-only libomp,
# which AppleClang does not discover automatically without explicit hints.
if(APPLE AND NOT OpenMP_CXX_FOUND)
  find_path(_LMFLOW_LIBOMP_INC omp.h
    HINTS /opt/homebrew/opt/libomp/include /usr/local/opt/libomp/include)
  find_library(_LMFLOW_LIBOMP_LIB omp
    HINTS /opt/homebrew/opt/libomp/lib /usr/local/opt/libomp/lib)
  if(_LMFLOW_LIBOMP_INC AND _LMFLOW_LIBOMP_LIB)
    set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${_LMFLOW_LIBOMP_INC}" CACHE STRING "" FORCE)
    set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "" FORCE)
    set(OpenMP_omp_LIBRARY "${_LMFLOW_LIBOMP_LIB}" CACHE FILEPATH "" FORCE)
  endif()
endif()

find_package(ncnn CONFIG REQUIRED)

# Prebuilt Android NCNN archives propagate -fno-rtti;-fno-exceptions via
# INTERFACE_COMPILE_OPTIONS, which conflicts with lmflow/flow.hpp typeid() usage.
# Strip those flags from consumers while linking against the prebuilt archive.
if(TARGET ncnn)
  get_target_property(_ncnn_iface_opts ncnn INTERFACE_COMPILE_OPTIONS)
  if(_ncnn_iface_opts)
    list(REMOVE_ITEM _ncnn_iface_opts "-fno-rtti" "-fno-exceptions")
    set_target_properties(ncnn PROPERTIES INTERFACE_COMPILE_OPTIONS "${_ncnn_iface_opts}")
  endif()
endif()

function(lmflow_ncnn_apply_warnings target_name)
  if(MSVC)
    target_compile_options(${target_name} PRIVATE /W4)
    target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
  else()
    target_compile_options(${target_name} PRIVATE -Wall -Wextra -Werror)
  endif()
endfunction()

if(LMFLOW_NCNN_BUILD_STATIC)
  add_library(lmflow_ncnn_static STATIC
    src/plugin_static.cc
  )
  target_include_directories(lmflow_ncnn_static
    PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
  )
  if(TARGET lmflow::core_static)
    target_link_libraries(lmflow_ncnn_static PUBLIC lmflow::core_static ncnn)
  else()
    target_link_libraries(lmflow_ncnn_static PUBLIC lmflow::plugin ncnn)
  endif()
  set_target_properties(lmflow_ncnn_static PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(ANDROID)
    # lmflow/flow.hpp uses typeid() for custom packet type registration.
    target_compile_options(lmflow_ncnn_static PRIVATE -frtti)
  endif()
  lmflow_ncnn_apply_warnings(lmflow_ncnn_static)
endif()

if(LMFLOW_NCNN_BUILD_SHARED_PLUGIN)
  if(COMMAND lmflow_add_plugin)
    lmflow_add_plugin(lmflow_ncnn src/plugin.cc)
  else()
    add_library(lmflow_ncnn MODULE src/plugin.cc)
    target_link_libraries(lmflow_ncnn PRIVATE lmflow::plugin)
  endif()
  target_include_directories(lmflow_ncnn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(lmflow_ncnn PRIVATE ncnn)
  lmflow_ncnn_apply_warnings(lmflow_ncnn)
endif()

if(LMFLOW_NCNN_BUILD_TESTS)
  enable_testing()
  find_package(Python3 COMPONENTS Interpreter REQUIRED)

  add_executable(ncnn_plugin_test tests/ncnn_plugin_test.cc)
  target_include_directories(ncnn_plugin_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  if(TARGET lmflow::kernels)
    target_link_libraries(ncnn_plugin_test PRIVATE lmflow::kernels lmflow::core_static ncnn)
  elseif(TARGET lmflow::core_static)
    target_link_libraries(ncnn_plugin_test PRIVATE lmflow::core_static ncnn)
  else()
    target_link_libraries(ncnn_plugin_test PRIVATE lmflow::lmflow ncnn)
  endif()
  lmflow_ncnn_apply_warnings(ncnn_plugin_test)

  set(TINY_PARAM "${CMAKE_CURRENT_SOURCE_DIR}/models/tiny_conv_classifier.param")
  set(TINY_BIN "${CMAKE_CURRENT_SOURCE_DIR}/models/tiny_conv_classifier.bin")

  add_test(
    NAME ncnn_plugin_test
    COMMAND ncnn_plugin_test "${TINY_PARAM}" "${TINY_BIN}"
  )

  if(TARGET lmflow::cli AND TARGET lmflow_ncnn)
    add_test(
      NAME cli_ncnn_contracts
      COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_smoke.py"
        --mode contracts
        --cli $<TARGET_FILE:lmflow::cli>
        --plugin-dir $<TARGET_FILE_DIR:lmflow_ncnn>
    )
    add_test(
      NAME cli_ncnn_pipeline_smoke
      COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_smoke.py"
        --mode pipeline
        --cli $<TARGET_FILE:lmflow::cli>
        --plugin-dir $<TARGET_FILE_DIR:lmflow_ncnn>
        --yaml "${CMAKE_CURRENT_SOURCE_DIR}/pipelines/edge_classify.yaml"
        --param "${TINY_PARAM}"
        --bin "${TINY_BIN}"
        --out-dir "${CMAKE_CURRENT_BINARY_DIR}/cli_smoke_out"
    )
  endif()
endif()
