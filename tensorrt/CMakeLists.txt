cmake_minimum_required(VERSION 3.20)
project(vlm_tensorrt LANGUAGES CXX)

# Independent project: builds only inference_cpp_02_tensorrt (TensorRT vision encoder + ONNX Runtime decoder).
# It compiles the shared sources of the main project directly, so it does not depend on the main build folder.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
if(MSVC)
  add_compile_options(/W3 /utf-8 /EHsc /permissive-)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()

get_filename_component(REPO "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(ORT_ROOT "${REPO}/third_party/onnxruntime" CACHE PATH "ONNX Runtime SDK (run setup_third_party.ps1)")
set(TENSORRT_ROOT "" CACHE PATH "TensorRT 10.x SDK folder (contains include/ and lib/)")
set(CUDA_ROOT "$ENV{CUDA_PATH}" CACHE PATH "CUDA toolkit folder (contains include/ and lib/x64/)")
set(TRT_EXTRA_INCLUDE "" CACHE PATH "extra include folder (only needed if NvOnnxParser.h is not under TENSORRT_ROOT/include)")
option(TRT_COMPILE_ONLY "only compile (no linking, no TensorRT/CUDA libraries needed)" OFF)

if(NOT EXISTS "${TENSORRT_ROOT}/include/NvInfer.h")
  message(FATAL_ERROR "TENSORRT_ROOT is not set or has no include/NvInfer.h: '${TENSORRT_ROOT}'")
endif()
if(NOT EXISTS "${CUDA_ROOT}/include/cuda_runtime_api.h")
  message(FATAL_ERROR "CUDA_ROOT is not set or has no include/cuda_runtime_api.h: '${CUDA_ROOT}'")
endif()
find_library(ORT_LIB onnxruntime PATHS "${ORT_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

set(SRCS
  "${REPO}/src/apps/inference_c++_02_tensorrt.cpp"
  "${REPO}/src/core/tokenizer.cpp" "${REPO}/src/core/image.cpp" "${REPO}/src/core/config.cpp" "${REPO}/src/core/prompt.cpp"
  "${REPO}/src/engine/ort_vision_encoder.cpp" "${REPO}/src/engine/ort_decoder.cpp" "${REPO}/src/engine/vlm_pipeline.cpp")
set(INCS "${REPO}/src" "${REPO}/third_party" "${ORT_ROOT}/include" "${TENSORRT_ROOT}/include" "${CUDA_ROOT}/include")
if(TRT_EXTRA_INCLUDE)
  list(APPEND INCS "${TRT_EXTRA_INCLUDE}")
endif()

if(TRT_COMPILE_ONLY)
  add_library(inference_cpp_02_tensorrt_objects OBJECT ${SRCS})
  target_include_directories(inference_cpp_02_tensorrt_objects PRIVATE ${INCS})
else()
  find_library(NVINFER NAMES nvinfer_10 nvinfer PATHS "${TENSORRT_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  find_library(NVONNXPARSER NAMES nvonnxparser_10 nvonnxparser PATHS "${TENSORRT_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  find_library(CUDART cudart PATHS "${CUDA_ROOT}/lib/x64" NO_DEFAULT_PATH REQUIRED)
  add_executable(inference_cpp_02_tensorrt ${SRCS})
  target_include_directories(inference_cpp_02_tensorrt PRIVATE ${INCS})
  target_link_libraries(inference_cpp_02_tensorrt PRIVATE ${ORT_LIB} ${NVINFER} ${NVONNXPARSER} ${CUDART})
  add_custom_command(TARGET inference_cpp_02_tensorrt POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_ROOT}/lib/onnxruntime.dll" "$<TARGET_FILE_DIR:inference_cpp_02_tensorrt>")
endif()
