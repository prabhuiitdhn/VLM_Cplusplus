cmake_minimum_required(VERSION 3.20)
project(staff_vlm_inference LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
if(MSVC)
  add_compile_options(/W3 /utf-8 /EHsc /permissive-)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
  add_compile_options(-Wall -Wextra -O2)
endif()

# ---- dependencies (see README.md) -------------------------------------------------------------
set(ORT_ROOT "${CMAKE_SOURCE_DIR}/third_party/onnxruntime" CACHE PATH "ONNX Runtime C++ SDK folder (include/, lib/)")
set(TENSORRT_ROOT "" CACHE PATH "TensorRT SDK folder (enables inference_cpp_02_tensorrt)")
set(CUDA_ROOT "" CACHE PATH "CUDA toolkit folder (needed with TENSORRT_ROOT)")
set(LLAMACPP_ROOT "" CACHE PATH "llama.cpp source+build folder (enables inference_cpp_03_llamacpp)")
set(LLAMACPP_BUILD "" CACHE PATH "llama.cpp build folder that holds the libs")

find_library(ORT_LIB onnxruntime PATHS "${ORT_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

# ---- core: json, tokenizer, image, prompt, config (no ML runtime needed) --------------------------
add_library(vlmcore STATIC
  src/core/tokenizer.cpp src/core/image.cpp src/core/config.cpp src/core/prompt.cpp)
target_include_directories(vlmcore PUBLIC src third_party)

# ---- quantization + kv-cache math (pure C++) ---------------------------------------------------
add_library(vlmquant STATIC src/quant/safetensors.cpp)
target_include_directories(vlmquant PUBLIC src third_party)
target_link_libraries(vlmquant PUBLIC vlmcore)

# ---- engine: ONNX Runtime vision encoder + decoder + pipeline -----------------------------------
add_library(vlmengine STATIC
  src/engine/ort_vision_encoder.cpp src/engine/ort_decoder.cpp src/engine/vlm_pipeline.cpp)
target_include_directories(vlmengine PUBLIC src "${ORT_ROOT}/include")
target_link_libraries(vlmengine PUBLIC vlmcore "${ORT_LIB}")

function(add_app target source)
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE ${ARGN})
  if(WIN32)
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ORT_ROOT}/lib/onnxruntime.dll" "$<TARGET_FILE_DIR:${target}>")
  endif()
endfunction()

# ---- one file per inference way ---------------------------------------------------------------
add_app(inference_cpp_01_onnxruntime "src/apps/inference_c++_01_onnxruntime.cpp" vlmengine)

if(EXISTS "${CMAKE_SOURCE_DIR}/src/apps/inference_c++_02_tensorrt.cpp" AND TENSORRT_ROOT AND CUDA_ROOT)
  add_app(inference_cpp_02_tensorrt "src/apps/inference_c++_02_tensorrt.cpp" vlmengine)
  target_include_directories(inference_cpp_02_tensorrt PRIVATE "${TENSORRT_ROOT}/include" "${CUDA_ROOT}/include")
  file(GLOB TRT_LIBS "${TENSORRT_ROOT}/lib/nvinfer_10.lib" "${TENSORRT_ROOT}/lib/nvonnxparser_10.lib"
                     "${TENSORRT_ROOT}/lib/nvinfer.lib" "${TENSORRT_ROOT}/lib/nvonnxparser.lib")
  target_link_libraries(inference_cpp_02_tensorrt PRIVATE ${TRT_LIBS} "${CUDA_ROOT}/lib/x64/cudart.lib")
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/src/apps/inference_c++_03_llamacpp.cpp" AND LLAMACPP_ROOT AND LLAMACPP_BUILD)
  add_executable(inference_cpp_03_llamacpp "src/apps/inference_c++_03_llamacpp.cpp")
  target_include_directories(inference_cpp_03_llamacpp PRIVATE
    "${LLAMACPP_ROOT}/include" "${LLAMACPP_ROOT}/ggml/include" "${LLAMACPP_ROOT}/tools/mtmd")
  target_link_directories(inference_cpp_03_llamacpp PRIVATE "${LLAMACPP_BUILD}/src" "${LLAMACPP_BUILD}/ggml/src"
                          "${LLAMACPP_BUILD}/tools/mtmd" "${LLAMACPP_BUILD}/bin")
  target_link_libraries(inference_cpp_03_llamacpp PRIVATE llama mtmd ggml ggml-base ggml-cpu vlmcore)
endif()

foreach(n 04_vllm_client 05_trtllm_client)
  if(EXISTS "${CMAKE_SOURCE_DIR}/src/apps/inference_c++_${n}.cpp")
    add_app(inference_cpp_${n} "src/apps/inference_c++_${n}.cpp" vlmcore)
    if(WIN32)
      target_link_libraries(inference_cpp_${n} PRIVATE ws2_32)
    endif()
  endif()
endforeach()

foreach(n 06_quant_int8 07_quant_fp8 08_quant_int4_awq_gptq 09_kv_cache)
  if(EXISTS "${CMAKE_SOURCE_DIR}/src/apps/inference_c++_${n}.cpp")
    add_app(inference_cpp_${n} "src/apps/inference_c++_${n}.cpp" vlmquant vlmengine)
  endif()
endforeach()

# ---- tests (no model files needed) -------------------------------------------------------------
if(EXISTS "${CMAKE_SOURCE_DIR}/tests/mock_openai_server.cpp")
  add_executable(mock_openai_server tests/mock_openai_server.cpp)
  target_include_directories(mock_openai_server PRIVATE src third_party)
  if(WIN32)
    target_link_libraries(mock_openai_server PRIVATE ws2_32)
  endif()
endif()

enable_testing()
if(EXISTS "${CMAKE_SOURCE_DIR}/tests/test_core.cpp")
  add_executable(test_core tests/test_core.cpp)
  target_link_libraries(test_core PRIVATE vlmquant)
  add_test(NAME core COMMAND test_core)
endif()
