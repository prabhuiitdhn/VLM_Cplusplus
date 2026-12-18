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
# TensorRT (02) and llama.cpp (03) are separate projects: see tensorrt/ and llamacpp/.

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
add_app(vision_encoder_inputs_to_bin "src/apps/vision_encoder_inputs_to_bin.cpp" vlmcore)
add_app(embed_tokens_inputs_to_bin "src/apps/embed_tokens_inputs_to_bin.cpp" vlmcore)
add_app(decoder_model_merged_inputs_to_bin "src/apps/decoder_model_merged_inputs_to_bin.cpp" vlmengine)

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
