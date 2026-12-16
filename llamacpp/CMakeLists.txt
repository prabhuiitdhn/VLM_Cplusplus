cmake_minimum_required(VERSION 3.20)
project(vlm_llamacpp C CXX)

# Independent project: builds only inference_cpp_03_llamacpp against an already built llama.cpp (see build_llamacpp.bat).
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

get_filename_component(REPO "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(LLAMACPP_ROOT "${REPO}/third_party/llama.cpp" CACHE PATH "llama.cpp source folder")
set(LLAMACPP_BUILD "${REPO}/build-llamacpp/llama" CACHE PATH "llama.cpp build folder (static libraries)")

# static libraries produced by the llama.cpp build; the linker group resolves their circular dependencies
file(GLOB_RECURSE LLAMA_LIBS "${LLAMACPP_BUILD}/*.a")
set(WANTED llama mtmd ggml ggml-base ggml-cpu vendor-wuffs vendor-hash)
set(LINK_LIBS "")
foreach(w ${WANTED})
  foreach(lib ${LLAMA_LIBS})
    get_filename_component(n "${lib}" NAME)
    if(n STREQUAL "lib${w}.a" OR n STREQUAL "${w}.a")
      list(APPEND LINK_LIBS "${lib}")
    endif()
  endforeach()
endforeach()
if(NOT LINK_LIBS)
  message(FATAL_ERROR "No llama.cpp static libraries found in ${LLAMACPP_BUILD}. Run build_llamacpp.bat first.")
endif()

add_executable(inference_cpp_03_llamacpp
  "${REPO}/src/apps/inference_c++_03_llamacpp.cpp"
  "${REPO}/src/core/image.cpp")
target_include_directories(inference_cpp_03_llamacpp PRIVATE
  "${REPO}/src" "${REPO}/third_party"
  "${LLAMACPP_ROOT}/include" "${LLAMACPP_ROOT}/ggml/include" "${LLAMACPP_ROOT}/tools/mtmd")
target_link_libraries(inference_cpp_03_llamacpp PRIVATE
  -Wl,--start-group ${LINK_LIBS} -Wl,--end-group
  -static -static-libgcc -static-libstdc++ -fopenmp psapi)
