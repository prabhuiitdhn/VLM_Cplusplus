@echo off
rem Builds llama.cpp (CPU) with the portable GCC and then inference_cpp_03_llamacpp. Independent of the main build.bat.
rem Output:  build-llamacpp\app\bin\inference_cpp_03_llamacpp.exe
rem          build-llamacpp\llama\bin\llama-mtmd-cli.exe, llama-quantize.exe   (llama.cpp's own tools)
setlocal
cd /d "%~dp0\.."
set "DEVKIT=%CD%\third_party\w64devkit"
set "LLAMA=%CD%\third_party\llama.cpp"
if not exist "%DEVKIT%\bin\g++.exe" goto no_setup
if not exist "%LLAMA%\CMakeLists.txt" goto no_setup
set "PATH=%DEVKIT%\bin;%PATH%"
where cmake >nul 2>nul || goto no_cmake
where ninja >nul 2>nul || goto no_ninja

cmake -S "%LLAMA%" -B build-llamacpp\llama -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ ^
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF ^
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=ON || exit /b 1
cmake --build build-llamacpp\llama --target llama mtmd llama-quantize llama-mtmd-cli || exit /b 1

cmake -S llamacpp -B build-llamacpp\app -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ ^
  -DLLAMACPP_ROOT="%LLAMA%" -DLLAMACPP_BUILD="%CD%\build-llamacpp\llama" || exit /b 1
cmake --build build-llamacpp\app || exit /b 1
echo.
echo Build finished:  build-llamacpp\app\bin\inference_cpp_03_llamacpp.exe
exit /b 0

:no_setup
echo ERROR: run first:  powershell -ExecutionPolicy Bypass -File llamacpp\setup_llamacpp.ps1
exit /b 1
:no_cmake
echo ERROR: cmake not found. Install it with:  winget install Kitware.CMake
exit /b 1
:no_ninja
echo ERROR: ninja not found. Install it with:  winget install Ninja-build.Ninja
exit /b 1
