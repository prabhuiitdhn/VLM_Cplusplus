@echo off
rem Configure + build with MSVC and Ninja. Extra CMake flags can be passed, e.g.
rem   build.bat -DTENSORRT_ROOT=C:/TensorRT-10.x -DCUDA_ROOT="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.4"
if "%VCVARS%"=="" set "VCVARS=C:\LegacyApp\Microsoft Visual Studio\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS%" >nul || exit /b 1
cd /d "%~dp0"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release %* || exit /b 1
cmake --build build || exit /b 1
