@echo off
rem Builds inference_cpp_02_tensorrt (independent of the main build).
rem   tensorrt\build_tensorrt.bat <TensorRT folder> [<CUDA folder>]
rem   e.g.  tensorrt\build_tensorrt.bat C:\TensorRT-10.13.3.9 "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
rem CUDA folder defaults to the CUDA_PATH environment variable that the CUDA installer sets.
rem Output: build-tensorrt\bin\inference_cpp_02_tensorrt.exe   (run it with tensorrt\run_tensorrt.bat)
rem Extra CMake options go into the CMAKE_EXTRA environment variable, e.g.
rem   set CMAKE_EXTRA=-DTRT_COMPILE_ONLY=ON -DTRT_EXTRA_INCLUDE=C:\headers
setlocal
cd /d "%~dp0\.."
set "TRT=%~1"
set "CUDA=%~2"
if not defined TRT goto usage
if not defined CUDA set "CUDA=%CUDA_PATH%"
if not defined CUDA goto usage
shift
shift

if defined VCVARS goto have_vcvars
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto no_vs
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto no_vs
set "VCVARS=%VSDIR%\VC\Auxiliary\Build\vcvars64.bat"
:have_vcvars
if not exist "%VCVARS%" goto no_vs
call "%VCVARS%" >nul || exit /b 1
where cmake >nul 2>nul || goto no_tools
where ninja >nul 2>nul || goto no_tools
if not exist "third_party\onnxruntime\include" goto no_ort

:run
cmake -S tensorrt -B build-tensorrt -G Ninja -DCMAKE_BUILD_TYPE=Release -DTENSORRT_ROOT="%TRT%" -DCUDA_ROOT="%CUDA%" %CMAKE_EXTRA% || exit /b 1
cmake --build build-tensorrt || exit /b 1
echo.
echo Build finished. Run with:  tensorrt\run_tensorrt.bat "%TRT%" --image input_images\image_1.jpg
exit /b 0

:usage
echo usage: tensorrt\build_tensorrt.bat ^<TensorRT folder^> [^<CUDA folder^>]
exit /b 1
:no_vs
echo ERROR: Visual Studio C++ tools not found. See the main README, Step 0.
exit /b 1
:no_tools
echo ERROR: cmake or ninja not found. See the main README, Step 0.
exit /b 1
:no_ort
echo ERROR: third_party\onnxruntime is missing. Run first:  powershell -ExecutionPolicy Bypass -File setup_third_party.ps1
exit /b 1
