@echo off
rem Runs inference_cpp_02_tensorrt with the TensorRT DLLs on PATH.
rem   tensorrt\run_tensorrt.bat <TensorRT folder> [program options...]
rem   e.g.  tensorrt\run_tensorrt.bat C:\TensorRT-10.13.3.9 --image input_images\image_1.jpg --precision fp16
setlocal
cd /d "%~dp0\.."
if "%~1"=="" (echo usage: tensorrt\run_tensorrt.bat ^<TensorRT folder^> [options] & exit /b 1)
set "PATH=%~1\lib;%CUDA_PATH%\bin;%PATH%"
shift
set "ARGS="
:collect
if "%~1"=="" goto run
set "ARGS=%ARGS% %1"
shift
goto collect
:run
build-tensorrt\bin\inference_cpp_02_tensorrt.exe %ARGS%
