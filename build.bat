@echo off
rem Configure + build everything with the Visual Studio C++ compiler and Ninja.
rem   build.bat                                      -> build\bin\*.exe
rem   build.bat -DTENSORRT_ROOT=... -DCUDA_ROOT=...  (extra CMake options are passed through)
rem Set VCVARS to your own vcvars64.bat if Visual Studio is not found automatically.
setlocal
cd /d "%~dp0"

if defined VCVARS goto have_vcvars
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto no_vs
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto no_vs
set "VCVARS=%VSDIR%\VC\Auxiliary\Build\vcvars64.bat"

:have_vcvars
if not exist "%VCVARS%" goto no_vs
call "%VCVARS%" >nul || exit /b 1

where cmake >nul 2>nul || goto no_cmake
where ninja >nul 2>nul || goto no_ninja
if not exist "third_party\onnxruntime\include" goto no_ort

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release %* || exit /b 1
cmake --build build || exit /b 1
echo.
echo Build finished. Executables are in build\bin
exit /b 0

:no_vs
echo ERROR: Visual Studio C++ tools not found. Install "Build Tools for Visual Studio" with the "Desktop development with C++" workload,
echo        or set VCVARS to the full path of your vcvars64.bat.
exit /b 1
:no_cmake
echo ERROR: cmake not found. Install it with:  winget install Kitware.CMake
exit /b 1
:no_ninja
echo ERROR: ninja not found. Install it with:  winget install Ninja-build.Ninja
exit /b 1
:no_ort
echo ERROR: third_party\onnxruntime is missing. Run first:  powershell -ExecutionPolicy Bypass -File setup_third_party.ps1
exit /b 1
