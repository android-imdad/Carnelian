@echo off
rem Carnelian for one AMD Radeon RX 7900 XTX (gfx1100) on Windows: the same build settings as the tested release.
rem
rem 1. Set REPO below to your Carnelian checkout (the windows-7900xtx branch). Use a folder with no spaces in its path.
rem 2. Double-click this file, or run it from a normal Command Prompt (no admin rights needed).
rem 3. The first build downloads ROCm from AMD's Python wheel index into %REPO%\.rocm-win (about 7 GB) and takes a while.
rem    Later builds reuse it and only compile what changed.
rem Result: %REPO%\dist\strata-windows-x64-hip\ (strata.exe + the ROCm DLLs) and %REPO%\dist\strata-windows-x64-hip.zip
rem
rem Needs: Visual Studio 2022 Build Tools with "Desktop development with C++" (and its "C++ CMake tools for Windows"),
rem Python 3.10 or newer, Git. See WINDOWS_GUIDE.md.
rem To change a build setting later, delete %REPO%\build-hip-win first: the settings below are read when it is created.

setlocal
set "REPO=C:\AI\Carnelian"

if not "%REPO: =%"=="%REPO%" (echo The path "%REPO%" has a space in it. Move Carnelian to a path with no spaces, like C:\AI\Carnelian. & exit /b 1)
if not exist "%REPO%\terminal\tools\hip\build_windows.bat" (echo Carnelian was not found in %REPO%. Set REPO at the top of this file. & exit /b 1)

rem The tested settings (do not change them if you want the measured, bit-exact build):
set "STRATA_HIP_ARCHS=gfx1100"
set "STRATA_HIP_EXTRA_FLAGS=-DSTRATA_HIP_EXP_LAYOUTS -DSTRATA_HIP_MMVQ_IL"
set "STRATA_CMAKE_EXTRA=-DSTRATA_GEOMETRY=q4_lite -DSTRATA_KV_FP8=OFF"
set "STRATA_NO_SPLIT=1"
set "STRATA_NO_VISION=1"

rem Optional: a specific Visual Studio folder (default: the newest one found)
rem set "STRATA_VS=C:\Program Files\Microsoft Visual Studio\2022\BuildTools"

echo Building Carnelian for the RX 7900 XTX in %REPO% ...
call "%REPO%\terminal\tools\hip\build_windows.bat"
if errorlevel 1 (echo. & echo BUILD FAILED. Read the messages above. & exit /b 1)
echo.
echo Build OK: %REPO%\dist\strata-windows-x64-hip\strata.exe
echo Next: copy the contents of %REPO%\dist\strata-windows-x64-hip into %REPO%\dist\eng (WINDOWS_GUIDE.md, step 5).
endlocal
