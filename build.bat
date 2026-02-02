@echo off
setlocal EnableDelayedExpansion

echo [INFO] Starting build process for ChaoticVMMiner...

:: 1. Check for CMake
where cmake >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] CMake not found in PATH.
    echo [INFO] Attempting to find CMake in standard locations...
    if exist "C:\Program Files\CMake\bin\cmake.exe" (
        set "PATH=%PATH%;C:\Program Files\CMake\bin"
        echo [INFO] Added CMake to PATH.
    ) else (
        echo [FATAL] CMake not found. Please install CMake or add it to PATH.
        exit /b 1
    )
)

:: 2. Check for CUDA Toolkit (NVCC)
where nvcc >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] NVCC not found in PATH.
    echo [INFO] Checking CUDA_PATH environment variable...
    if defined CUDA_PATH (
        echo [INFO] CUDA_PATH is set to: !CUDA_PATH!
        set "PATH=%PATH%;!CUDA_PATH!\bin"
        echo [INFO] Added CUDA bin to PATH.
    ) else (
        echo [WARN] CUDA_PATH not set. Searching standard directories...
        :: Try to find latest CUDA version
        for /d %%D in ("C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*") do (
            set "LATEST_CUDA=%%D"
        )
        if defined LATEST_CUDA (
            echo [INFO] Found CUDA at: !LATEST_CUDA!
            set "PATH=%PATH%;!LATEST_CUDA!\bin"
            set "CUDA_PATH=!LATEST_CUDA!"
        ) else (
            echo [FATAL] CUDA Toolkit not found. Please install CUDA Toolkit.
            exit /b 1
        )
    )
)

:: Verify NVCC again
where nvcc >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [FATAL] NVCC still not found even after path adjustment.
    exit /b 1
)
echo [INFO] NVCC found.

:: 3. Setup Visual Studio Environment (if needed)
:: CMake usually handles this, but if ninja is not used, we might need msbuild.
:: Let CMake generate VS solution, it handles environment best.

:: 4. Build Directory
if not exist "build" mkdir build
cd build

:: 5. Run CMake
echo [INFO] Running CMake configuration...
:: Force CMAKE_CUDA_ARCHITECTURES if not detected
cmake .. -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=native
if %ERRORLEVEL% neq 0 (
    echo [WARN] VS 2022 generator failed. Trying VS 2019...
    cmake .. -G "Visual Studio 16 2019" -A x64 -DCMAKE_CUDA_ARCHITECTURES=native
    if %ERRORLEVEL% neq 0 (
         echo [WARN] VS 2019 failed. Trying default...
         cmake ..
         if %ERRORLEVEL% neq 0 (
            echo [FATAL] CMake configuration failed.
            cd ..
            exit /b 1
         )
    )
)

:: 6. Build
echo [INFO] Building project (Release)...
cmake --build . --config Release
if %ERRORLEVEL% neq 0 (
    echo [FATAL] Build failed.
    cd ..
    exit /b 1
)

echo [SUCCESS] Build completed successfully.
echo [INFO] Executable location: build\Release\cuda_miner.exe

endlocal
