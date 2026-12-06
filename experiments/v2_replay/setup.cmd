@echo off
setlocal
cd /d "%~dp0"
if not exist ".replay-venv\Scripts\python.exe" (
 python -m venv .replay-venv
 if errorlevel 1 exit /b 1
)
set "P=.replay-venv\Scripts\python.exe"
"%P%" -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 exit /b 1
"%P%" -m pip install "onnxruntime-gpu>=1.23,<2" "mujoco>=3.3,<4.1" "numpy>=1.26,<2.3" "opencv-python>=4.10,<4.14" "omegaconf==2.3.0" "PyYAML>=6,<7" "loguru>=0.7,<1"
exit /b %errorlevel%
