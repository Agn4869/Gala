@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "MKL_THREADING_LAYER=SEQUENTIAL"
set "REPLAY_PY=python"
if exist ".replay-venv\Scripts\python.exe" set "REPLAY_PY=.replay-venv\Scripts\python.exe"
"%REPLAY_PY%" -c "import torch, mujoco, cv2, omegaconf, yaml, loguru, onnxruntime as ort; assert 'CUDAExecutionProvider' in ort.get_available_providers()" >nul 2>&1
if errorlevel 1 (
 echo Run setup.cmd once to create a separate playback environment, then retry run.cmd.
 exit /b 1
)
"%REPLAY_PY%" replay.py --device cuda --open-video %*
exit /b %errorlevel%
