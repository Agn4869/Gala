@echo off
setlocal
pushd "%~dp0"
chcp 65001 >nul
python -X utf8 console.py
if errorlevel 1 pause
popd
