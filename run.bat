@echo off
chcp 65001 >nul
echo ================================
echo   手势虚拟钢琴 Virtual Piano
echo ================================
echo.

cd /d "%~dp0"

REM 解决 mediapipe 不支持中文路径的问题
REM 在 C:\temp_mp_env 创建目录链接（junction）
set JUNCTION=C:\temp_mp_env
set VENV=..\handpose_painter\py39_env

if not exist "%JUNCTION%\Scripts\python.exe" (
    echo [SETUP] 正在创建环境链接（解决中文路径兼容问题）...
    if exist "%JUNCTION%" rmdir "%JUNCTION%" 2>nul
    mklink /J "%JUNCTION%" "%~dp0%VENV%" >nul 2>&1
    if errorlevel 1 (
        echo [WARN] 无法创建链接，尝试直接运行...
        "%VENV%\Scripts\python.exe" main.py
        pause
        exit /b %errorlevel%
    )
    echo [SETUP] 链接创建成功
)

echo 正在启动...
echo 按 H 显示帮助  按 Q 退出
echo.

"%JUNCTION%\Scripts\python.exe" main.py

pause
