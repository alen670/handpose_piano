# 手势虚拟钢琴 PowerShell 启动脚本
# 解决 mediapipe C++ 不支持中文路径的问题

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$Junction = "C:\temp_mp_env"
$VenPath = Join-Path $ScriptDir "..\handpose_painter\py39_env"
$VenPath = (Resolve-Path $VenPath).Path

# 如果 junction 不存在，创建它
if (-not (Test-Path "$Junction\Scripts\python.exe")) {
    Write-Host "[SETUP] 创建环境链接（解决中文路径兼容问题）..."
    if (Test-Path $Junction) {
        cmd /c "rmdir `"$Junction`"" 2>$null
    }
    cmd /c "mklink /J `"$Junction`" `"$VenPath`"" 2>$null
    if (-not (Test-Path "$Junction\Scripts\python.exe")) {
        Write-Host "[WARN] 无法创建链接，尝试直接运行..."
        & "$VenPath\Scripts\python.exe" "$ScriptDir\main.py"
        exit $LASTEXITCODE
    }
    Write-Host "[SETUP] 链接创建成功"
}

& "$Junction\Scripts\python.exe" "$ScriptDir\main.py"

