@echo off
setlocal EnableExtensions DisableDelayedExpansion
for /f "tokens=2 delims=:" %%c in ('chcp') do set "oldcp=%%c"
chcp 65001 >nul
set "WSL_UTF8=1"
set "rc=2"
set "interactive="
set "mode="
if not "%~2"=="" goto usage
if "%~1"=="" (
    set "interactive=1"
    set "mode=prompt"
)
if /i "%~1"=="check" set "mode=check"
if /i "%~1"=="status" set "mode=status"
if /i "%~1"=="pause" set "mode=pause"
if /i "%~1"=="train" set "mode=train"
if /i "%~1"=="probe" set "mode=probe"
if defined mode goto launch
:usage
echo 用法  一键训练.cmd [check ^| status ^| pause ^| probe ^| train]
goto finish

:launch
where.exe wsl.exe >nul 2>&1
if errorlevel 1 (
    echo 请在管理员 PowerShell 运行 wsl --install -d Ubuntu-24.04 ，重启后打开 Ubuntu 设置用户名和密码。
    goto finish
)
if exist "%~dp0.wsl\pi05-oneclick.sh" if exist "%~dp0run-lerobot.cmd" goto local
set "distro="
wsl.exe -d Ubuntu-24.04 --exec /bin/true <nul >nul 2>&1
if not errorlevel 1 set "distro=-d Ubuntu-24.04"
wsl.exe %distro% --cd "%~dp0." --exec /bin/bash tools/study11.sh %mode%
goto result

:local
call "%~dp0run-lerobot.cmd" study11 %mode%

:result
set "rc=%errorlevel%"
if not "%rc%"=="0" echo 请查看上方提示。若未安装 Ubuntu，请在管理员 PowerShell 运行 wsl --install -d Ubuntu-24.04 后重启。

:finish
if defined interactive pause
if defined oldcp chcp %oldcp% >nul
exit /b %rc%
