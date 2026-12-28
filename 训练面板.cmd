@echo off
setlocal EnableExtensions DisableDelayedExpansion
for /f "tokens=2 delims=:" %%c in ('chcp') do set "oldcp=%%c"
chcp 65001 >nul
set "WSL_UTF8=1"
set "rc=2"
set "option="
if not "%~2"=="" goto usage
if /i "%~1"=="--no-open" set "option=--no-open"
if not "%~1"=="" if not defined option goto usage
where.exe wsl.exe >nul 2>&1
if errorlevel 1 goto missing
set "distro=-d Ubuntu-24.04"
wsl.exe %distro% --exec /bin/true <nul >nul 2>&1
if errorlevel 1 set "distro="
set "account="
wsl.exe %distro% --exec /bin/bash -c "test $EUID -eq 0 && id -u lerobot" <nul >nul 2>&1
if not errorlevel 1 set "account=-u lerobot"
if exist "%~dp0.wsl\pi05-oneclick.sh" if exist "%~dp0run-lerobot.cmd" set "account=-u lerobot"
wsl.exe %distro% %account% --cd "%~dp0." --exec /bin/bash tools/panel.sh %option%
set "rc=%errorlevel%"
goto finish

:usage
echo 用法  训练面板.cmd [--no-open]
goto finish

:missing
echo 请先在管理员 PowerShell 执行 wsl --install -d Ubuntu-24.04 并配置普通用户。

:finish
if not "%rc%"=="0" if "%~1"=="" pause
if defined oldcp chcp %oldcp% >nul
exit /b %rc%
