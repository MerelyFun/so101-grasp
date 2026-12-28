@echo off
setlocal EnableExtensions DisableDelayedExpansion
for /f "tokens=2 delims=:" %%c in ('chcp') do set "oldcp=%%c"
chcp 65001 >nul
call "%~dp0一键训练.cmd" pause
set "rc=%errorlevel%"
pause
if defined oldcp chcp %oldcp% >nul
exit /b %rc%
