@echo off
setlocal
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "%~dp0ktf-launch.ps1" -Launch
if not errorlevel 1 exit /b 0
echo KAF was not started. Check the active editor build.
pause
exit /b 1
