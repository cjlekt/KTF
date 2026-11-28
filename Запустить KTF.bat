@echo off
setlocal
set "KTF_EXE=%~dp0work\target\release\ktf.exe"
if not exist "%KTF_EXE%" (
    echo KTF executable was not found:
    echo "%KTF_EXE%"
    pause
    exit /b 1
)
start "" /D "%~dp0." "%KTF_EXE%" --rigged-demo
exit /b %errorlevel%
