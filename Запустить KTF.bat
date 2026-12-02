@echo off
setlocal
rem Visual Anatomy Editor V1 build from 3183012.
for %%I in ("%~dp0.") do set "KTF_ROOT=%%~fI"
rem The experimental Git worktree shares the build with the main checkout.
if not exist "%KTF_ROOT%\work\visual-anatomy-editor-v1\KAF.exe" (
    for %%I in ("%~dp0..\..") do if exist "%%~fI\work\visual-anatomy-editor-v1\KAF.exe" set "KTF_ROOT=%%~fI"
)
set "KTF_EXE=%KTF_ROOT%\work\visual-anatomy-editor-v1\KAF.exe"
set "KTF_SHA256=F8B5CBF58128D47D934B5AC2551068DDC09DB81109D2198615649DAB0E5DAA11"

if not exist "%KTF_EXE%" (
    echo KAF Visual Anatomy Editor V1 build was not found:
    echo "%KTF_EXE%"
    goto :failed
)

"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "try { $file = [IO.File]::OpenRead($env:KTF_EXE); try { $sha = [Security.Cryptography.SHA256]::Create(); $hash = [BitConverter]::ToString($sha.ComputeHash($file)).Replace([string][char]45, [string]::Empty); if ($hash -eq $env:KTF_SHA256) { exit 0 } } finally { $file.Dispose() } } catch {} ; exit 1"
if errorlevel 1 (
    echo KAF executable does not match the verified build from 3183012:
    echo "%KTF_EXE%"
    goto :failed
)

start "" /D "%KTF_ROOT%" "%KTF_EXE%"
if errorlevel 1 (
    echo Could not start KAF Visual Anatomy Editor V1.
    goto :failed
)
exit /b 0

:failed
pause
exit /b 1
