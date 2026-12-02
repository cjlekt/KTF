@echo off
setlocal
chcp 65001 >nul

set "KTF_BONE_LAB_ROOT=D:\KTF"
set "KTF_BONE_LAB_EXE=%KTF_BONE_LAB_ROOT%\work\kaf-afr-v3-target\debug\ktf.exe"
rem Validated AFR V3 build. Mesh and guide resources are embedded in the EXE.
set "KTF_BONE_LAB_SHA256=849D00FF567C808DE34E75A18C61410B2E2F80835C8E14EEC8E09D343082EF2E"

if not exist "%KTF_BONE_LAB_EXE%" (
    echo Ошибка: сборка лаборатории костей не найдена.
    echo Ожидаемый файл: "%KTF_BONE_LAB_EXE%"
    goto :failed
)

"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command "try { $file = [IO.File]::OpenRead($env:KTF_BONE_LAB_EXE); try { $sha = [Security.Cryptography.SHA256]::Create(); $hash = [BitConverter]::ToString($sha.ComputeHash($file)).Replace('-', ''); if ($hash -eq $env:KTF_BONE_LAB_SHA256) { exit 0 } } finally { $file.Dispose() } } catch {} ; exit 1"
if errorlevel 1 (
    echo Ошибка: не удалось подтвердить сборку со встроенными ресурсами ретопологии.
    echo Сборка заменена, повреждена или недоступна для чтения.
    echo Восстановите проверенный файл: "%KTF_BONE_LAB_EXE%"
    goto :failed
)

pushd "%KTF_BONE_LAB_ROOT%"
if errorlevel 1 (
    echo Ошибка: не удалось открыть рабочую папку "%KTF_BONE_LAB_ROOT%".
    goto :failed
)

"%KTF_BONE_LAB_EXE%" --bone-lab
set "KTF_BONE_LAB_EXIT=%errorlevel%"
popd
if not "%KTF_BONE_LAB_EXIT%"=="0" (
    echo Ошибка запуска или работы лаборатории. Код завершения: %KTF_BONE_LAB_EXIT%.
    pause
    exit /b %KTF_BONE_LAB_EXIT%
)
exit /b 0

:failed
pause
exit /b 1
