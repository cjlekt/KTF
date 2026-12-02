@echo off
setlocal
chcp 65001 >nul

set "KTF_BONE_LAB_ROOT=D:\KTF"
set "KTF_BONE_LAB_EXE=%KTF_BONE_LAB_ROOT%\work\kaf-afr-v2-target\debug\ktf.exe"
rem Validated AFR V2 build. Mesh and guide resources are embedded in the EXE.
set "KTF_BONE_LAB_SHA256=45DF822D55CE13534C6344343B0638D3C71D8FEF3792EACE769F1CDB5E2EA648"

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
