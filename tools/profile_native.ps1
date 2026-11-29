param(
    [Parameter(Mandatory)][string]$Binary,
    [Parameter(Mandatory)][string]$Library,
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Output,
    [int[]]$Budgets = @(1, 2, 4, 6, 8, 12),
    [ValidateRange(1, 20)][int]$Repeats = 3
)
$ErrorActionPreference = 'Stop'
$env:KTF_IPC_NATIVE = (Resolve-Path -LiteralPath $Library).Path
$env:KTF_IPC_TISSUE = '1'
$env:KTF_AUDIT_COORDS = '1'
Remove-Item Env:KTF_CORE_SYNC, Env:KTF_CORE_THREADS, Env:KTF_NATIVE_THREADS, Env:KTF_IPC_PYTHON -ErrorAction SilentlyContinue
foreach ($budget in $Budgets) {
    $env:KTF_THREADS = [string]$budget
    $folder = Join-Path $Output ("threads-{0:D2}" -f $budget)
    & "$PSScriptRoot/profile_core.ps1" -Binary $Binary -Model $Model -Output $folder -Repeats $Repeats
}
