param(
    [Parameter(Mandatory)][string]$Binary,
    [Parameter(Mandatory)][string]$Library,
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Output,
    [ValidateSet('control', 'reuse', 'parallel')][string[]]$Variants = @('control', 'reuse', 'parallel'),
    [ValidateRange(1, 20)][int]$Repeats = 3
)
$ErrorActionPreference = 'Stop'
$env:KTF_IPC_PROFILE = '1'
foreach ($variant in $Variants) {
    Remove-Item Env:KTF_IPC_SPARSE_BASELINE, Env:KTF_IPC_PARALLEL_PCG -ErrorAction SilentlyContinue
    if ($variant -eq 'control') { $env:KTF_IPC_SPARSE_BASELINE = '1' }
    if ($variant -eq 'parallel') { $env:KTF_IPC_PARALLEL_PCG = '1' }
    $testRun = @{ Binary=$Binary; Library=$Library; Model=$Model; Output=(Join-Path $Output $variant); Budgets=@(12, 8); Repeats=$Repeats }
    & "$PSScriptRoot/profile_native.ps1" @testRun
}
