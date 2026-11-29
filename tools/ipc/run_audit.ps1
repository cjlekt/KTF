param(
    [Parameter(Mandatory)] [string] $KtfExe,
    [Parameter(Mandatory)] [string] $Model,
    [Parameter(Mandatory)] [string] $Summary,
    [string] $ReportRoot = 'D:\KTF\reports',
    [string] $Ffmpeg
)
$ErrorActionPreference = 'Stop'
if (-not $env:KTF_IPC_PYTHON) { throw 'Укажите KTF_IPC_PYTHON' }
$git = { param([string[]]$Arguments) git -C "$PSScriptRoot/../.." @Arguments }
$hash = & $git -Arguments @('rev-parse', '--short', 'HEAD')
if ($LASTEXITCODE -ne 0) { throw 'Не удалось определить версию KTF' }
$branch = & $git -Arguments @('branch', '--show-current')
$root = Join-Path $ReportRoot "$(Get-Date -Format 'yyyy-MM-dd_HHmmss')_KTF-027_$hash"
New-Item -ItemType Directory -Path $root | Out-Null
$summaryData = Get-Content -LiteralPath $Summary -Raw | ConvertFrom-Json -AsHashtable
$summaryData.date = Get-Date -Format o
$summaryData.branch = $branch
$summaryData.commit = $hash
$summaryData.baseline = 'baseline'
$summaryData.candidate = 'candidate'
$summaryData.model = Split-Path $Model -Leaf
$summaryData.hardware = "$(Get-CimInstance Win32_Processor | Select-Object -ExpandProperty Name) · $(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) · $((Get-CimInstance Win32_OperatingSystem).Caption)"
ConvertTo-Json $summaryData -Depth 8 | Set-Content (Join-Path $root 'run.json') -Encoding utf8
$previousMode = $env:KTF_IPC_TISSUE
try {
    foreach ($mode in 'baseline', 'candidate') {
        $env:KTF_IPC_TISSUE = if ($mode -eq 'candidate') { '1' } else { '0' }
        & $KtfExe --ipc-audit $Model (Join-Path $root $mode) 2>&1 | Tee-Object -FilePath (Join-Path $root "$mode.log")
        if ($LASTEXITCODE -ne 0) { throw "Не завершён прогон $mode. Материалы сохранены в $root" }
    }
    $arguments = @((Join-Path $PSScriptRoot 'report.py'), $root)
    if ($Ffmpeg) { $arguments += @('--ffmpeg', $Ffmpeg) }
    & $env:KTF_IPC_PYTHON -B @arguments
    if ($LASTEXITCODE -ne 0) { throw "Не сформирован PDF. Кадры и измерения сохранены в $root" }
    Write-Output (Join-Path $root 'KTF-027.pdf')
} finally {
    $env:KTF_IPC_TISSUE = $previousMode
}
