param(
    [Parameter(Mandatory)][string]$Binary,
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Output,
    [ValidateRange(1, 20)][int]$Repeats = 3
)
$ErrorActionPreference = 'Stop'
$Binary = (Resolve-Path -LiteralPath $Binary).Path
$Model = (Resolve-Path -LiteralPath $Model).Path
New-Item -ItemType Directory -Path $Output -Force | Out-Null
$Output = (Resolve-Path -LiteralPath $Output).Path
$dumpTool = $null
if ($env:KTF_AUDIT_PROCDUMP) {
    $dumpTool = (Resolve-Path -LiteralPath $env:KTF_AUDIT_PROCDUMP).Path
    $signature = Get-AuthenticodeSignature -FilePath $dumpTool
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'CN=Microsoft Corporation' -or
        (Split-Path -Leaf $dumpTool) -notmatch '^procdump(64|64a)?\.exe$') {
        throw 'KTF_AUDIT_PROCDUMP must point to a signed Microsoft ProcDump.'
    }
}

foreach ($run in 1..$Repeats) {
    $folder = Join-Path $Output ('run-{0:D2}' -f $run)
    New-Item -ItemType Directory -Path $folder | Out-Null
    $launch = @{
        FilePath = $Binary
        ArgumentList = @('--ipc-audit', ('"{0}"' -f $Model), ('"{0}"' -f (Join-Path $folder 'capture')))
        PassThru = $true
        WindowStyle = 'Hidden'
        RedirectStandardOutput = "$folder/stdout.log"
        RedirectStandardError = "$folder/stderr.log"
    }
    $viewer = Start-Process @launch
    if ($dumpTool) {
        $dumps = Join-Path $folder 'dumps'
        New-Item -ItemType Directory -Path $dumps | Out-Null
        Start-Process -FilePath $dumpTool -WindowStyle Hidden -ArgumentList @(
            '-accepteula', '-e', '-n', '1', $viewer.Id, ('"{0}"' -f $dumps)
        ) -RedirectStandardOutput "$folder/procdump.log" -RedirectStandardError "$folder/procdump-error.log"
    }
    $lastCpu = @{}
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $deadline = [TimeSpan]::FromMinutes(15)
    while (!$viewer.HasExited -and $clock.Elapsed -lt $deadline) {
        $child = Get-CimInstance Win32_Process -Filter "ParentProcessId = $($viewer.Id)" |
            Where-Object Name -Like 'python*' | Select-Object -First 1
        $worker = if ($child) { Get-Process -Id $child.ProcessId -ErrorAction SilentlyContinue }
        foreach ($process in @($viewer, $worker)) {
            if (!$process -or $process.HasExited) { continue }
            $process.Refresh()
            $active = 0
            foreach ($thread in $process.Threads) {
                try { $cpu = $thread.TotalProcessorTime.TotalMilliseconds } catch { continue }
                $key = '{0}-{1}' -f $process.Id, $thread.Id
                if ($lastCpu.ContainsKey($key) -and $cpu -gt $lastCpu[$key]) { $active++ }
                $lastCpu[$key] = $cpu
            }
            [ordered]@{
                time = Get-Date -Format o
                elapsed_ms = $clock.Elapsed.TotalMilliseconds
                process = if ($process.Id -eq $viewer.Id) { 'viewer' } else { 'python' }
                pid = $process.Id
                cpu_active_threads = $active
                working_set = $process.WorkingSet64
            } | ConvertTo-Json -Compress | Add-Content -LiteralPath "$folder/thread-samples.jsonl"
        }
        if ($env:KTF_AUDIT_GPU) {
            $filter = "Name LIKE 'pid_$($viewer.Id)_%'"
            $engines = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine -Filter $filter)
            $memory = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -Filter $filter)
            [ordered]@{
                elapsed_ms = $clock.Elapsed.TotalMilliseconds
                engines = @($engines | Select-Object Name, UtilizationPercentage)
                memory = @($memory | Select-Object Name, DedicatedUsage, SharedUsage)
            } | ConvertTo-Json -Depth 4 -Compress | Add-Content -LiteralPath "$folder/gpu-samples.jsonl"
        }
        Start-Sleep -Seconds 3
    }
    if (!$viewer.HasExited) {
        $viewer.Kill()
        @{ timed_out = $true } | ConvertTo-Json -Compress | Set-Content -LiteralPath "$folder/completion.json"
        throw "Viewer timed out. Logs: $folder"
    }
    $viewer.WaitForExit()
    $metrics = Join-Path $folder 'capture/metrics.jsonl'
    $count = if (Test-Path -LiteralPath $metrics) { @(Get-Content -LiteralPath $metrics).Count } else { 0 }
    @{
        timed_out = $false
        exit_code = $viewer.ExitCode
        frames = $count
    } | ConvertTo-Json -Compress | Set-Content -LiteralPath "$folder/completion.json"
    if ($viewer.ExitCode -ne 0) { throw "Viewer returned $($viewer.ExitCode). Logs: $folder" }
    if ($count -ne 144) { throw "Expected 144 frames, got $count. Logs: $folder" }
    Write-Output "$folder ($count poses)"
}
