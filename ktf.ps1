param(
    [ValidateSet('run', 'build', 'test', 'fmt')]
    [string] $Task = 'run',
    [string] $VerificationModel
)

$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
. (Join-Path $project 'ktf-launch.ps1')
$root = Get-KtfLauncherRoot $project
$toolchain = Join-Path $root 'work\rust\bin'
$env:CARGO_HOME = Join-Path $root 'work\cargo'
$env:CARGO_TARGET_DIR = Join-Path $root 'work\target'
$env:TEMP = Join-Path $root 'work\temp'
$env:TMP = $env:TEMP
$env:RUSTC = Join-Path $toolchain 'rustc.exe'
$env:RUSTDOC = Join-Path $toolchain 'rustdoc.exe'
$env:Path = "$toolchain;$env:Path"

$cargo = Join-Path $toolchain 'cargo.exe'
$manifest = Join-Path $project 'Cargo.toml'
if ($VerificationModel -and $Task -ne 'build') { throw '-VerificationModel is only used by build.' }

if ($Task -eq 'build') {
    $lock = [IO.File]::Open((Join-Path $root 'work\editor-build.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
    try {
        $commit = & git -C $project rev-parse --short=7 HEAD
        if ($LASTEXITCODE -ne 0 -or $commit -notmatch '^[0-9a-f]{7,40}$') { throw 'Cannot resolve the build commit.' }
        $env:KTF_EDITOR_BUILD_COMMIT = $commit
        & $cargo build --release --locked --manifest-path $manifest
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        $check = @('--editor-launch-check', $commit)
        if ($VerificationModel) {
            $modelPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($VerificationModel)
            $check += '"' + $modelPath + '"'
        }
        Publish-KtfEditor -Root $root -SourceExe (Join-Path $env:CARGO_TARGET_DIR 'release\ktf.exe') -Commit $commit -Verify {
            param($candidate)
            $probe = Start-Process -FilePath $candidate -ArgumentList $check -WorkingDirectory $root -NoNewWindow -PassThru
            try {
                if (-not $probe.WaitForExit(45000)) {
                    $probe.Kill()
                    $probe.WaitForExit()
                    throw 'Editor verification timed out.'
                }
                if ($probe.ExitCode -ne 0) { throw "Editor verification failed (exit $($probe.ExitCode))." }
            } finally { $probe.Dispose() }
        }
    } finally { $lock.Dispose() }
    exit 0
}

if ($Task -eq 'fmt') {
    & (Join-Path $toolchain 'rustfmt.exe') --edition 2021 (Join-Path $project 'src\main.rs')
} else {
    & $cargo $Task --release --locked --manifest-path $manifest
}
exit $LASTEXITCODE
