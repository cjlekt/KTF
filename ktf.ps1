param(
    [ValidateSet('run', 'build', 'test', 'fmt')]
    [string] $Task = 'run'
)

$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
$toolchain = Join-Path $project 'work\rust\bin'
$env:CARGO_HOME = Join-Path $project 'work\cargo'
$env:CARGO_TARGET_DIR = Join-Path $project 'work\target'
$env:TEMP = Join-Path $project 'work\temp'
$env:TMP = $env:TEMP
$env:RUSTC = Join-Path $toolchain 'rustc.exe'
$env:RUSTDOC = Join-Path $toolchain 'rustdoc.exe'
$env:Path = "$toolchain;$env:Path"

if ($Task -eq 'fmt') {
    & (Join-Path $toolchain 'rustfmt.exe') --edition 2021 (Join-Path $project 'src\main.rs')
} else {
    & (Join-Path $toolchain 'cargo.exe') $Task --release --locked --manifest-path (Join-Path $project 'Cargo.toml')
}
exit $LASTEXITCODE
