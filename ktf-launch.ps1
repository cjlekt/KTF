param([switch] $Launch)

function Get-KtfLauncherRoot([string] $Checkout) {
    if (Test-Path -LiteralPath (Join-Path $Checkout '.git') -PathType Leaf) {
        $common = & git -C $Checkout rev-parse --path-format=absolute --git-common-dir
        if ($LASTEXITCODE -ne 0 -or -not $common) { throw 'Cannot locate the main KTF checkout.' }
        return [IO.Path]::GetDirectoryName([IO.Path]::GetFullPath($common))
    }
    return [IO.Path]::GetFullPath($Checkout)
}

function Get-KtfHash([string] $Path) {
    $stream = [IO.File]::OpenRead($Path)
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-', '') }
    finally { $sha.Dispose(); $stream.Dispose() }
}

function Publish-KtfEditor(
    [string] $Root, [string] $SourceExe, [string] $Commit, [scriptblock] $Verify
) {
    if ($Commit -notmatch '^[0-9a-f]{7,40}$') { throw 'Invalid Git commit for editor build.' }
    $builds = Join-Path $Root 'work\editor-builds'
    [void][IO.Directory]::CreateDirectory($builds)
    $id = [Guid]::NewGuid().ToString('N')
    $stage = Join-Path $builds "staged-$id.exe"
    $manifestPath = Join-Path $Root 'ktf-active-editor.json'
    $manifestTemp = Join-Path $Root "ktf-active-editor.$id.tmp"
    try {
        [IO.File]::Copy($SourceExe, $stage)
        & $Verify $stage
        $hash = Get-KtfHash $stage
        $relativeExe = "work\editor-builds\$hash\KAF.exe"
        $published = Join-Path $Root $relativeExe
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($published))
        if (-not [IO.File]::Exists($published)) {
            [IO.File]::Move($stage, $published)
        }
        if ((Get-KtfHash $published) -ne $hash) { throw "Editor artifact failed verification: $published" }
        $manifest = [ordered]@{ exe = $relativeExe; sha256 = $hash; commit = $Commit }
        [IO.File]::WriteAllText($manifestTemp, ($manifest | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
        if ([IO.File]::Exists($manifestPath)) {
            [IO.File]::Replace($manifestTemp, $manifestPath, [NullString]::Value)
        } else {
            [IO.File]::Move($manifestTemp, $manifestPath)
        }
        Write-Host "Active KAF editor: $Commit $published ($hash)"
    } finally {
        [IO.File]::Delete($stage)
        [IO.File]::Delete($manifestTemp)
    }
}

function Start-KtfEditor([string] $Root) {
    $manifestPath = Join-Path $Root 'ktf-active-editor.json'
    # Allow atomic replacement while another process reads the old manifest.
    $stream = [IO.File]::Open($manifestPath, 'Open', 'Read', [IO.FileShare]'Read, Delete')
    $reader = [IO.StreamReader]::new($stream)
    try { $active = $reader.ReadToEnd() | ConvertFrom-Json -ErrorAction Stop }
    finally { $reader.Dispose() }
    if ($active.sha256 -notmatch '^[0-9a-f]{64}$' -or
        $active.commit -notmatch '^[0-9a-f]{7,40}$' -or
        $active.exe -ne "work\editor-builds\$($active.sha256)\KAF.exe") {
        throw "Invalid active editor manifest: $manifestPath"
    }
    $exe = Join-Path $Root $active.exe
    if ((Get-KtfHash $exe) -ne $active.sha256) { throw "Editor SHA-256 mismatch: $exe" }
    Start-Process -FilePath $exe -WorkingDirectory $Root
}

if ($Launch) {
    $ErrorActionPreference = 'Stop'
    try { Start-KtfEditor (Get-KtfLauncherRoot $PSScriptRoot) }
    catch {
        [Console]::Error.WriteLine($_.Exception.Message)
        exit 1
    }
}
