# Pack what Sonic needs into a folder of three files plus their SHA-256 list (lab.md: verify
# the transfer against the sender's list before inference). Run on the laptop, from anywhere
# in the repository:
#   powershell -File scripts\sonic\pack.ps1
# code.tar  the committed snapshot (git archive HEAD), so commit first
# data.tar  the request files and the dry-run subset; the production scoring key stays home
# snapshot.txt  the commit packed, written to every job log
param([string]$Out = (Join-Path $env:USERPROFILE "Downloads\sonic_bundle"))
$ErrorActionPreference = "Stop"
Set-Location (git rev-parse --show-toplevel)

$dirty = git status --porcelain --untracked-files=normal -- crisisbench scripts/sonic docs/research/ec27
if ($LASTEXITCODE) { throw "Cannot verify Git snapshot" }
if ($dirty) { throw "Commit these first; the bundle holds the committed snapshot only:`n$($dirty -join "`n")" }
if (-not (git ls-files scripts/sonic/common.sh)) { throw "Commit scripts/sonic first." }

if ((Test-Path -LiteralPath $Out) -and (Get-ChildItem -LiteralPath $Out -Force)) { throw "Choose a fresh empty -Out directory" }
New-Item -ItemType Directory -Force $Out | Out-Null
$commit = git rev-parse HEAD
# core.autocrlf=false: ship the stored (Linux) line endings, not the Windows checkout's CRLF
# Never ship the full tree. It includes labels, assignments and analyst notes.
git -c core.autocrlf=false archive --format=tar -o (Join-Path $Out "code.tar") $commit -- crisisbench scripts/sonic docs/research/ec27/Apptainer.def
if ($LASTEXITCODE) { throw "git archive failed" }
$inventory = Get-Content -Raw -LiteralPath docs/research/ec27/inputs.json | ConvertFrom-Json
$dry = Get-Content -Raw -LiteralPath data/crisisbench/dryrun/manifest.json | ConvertFrom-Json
if ((Get-FileHash crisisbench/run/models.yaml).Hash -ne $inventory.models) { throw "Stale models inventory" }
$files = @("data/crisisbench/dryrun/manifest.json")
foreach ($condition in $inventory.requests.PSObject.Properties.Name) {
    if ($condition -notmatch '^[a-z0-9_]+$') { throw "Unexpected request path" }
    $fullFile = "data/crisisbench/requests/$condition.jsonl"
    $dryFile = "data/crisisbench/dryrun/requests/$condition.jsonl"
    if ((Get-FileHash $fullFile).Hash -ne $inventory.requests.$condition -or
        $dry.files.$condition.source_sha256 -ne $inventory.requests.$condition -or
        (Get-FileHash $dryFile).Hash -ne $dry.files.$condition.sha256) { throw "Stale request: $condition" }
    $files += $fullFile, $dryFile
}
# Windows' own tar: Git Bash's reads C:\ paths as a remote host
& "$env:SystemRoot\System32\tar.exe" -cf (Join-Path $Out "data.tar") @files
if ($LASTEXITCODE) { throw "tar failed" }
[IO.File]::WriteAllText((Join-Path $Out "snapshot.txt"), "$commit $(git rev-parse --abbrev-ref HEAD)`n")

$sums = foreach ($f in "code.tar", "data.tar", "snapshot.txt") {
    "$((Get-FileHash -Algorithm SHA256 (Join-Path $Out $f)).Hash.ToLower())  $f"
}
[IO.File]::WriteAllText((Join-Path $Out "SHA256SUMS"), ($sums -join "`n") + "`n")
Get-ChildItem $Out | Format-Table Name, Length
Write-Host "Packed $commit into $Out"
