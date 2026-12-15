param([switch]$Fake)
$ErrorActionPreference = 'Stop'
Push-Location (Resolve-Path "$PSScriptRoot/../../..")
try {
    $env:PYTHONIOENCODING = 'utf-8'
    $env:OMP_NUM_THREADS = '2'
    $mode = @()
    if ($Fake) { $mode = @('--fake') }
    & .venv/Scripts/python.exe -I -c 'import sys,runpy,os; sys.path.insert(0,os.getcwd()); runpy.run_module(sys.argv.pop(1),run_name=sys.argv.pop(1))' crisisbench.analysis.paper __main__ @mode
    if ($LASTEXITCODE) { throw 'Paper analysis failed' }
    if ($Fake) { return }
    New-Item -ItemType Directory -Force -Path output/pdf | Out-Null
    foreach ($name in 'paper','summary') {
        & tectonic --untrusted -o output/pdf "docs/research/ec27/$name.tex"
        if ($LASTEXITCODE) { throw "Typesetting failed for $name" }
    }
} finally {
    Pop-Location
}
