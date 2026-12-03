<#
.SYNOPSIS
    End-to-end runner for the Pathology Validation Lab on Windows.

.DESCRIPTION
    Checks the environment, downloads the three Kather archives if they are not already present, unpacks them,
    runs the test suite, and then runs the full study. Safe to re-run: anything already downloaded or unpacked
    is left alone.

    A note on error handling, because the obvious version of this script is broken. With
    $ErrorActionPreference = 'Stop', Windows PowerShell turns ANY stderr output from a native command into a
    terminating NativeCommandError -- even when the command succeeds. Python writes plenty to stderr that is
    not a failure: an ImportError from a deliberate probe, a RuntimeWarning when model weights cannot be
    fetched, pytest's own summary. So native commands are run with that preference relaxed and judged on
    $LASTEXITCODE instead, which is the only thing that actually says whether python failed.

.EXAMPLE
    .\run_all.ps1
    .\run_all.ps1 -QuickOnly                     # stand-in check only, no 11 GB download
    .\run_all.ps1 -PerClass 500 -Epochs 6        # a faster first pass on real data
    .\run_all.ps1 -SkipDownload                  # archives already in .\data

.NOTES
    If Windows blocks the script ("Security warning"), either answer R to run once, or unblock it for good:
        Unblock-File .\run_all.ps1
#>
[CmdletBinding()]
param(
    [int]    $PerClass      = 2000,
    [int]    $PerClassTest  = 800,
    [int]    $Epochs        = 12,
    [int]    $BatchSize     = 32,
    [string] $Encoder       = "",
    [switch] $SkipDownload,
    [switch] $SkipTests,
    [switch] $QuickOnly
)

# Deliberately NOT 'Stop'. See the note above: native commands write to stderr all the time without failing.
# Cmdlets that genuinely must stop (the download) pass -ErrorAction Stop themselves.
$ErrorActionPreference = "Continue"
$ProgressPreference    = "SilentlyContinue"   # a visible progress bar makes large downloads much slower

# PowerShell 7.3+ has its own switch for the same trap; harmless to set where it does not exist.
if (Test-Path Variable:\PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}

Set-Location -Path $PSScriptRoot

function Write-Step { param([string]$Text) Write-Host "`n=== $Text ===" -ForegroundColor Cyan }
function Write-Note { param([string]$Text) Write-Host "    $Text" -ForegroundColor DarkGray }
function Write-Warn { param([string]$Text) Write-Host "    $Text" -ForegroundColor Yellow }

function Invoke-Py {
    <#  Run python, show its output, and fail only on a non-zero exit code.
        $Quiet swallows output for probes whose stderr is expected and meaningless. #>
    param([Parameter(Mandatory)][string[]]$PyArgs, [string]$FailWith, [switch]$Quiet)
    if ($Quiet) { & python @PyArgs 2>&1 | Out-Null } else { & python @PyArgs 2>&1 | Write-Host }
    $code = $LASTEXITCODE
    if ($code -ne 0 -and $FailWith) { throw "$FailWith (python exited $code)" }
    # Deliberately returns nothing. An uncaptured `return $code` is written to the output stream and shows up
    # as a stray "0" after every step, which looks like a bug in the thing being run.
    $script:LastPyExit = $code
}

function Test-PyModule {
    # find_spec rather than a bare import: an absent module is then an exit code, not a traceback on stderr.
    param([Parameter(Mandatory)][string]$Name)
    & python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('$Name') else 1)" 2>&1 | Out-Null
    return ($LASTEXITCODE -eq 0)
}

trap { Write-Host "`nFAILED: $_" -ForegroundColor Red; exit 1 }

# --------------------------------------------------------------------------- environment
Write-Step "Environment"
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "python not found on PATH. Install Python 3.10+ and try again."
}
Write-Note (& python --version 2>&1)

if (-not (Test-PyModule "torch")) {
    Write-Note "installing requirements (first run only; this can take several minutes)"
    Invoke-Py @("-m", "pip", "install", "--quiet", "--upgrade", "pip") -Quiet
    Invoke-Py @("-m", "pip", "install", "--quiet", "-r", "requirements.txt") -FailWith "pip install failed"
}
foreach ($m in @("torch", "torchvision", "timm", "sklearn", "pandas", "PIL")) {
    if (-not (Test-PyModule $m)) { throw "python package '$m' is still missing after install" }
}
Invoke-Py @("-c", "import torch; print(f'    torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')")

# --------------------------------------------------------------------------- quick stand-in check
Write-Step "Pipeline check on stand-in patches (NOT histology)"
Invoke-Py @("-m", "pathlab", "run", "--quick") -FailWith "the stand-in run failed; fix that before downloading 11 GB"

if ($QuickOnly) {
    Write-Host "`nStand-in run complete." -ForegroundColor Green
    Write-Warn "results\report.md is marked STAND-IN. Those numbers are not histology."
    exit 0
}

# --------------------------------------------------------------------------- data
$archives = [ordered]@{
    "NCT-CRC-HE-100K.zip"        = "https://zenodo.org/records/1214456/files/NCT-CRC-HE-100K.zip?download=1"
    "CRC-VAL-HE-7K.zip"          = "https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip?download=1"
    "NCT-CRC-HE-100K-NONORM.zip" = "https://zenodo.org/records/1214456/files/NCT-CRC-HE-100K-NONORM.zip?download=1"
}
New-Item -ItemType Directory -Force -Path ".\data" | Out-Null

if (-not $SkipDownload) {
    Write-Step "Download (about 11 GB in total)"
    foreach ($name in $archives.Keys) {
        $stem     = [IO.Path]::GetFileNameWithoutExtension($name)
        $dest     = Join-Path ".\data" $name
        $unpacked = Join-Path ".\data" $stem
        if (Test-Path $unpacked) { Write-Note "$stem already unpacked, skipping"; continue }
        if (Test-Path $dest)     { Write-Note "$name already downloaded, skipping"; continue }
        Write-Note "fetching $name ... (no progress bar; this takes a while)"
        try {
            # -UseBasicParsing: on Windows PowerShell 5.1 the default path goes through the Internet Explorer
            # engine, which is absent or unconfigured on plenty of machines. Ignored by PowerShell 7.
            Invoke-WebRequest -Uri $archives[$name] -OutFile $dest -UseBasicParsing -ErrorAction Stop
        } catch {
            if (Test-Path $dest) { Remove-Item $dest -Force }   # never leave a half file to be unzipped
            throw "download of $name failed: $_"
        }
    }
}

Write-Step "Unpack"
foreach ($name in $archives.Keys) {
    $stem     = [IO.Path]::GetFileNameWithoutExtension($name)
    $dest     = Join-Path ".\data" $name
    $unpacked = Join-Path ".\data" $stem
    if (Test-Path $unpacked)    { Write-Note "$stem already present"; continue }
    if (-not (Test-Path $dest)) { Write-Note "$name not found, skipping"; continue }
    Invoke-Py @("-m", "pathlab", "unpack", "--archive", $dest) -FailWith "could not unpack $name"
}

# Zenodo archives sometimes hold a single top-level folder; find the one with the class subfolders in it.
function Resolve-Cohort {
    param([Parameter(Mandatory)][string]$Name)
    $base = Join-Path ".\data" $Name
    if (-not (Test-Path $base)) { return $null }
    if (Test-Path (Join-Path $base "TUM")) { return (Resolve-Path $base).Path }
    $inner = Get-ChildItem -Path $base -Directory -ErrorAction SilentlyContinue |
             Where-Object { Test-Path (Join-Path $_.FullName "TUM") }
    if ($inner) { return $inner[0].FullName }
    return (Resolve-Path $base).Path
}

$trainRoot = Resolve-Cohort "NCT-CRC-HE-100K"
$testRoot  = Resolve-Cohort "CRC-VAL-HE-7K"
$stainRoot = Resolve-Cohort "NCT-CRC-HE-100K-NONORM"

if (-not $trainRoot -or -not $testRoot) {
    throw "could not find the unpacked cohorts under .\data. Run 'python -m pathlab urls' and download them."
}
Write-Note "train: $trainRoot"
Write-Note "test : $testRoot"
if ($stainRoot) { Write-Note "stain: $stainRoot" } else { Write-Warn "no NONORM cohort: skipping the real stain test" }

Write-Step "Cohort summary"
Invoke-Py @("-m", "pathlab", "index", "--root", $trainRoot) -FailWith "could not index the training cohort"
Invoke-Py @("-m", "pathlab", "splitcheck", "--root", $trainRoot)

# --------------------------------------------------------------------------- tests
if (-not $SkipTests) {
    Write-Step "Tests"
    Invoke-Py @("-m", "pytest", "-q") -FailWith "tests failed; not running the study on a broken pipeline"
}

# --------------------------------------------------------------------------- the study
Write-Step "Full study on real data"
$runArgs = @(
    "-m", "pathlab", "run",
    "--train-root", $trainRoot,
    "--test-root",  $testRoot,
    "--per-class",  "$PerClass",
    "--per-class-test", "$PerClassTest",
    "--epochs",     "$Epochs",
    "--batch-size", "$BatchSize",
    "--mlflow",     ".\mlruns"
)
if ($stainRoot) { $runArgs += @("--stain-root", $stainRoot) }
if ($Encoder)   { $runArgs += @("--encoder", $Encoder) }

Write-Note ("python " + ($runArgs -join " "))
Invoke-Py $runArgs -FailWith "the study run failed"

Write-Host "`nDone." -ForegroundColor Green
Write-Host "  results\report.md    the write-up" -ForegroundColor Green
Write-Host "  results\results.json every number, with provenance" -ForegroundColor Green
Write-Host "  mlflow ui            to browse the runs" -ForegroundColor Green
Write-Warn "Check the top of results\report.md: it states whether the numbers came from real data."
