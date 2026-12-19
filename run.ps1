<#
.SYNOPSIS
    Start the SAVE decision engine on this machine: http://127.0.0.1:8000

.DESCRIPTION
    1. Finds a Python that has the packages in requirements.txt
       (.venv, then venv, then python on PATH; or the one given with -Python).
    2. Builds artifacts/<dataset>/ from data/creditcard.csv if they are missing.
    3. Installs the dashboard's npm packages (npm ci) if node_modules is missing.
    4. Builds the dashboard if dashboard/dist is missing or older than its sources.
    5. Starts the API, which also serves the dashboard. Ctrl+C stops it.

.EXAMPLE
    ./run.ps1
    ./run.ps1 -Port 8080 -Open
    ./run.ps1 -Rebuild            # force a fresh frontend build
    ./run.ps1 -Python C:\Python314\python.exe
#>
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [string]$Python,
    [switch]$Rebuild,
    [switch]$Open
)

$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Dashboard = Join-Path $Root 'dashboard'
$Dataset = if ($env:SAVE_DATASET) { $env:SAVE_DATASET } else { 'creditcard' }
$ArtifactsRoot = if ($env:SAVE_ARTIFACTS_DIR) { $env:SAVE_ARTIFACTS_DIR } else { Join-Path $Root 'artifacts' }

function Write-Step([string]$msg) { Write-Host "==> $msg" -ForegroundColor Cyan }
function Stop-WithHint([string]$msg) {
    Write-Host ''
    Write-Host $msg -ForegroundColor Yellow
    exit 1
}

Push-Location $Root
try {
    # -- 1. Python ------------------------------------------------------------
    $candidates = @()
    if ($Python) { $candidates += $Python }
    else {
        foreach ($v in '.venv', 'venv') {
            $exe = Join-Path $Root "$v\Scripts\python.exe"
            if (Test-Path $exe) { $candidates += $exe }
        }
        $onPath = Get-Command python -ErrorAction SilentlyContinue
        if ($onPath) { $candidates += $onPath.Source }
    }
    if ($candidates.Count -eq 0) {
        Stop-WithHint "Python not found. Install Python 3.10+ from https://www.python.org/downloads/"
    }

    $py = $null
    $firstMissing = $null
    # Windows PowerShell 5.1 turns redirected native stderr into errors, so relax this check
    $ErrorActionPreference = 'Continue'
    foreach ($c in $candidates) {
        # find_spec looks packages up without importing them (importing shap alone takes seconds)
        & $c -c "import sys, importlib.util as u; sys.exit(any(u.find_spec(m) is None for m in ('fastapi', 'uvicorn', 'lightgbm', 'shap', 'sklearn', 'pandas')))" 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { $py = $c; break }
        if (-not $firstMissing) { $firstMissing = $c }
    }
    $ErrorActionPreference = 'Stop'
    if (-not $py) {
        Stop-WithHint ("$firstMissing is missing some packages. Install them with:`n" +
                       "    & '$firstMissing' -m pip install -r requirements.txt")
    }
    Write-Step "Python: $py"

    # -- 2. Model artifacts ---------------------------------------------------
    $manifest = Join-Path $ArtifactsRoot "$Dataset\manifest.json"
    if (-not (Test-Path $manifest)) {
        $csv = if ($env:CREDITCARD_CSV) { $env:CREDITCARD_CSV } else { Join-Path $Root 'data\creditcard.csv' }
        if ($Dataset -eq 'creditcard' -and -not (Test-Path $csv)) {
            Stop-WithHint ("No model artifacts yet, and no data to build them from.`n" +
                           "Download creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud,`n" +
                           "put it in data\, and run ./run.ps1 again.")
        }
        Write-Step "Building model artifacts for '$Dataset' (first run only, a few minutes)"
        & $py -m scoring.build_artifacts --dataset $Dataset --out $ArtifactsRoot
        if ($LASTEXITCODE -ne 0) { Stop-WithHint "Building the artifacts failed (see the error above)." }
    }

    # -- 3. npm packages ------------------------------------------------------
    $npm = Get-Command npm -ErrorAction SilentlyContinue
    $dist = Join-Path $Dashboard 'dist\index.html'
    if (-not $npm) {
        if (Test-Path $dist) {
            Write-Host 'npm not found: serving the existing dashboard build.' -ForegroundColor Yellow
        } else {
            Stop-WithHint "Node.js is needed to build the dashboard once. Install it from https://nodejs.org (v20 or later)."
        }
    } else {
        if (-not (Test-Path (Join-Path $Dashboard 'node_modules'))) {
            Write-Step 'Installing dashboard packages (npm ci)'
            Push-Location $Dashboard
            try { & npm ci --no-audit --no-fund } finally { Pop-Location }
            if ($LASTEXITCODE -ne 0) { Stop-WithHint 'npm ci failed (see the error above).' }
        }

        # -- 4. Frontend build ------------------------------------------------
        $stale = $Rebuild -or -not (Test-Path $dist)
        if (-not $stale) {
            $built = (Get-Item $dist).LastWriteTime
            $sources = @(Get-ChildItem (Join-Path $Dashboard 'src') -Recurse -File)
            foreach ($f in 'index.html', 'package.json', 'package-lock.json', 'vite.config.ts', 'tsconfig.json') {
                $p = Join-Path $Dashboard $f
                if (Test-Path $p) { $sources += Get-Item $p }
            }
            $newer = $sources | Where-Object { $_.LastWriteTime -gt $built } | Select-Object -First 1
            if ($newer) { $stale = $true }
        }
        if ($stale) {
            Write-Step 'Building the dashboard'
            Push-Location $Dashboard
            try { & npm run build } finally { Pop-Location }
            if ($LASTEXITCODE -ne 0) { Stop-WithHint 'The dashboard build failed (see the error above).' }
        } else {
            Write-Step 'Dashboard build is up to date'
        }
    }

    # -- 5. Serve -------------------------------------------------------------
    $url = "http://127.0.0.1:$Port"
    if ($Open) {
        # Open the browser once the server answers (gives up after 60 s)
        Start-Job -ArgumentList $url -ScriptBlock {
            param($u)
            for ($i = 0; $i -lt 120; $i++) {
                try { Invoke-WebRequest "$u/api/health" -UseBasicParsing -TimeoutSec 1 | Out-Null; Start-Process $u; return }
                catch { Start-Sleep -Milliseconds 500 }
            }
        } | Out-Null
    }
    Write-Step "Serving $url  (API docs at $url/docs, Ctrl+C to stop)"
    & $py -m api --port $Port
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
