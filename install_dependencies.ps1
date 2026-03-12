$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPython = Join-Path $repoRoot "venv\Scripts\python.exe"
$requirementsFile = Join-Path $repoRoot "src\requirements.txt"

if (-not (Test-Path $venvPython)) {
    throw "Virtual environment Python not found at '$venvPython'."
}

if (-not (Test-Path $requirementsFile)) {
    throw "Requirements file not found at '$requirementsFile'."
}

Write-Host "Using virtual environment:" $venvPython
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r $requirementsFile

Write-Host "Dependency installation complete."
