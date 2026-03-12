$venvPath = Join-Path $PSScriptRoot "venv\Scripts\Activate.ps1"

if (Test-Path $venvPath) {
    Write-Host "Activating naruto-ai virtual environment..." -ForegroundColor Green
    & $venvPath
} else {
    Write-Host "Error: Could not find virtual environment at $venvPath" -ForegroundColor Red
    Write-Host "Make sure the 'venv' folder exists in the root of the project." -ForegroundColor Yellow
}
