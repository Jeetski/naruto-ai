@echo off
setlocal

cd /d "%~dp0"

git rev-parse --is-inside-work-tree >nul 2>&1
if errorlevel 1 (
    echo This folder is not a git repository.
    exit /b 1
)

set /p COMMIT_MSG=Commit message: 
if "%COMMIT_MSG%"=="" (
    echo Commit message cannot be empty.
    exit /b 1
)

git add .
if errorlevel 1 exit /b 1

git diff --cached --quiet
if not errorlevel 1 (
    echo No staged changes to commit.
    exit /b 0
)

git commit -m "%COMMIT_MSG%"
if errorlevel 1 exit /b 1

git push
if errorlevel 1 exit /b 1

echo Sync complete.
endlocal
