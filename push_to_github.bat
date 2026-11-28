@echo off
echo ========================================================
echo   CiviSense AI - GitHub Upload Helper
echo ========================================================
echo.

where git >nul 2>nul
if %errorlevel% neq 0 (
    echo [!] Git is not detected on your system.
    echo Installing Git via Windows Package Manager (winget)...
    winget install --id Git.Git -e --source winget --accept-source-agreements --accept-package-agreements
    echo.
    echo Please restart this script after the installer completes.
    pause
    exit /b
)

echo [*] Initializing Git repository...
if not exist .git (
    git init
)

echo [*] Staging project files (large datasets and node_modules are excluded via .gitignore)...
git add .

echo [*] Creating commit...
git commit -m "feat: CiviSense AI - Automated Civic Infrastructure Detection platform with MobileNetV2 CNN"

echo.
set /p REPO_URL="Enter your GitHub repository URL (e.g. https://github.com/sarthakshukla5/civisense-ai.git): "

if "%REPO_URL%"=="" (
    echo No repository URL provided. Exiting.
    pause
    exit /b
)

git remote remove origin >nul 2>nul
git remote add origin %REPO_URL%
git branch -M main

echo [*] Pushing to GitHub... (A browser window may open to authenticate your account)
git push -u origin main

echo.
echo ========================================================
echo   Done! Check your repository on GitHub.
echo ========================================================
pause
