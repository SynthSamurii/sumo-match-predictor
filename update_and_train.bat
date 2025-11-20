@echo off
echo ============================================================
echo    SUMO PREDICTOR - UPDATE AND TRAIN
echo ============================================================
echo.

REM Check for updates
echo Checking for updates from GitHub...
git pull origin main
if errorlevel 1 (
    echo.
    echo Warning: Could not check for updates.
    echo Continuing with training anyway...
    echo.
)

echo.
echo ============================================================
echo    STARTING TRAINING
echo ============================================================
echo.

REM Run training
python train.py

echo.
echo ============================================================
echo    DONE!
echo ============================================================
echo.
pause
