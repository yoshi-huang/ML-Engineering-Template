@echo off
setlocal EnableDelayedExpansion

call .venv/Scripts/activate
echo.

echo Loading PyTorch...
echo.

python main.py --epochs 80
echo.

set "latest_log=logs\latest.log"
set "line1="
set "line2="
set "line3="
for /f "usebackq delims=" %%a in ("%latest_log%") do (
    set "line1=!line2!"
    set "line2=!line3!"
    set "line3=%%a"
)
echo !line1!
echo !line2!
echo.

tensorboard --logdir=runs