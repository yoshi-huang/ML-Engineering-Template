@echo off

set "ROOT=%cd%"

cd. > "%ROOT%\runs\latest.log"

set "TARGET_FOLDER=runs"
if exist "%TARGET_FOLDER%" (
    cd "%TARGET_FOLDER%"
    for /D %%i in (*) do rd /S /Q "%%i"
    cd "%ROOT%"
    
    echo Runs cleaned!
)

echo.