@echo off
setlocal
cd /d "%~dp0.." || exit /b 1

set "X500_PYTHON=%USERPROFILE%\anaconda3\python.exe"
if not exist "%X500_PYTHON%" set "X500_PYTHON=python"
set "X500_GUIDED=E:\geolocalization\guided\20261117_160829_014680\trajectory.csv"
set "X500_FRAME=E:\geolocalization\datasets\20261117_154145_159924\frames\005418.jpg"
set "X500_PICTURE=%~dp0..\output\documents\x500_learning\known_shift.jpg"

if not exist "%X500_GUIDED%" (
  echo Cannot find "%X500_GUIDED%".
  goto failed
)
if not exist "%X500_FRAME%" (
  echo Cannot find "%X500_FRAME%".
  goto failed
)

echo Lesson 1 - Read the GUIDED log
"%X500_PYTHON%" "%~dp0..\tools\field\learn_x500_log.py" "%X500_GUIDED%"
if errorlevel 1 goto failed

echo.
echo Lesson 2 - Recover a known image shift
"%X500_PYTHON%" "%~dp0..\tools\field\learn_x500_flow.py" "%X500_FRAME%" --shift 12 -8 --output "%X500_PICTURE%"
if errorlevel 1 goto failed

echo.
echo Both lessons finished. Open "%X500_PICTURE%" to see the comparison.
pause
exit /b 0

:failed
echo.
echo The launcher stopped. Copy the error above for troubleshooting.
pause
exit /b 1
