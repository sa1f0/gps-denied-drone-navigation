@echo off
rem Draws a map live from the Pi's camera. No Pixhawk needed. See docs\guides\mapping.md.
cd /d "%~dp0.."
if exist "%~dp0my_pi.cmd" call "%~dp0my_pi.cmd"
if not defined X500_PI set "X500_PI=pi@raspberrypi.local"
if not defined X500_PI_KEY set "X500_PI_KEY=%USERPROFILE%\.ssh\x500_pi"
if not defined X500_PYTHON set "X500_PYTHON=python"
if not defined X500_PI_FOLDER set "X500_PI_FOLDER=~/geolocalization-dev"
set "HEIGHT="
set /p "HEIGHT=Camera height above the floor in metres (Enter if unknown): "
if defined HEIGHT set "HEIGHT=--height-m %HEIGHT%"
"%X500_PYTHON%" tools\mapping\live_map.py --pi %X500_PI% --key "%X500_PI_KEY%" --pi-folder %X500_PI_FOLDER% %HEIGHT%
if errorlevel 1 pause
