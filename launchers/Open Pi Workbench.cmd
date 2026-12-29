@echo off
cd /d "%~dp0.."
if exist "%~dp0my_pi.cmd" call "%~dp0my_pi.cmd"
start "" pyw -3 "%~dp0..\tools\pi\pi_workbench_dashboard.py" --open
