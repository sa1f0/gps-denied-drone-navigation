@echo off
setlocal
cd /d "%~dp0.."
if exist "%USERPROFILE%\anaconda3\python.exe" (
  "%USERPROFILE%\anaconda3\python.exe" "%~dp0..\tools\grid\open_grid_labeler.py"
) else (
  python "%~dp0..\tools\grid\open_grid_labeler.py"
)
if errorlevel 1 pause
