@echo off
setlocal
cd /d "%~dp0.."
if exist "%USERPROFILE%\anaconda3\python.exe" (
  "%USERPROFILE%\anaconda3\python.exe" "%~dp0..\tools\grid\open_grid_labeler.py" --task xy
) else (
  python "%~dp0..\tools\grid\open_grid_labeler.py" --task xy
)
if errorlevel 1 pause
