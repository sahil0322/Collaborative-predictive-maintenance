@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m streamlit run dashboard/app.py --server.address localhost
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup or launch failed. Check the error above and confirm Python 3.12 is installed.
pause
exit /b 1
