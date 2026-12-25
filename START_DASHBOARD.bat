@echo off
cd /d "%~dp0"
echo Customer Churn Analytics - starting local dashboard...
py -c "import streamlit, plotly, pandas, numpy" >nul 2>&1
if errorlevel 1 (
  echo Installing project packages...
  py -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Installation failed. Please check that Python is installed.
    pause
    exit /b 1
  )
)
py -m streamlit run app.py
pause
