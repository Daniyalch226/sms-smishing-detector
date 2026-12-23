@echo off
REM Double-click this file to start the SMS Smishing Detector.
REM It uses Python 3.10 (py -3.10) because plain "python" on this laptop is 3.7.
cd /d "%~dp0"
echo Starting SMS Smishing Detector...
echo The app will open in your browser. Press Ctrl+C here to stop it.
py -3.10 -m streamlit run app.py
pause
