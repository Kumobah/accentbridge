@echo off
REM Builds dist\AccentBridge\AccentBridge.exe on Windows. Needs Python 3.11 from python.org
REM (tick "Add python.exe to PATH" in its installer). Run from anywhere; takes ~5-10 minutes.
setlocal
cd /d "%~dp0\.."

python -m venv .buildenv || goto :fail
call .buildenv\Scripts\activate.bat || goto :fail
python -m pip install --upgrade pip || goto :fail
pip install ".[cascade,dev]" pyinstaller || goto :fail
python -m pytest -q || goto :fail
pyinstaller --noconfirm packaging\accentbridge.spec || goto :fail

echo.
echo Done:  dist\AccentBridge\AccentBridge.exe
echo Keep the whole dist\AccentBridge folder together; you can zip it to share.
pause
exit /b 0

:fail
echo.
echo Build failed - see the messages above.
pause
exit /b 1
