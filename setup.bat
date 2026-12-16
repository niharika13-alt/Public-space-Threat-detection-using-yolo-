@echo off
REM SENTINEL AI - one-time setup (Windows 11, Python 3.11, CPU only)
cd /d "%~dp0"
python -m venv .venv || (echo Python 3.11 not found & exit /b 1)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
REM CPU-only PyTorch first (small download, no CUDA needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest tests -q
echo.
echo Setup finished. Start the app with run.bat
