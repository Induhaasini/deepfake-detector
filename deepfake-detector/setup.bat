@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 exit /b 1
)
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 exit /b 1
python -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
if not exist "model\imager_1_pro_cache\models--Imagers--imager-1-pro\snapshots\7da4f313afc5cb691feb41a31156a7477ffa5781\pytorch_model.bin" (
  echo Local Imager-1-Pro checkpoint is missing. Setup does not download model weights.
  exit /b 2
)
echo Setup complete. Set FLASK_SECRET_KEY, then run run.bat.
