@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.bat first.
  exit /b 1
)
if not defined FLASK_SECRET_KEY (
  echo Set FLASK_SECRET_KEY to a strong secret before starting the app.
  exit /b 2
)
if not exist "model\imager_1_pro_cache\models--Imagers--imager-1-pro\snapshots\7da4f313afc5cb691feb41a31156a7477ffa5781\pytorch_model.bin" (
  echo Local Imager-1-Pro checkpoint is missing. The app will not download or substitute a model.
  exit /b 3
)
call ".venv\Scripts\activate.bat"
python app.py
