@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=3"
set "OPENBLAS_NUM_THREADS=1"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Сначала запустите SETUP.bat в распакованной папке проекта.
  goto fail
)
"%PY%" -c "import pandas, sklearn, fastapi, tkinter, joblib, pyarrow; import sys; assert sys.version_info[:3]==(3,12,14)" || (
  echo Не хватает зависимостей или неверная версия Python. Запустите SETUP.bat.
  goto fail
)
echo Откройте http://127.0.0.1:8000/docs . Для остановки нажмите Ctrl+C.
"%PY%" -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 || goto fail
echo Готово.
if not defined LAB_AUTO pause
exit /b 0
:fail
echo Ошибка выполнения. Проверьте сообщение выше и раздел ошибок в README.md.
if not defined LAB_AUTO pause
exit /b 1
