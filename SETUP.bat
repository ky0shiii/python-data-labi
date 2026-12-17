@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "OMP_NUM_THREADS=3"
set "OPENBLAS_NUM_THREADS=1"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto install
if not exist "offline\cpython*.tar.gz" goto localpy
if not exist ".runtime" mkdir ".runtime"
if not exist ".runtime\python\python.exe" (
  echo Извлечение Python 3.12.14 для Windows x64...
  for %%F in ("offline\cpython*.tar.gz") do tar.exe -xf "%%F" -C ".runtime" || goto fail
)
".runtime\python\python.exe" -m venv .venv || goto fail
goto install
:localpy
py -3.12 -c "import sys; assert sys.version_info[:3]==(3,12,14)" >nul 2>&1
if not errorlevel 1 (
  py -3.12 -m venv .venv || goto fail
  goto install
)
python -c "import sys; assert sys.version_info[:3]==(3,12,14)" >nul 2>&1 || (
  echo Нужен Python 3.12.14 x64 или папка offline из полного комплекта.
  goto fail
)
python -m venv .venv || goto fail
:install
"%PY%" -c "import sys;print(sys.version);assert sys.version_info[:3]==(3,12,14)" || (
  echo Если папку перемещали, переименуйте .venv и запустите SETUP.bat заново.
  goto fail
)
if exist "offline\wheels\*.whl" (
  "%PY%" -m pip install --no-index --find-links offline\wheels -r requirements.txt || goto fail
) else (
  "%PY%" -m pip install -r requirements.txt || goto fail
)
"%PY%" -m pip check || goto fail
"%PY%" -c "import tkinter, sklearn, fastapi, pyarrow, pandas; print('Библиотеки загружены')" || goto fail

echo Готово.
if not defined LAB_AUTO pause
exit /b 0
:fail
echo Ошибка выполнения. Проверьте сообщение выше и раздел ошибок в README.md.
if not defined LAB_AUTO pause
exit /b 1
