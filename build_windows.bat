@echo off
REM Gera o executável do Valorizador (precisa do Python 3.12 instalado, "Add to PATH" marcado)
python -m venv .venv || goto :erro
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || goto :erro
pyinstaller --noconfirm --name Valorizador --onedir --console ^
  --paths app --add-data "app\data;data" --add-data "app\web;web" ^
  --collect-all pdfplumber --collect-all pdfminer --collect-submodules sklearn ^
  main.py || goto :erro
echo.
echo Pronto! O programa esta em dist\Valorizador\Valorizador.exe
pause
exit /b 0
:erro
echo Algo deu errado. Mande uma foto desta tela.
pause
