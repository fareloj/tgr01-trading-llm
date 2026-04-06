@echo off
TITLE TGR-01 IA Platform Launcher
COLOR 0B
set "ROOT=%~dp0..\.."
cd /d "%ROOT%"

echo ==========================================
echo    TGR-01 IA INVESTMENT PLATFORM
echo ==========================================
echo.
echo [1] Abrir Interface Visual ELITE (Electron + GGUF)
echo [2] Abrir Interface Visual LEGACY (Streamlit)
echo [3] Iniciar Simulacao Terminal (FinGPT)
echo [4] Iniciar Simulacao Terminal (DeepSeek 8B)
echo [5] Iniciar Simulacao Terminal (DeepSeek 32B)
echo [6] Sair
echo.

set /p choice="Escolha uma opcao: "

if "%choice%"=="1" goto electron
if "%choice%"=="2" goto webapp
if "%choice%"=="3" goto fingpt
if "%choice%"=="4" goto deepseek8b
if "%choice%"=="5" goto deepseek32b
if "%choice%"=="6" goto exit

:electron
echo.
echo [INFO] Iniciando Interface Visual ELITE...
cd /d "%ROOT%\gui"
npm start
pause
goto end

:webapp
echo.
echo [INFO] Iniciando Streamlit Interface...
set PYTHONPATH=%ROOT%
python -m streamlit run "%ROOT%\scripts\dev\app.py"
pause
goto end

:fingpt
echo.
echo [INFO] Iniciando Simulacao FinGPT...
set PYTHONPATH=%ROOT%
python -m src.utils.trading_simulation fingpt
pause
goto end

:deepseek8b
echo.
echo [INFO] Iniciando Simulacao DeepSeek 8B...
set PYTHONPATH=%ROOT%
python -m src.utils.trading_simulation llama8b
pause
goto end

:deepseek32b
echo.
echo [INFO] Iniciando Simulacao DeepSeek 32B...
set PYTHONPATH=%ROOT%
python -m src.utils.trading_simulation deepseek32b
pause
goto end

:exit
exit

:end
pause
