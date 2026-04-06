@echo off
TITLE TGR-01: INTERFACE VISUAL ELITE
COLOR 0B

echo ==========================================
echo    🚀 TGR-01 ELITE TRADING INTERFACE 🚀
echo ==========================================
echo.
echo [INFO] Iniciando Interface Electron...
echo Dica: Certifique-se de que o Merge terminou antes de usar o GGUF.
echo.

cd /d "%~dp0..\..\gui"
npm start

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERRO] Falha ao iniciar a interface.
    echo Verifique se o Node.js e npm estao instalados corretamente.
    pause
)

exit