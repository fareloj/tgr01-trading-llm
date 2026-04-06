@echo off
title TGR-01: MERGE EXPERT Q6_K
echo ======================================================
echo INICIANDO FUSAO DO CEREBRO TRADER DE ELITE (Q6_K)
echo ======================================================
echo Dica: Feche o navegador e o Trae para liberar RAM!
echo.

cd /d %~dp0
set PYTHONIOENCODING=utf-8
set PATH=C:\Users\danie\AppData\Roaming\Python\Python311\Scripts;%PATH%
"C:\Users\danie\AppData\Local\Programs\Python\Python311\python.exe" "D:\IA\src\training\merge_expert_q6.py"

echo.
echo ======================================================
echo PROCESSO FINALIZADO. VERIFIQUE OS LOGS ACIMA.
echo ======================================================
pause