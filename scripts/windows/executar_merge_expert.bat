@echo off
title TGR-01: MERGE EXPERT Q6_K
echo ======================================================
echo INICIANDO FUSAO DO CEREBRO TRADER DE ELITE (Q6_K)
echo ======================================================
echo Dica: Feche o navegador e o Trae para liberar RAM!
echo.

set "ROOT=%~dp0..\.."
cd /d "%ROOT%"
set PYTHONIOENCODING=utf-8
python -m src.training.merge_expert_q6

echo.
echo ======================================================
echo PROCESSO FINALIZADO. VERIFIQUE OS LOGS ACIMA.
echo ======================================================
pause
