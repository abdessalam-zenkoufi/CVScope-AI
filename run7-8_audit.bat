@echo off
chcp 65001 >nul
cd /d "%~dp0"

set PYTHON_EXE="%~dp0venv\Scripts\python.exe"

echo [7/8] Clustering, Regression, and Baseline Top-5 Ranking...
%PYTHON_EXE% 7_clustering_regression_ranking.py || goto :error

echo [8/8] Improved Hybrid Top-5 Candidate Ranking...
%PYTHON_EXE% 8_improved_ranking.py || goto :error

echo.
echo [DONE] Stages 7 and 8 completed successfully!
pause
exit /b 0

:error
echo.
echo [ERROR] Execution stopped due to an error in the previous step.
pause
exit /b 1
