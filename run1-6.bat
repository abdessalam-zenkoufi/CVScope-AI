@echo off
chcp 65001 >nul
cd /d "%~dp0"

set PYTHON_EXE="%~dp0venv\Scripts\python.exe"

echo [1/6] Downloading dataset...
%PYTHON_EXE% 1_download_data.py || goto :error

echo [2/6] Exploring dataset...
%PYTHON_EXE% 2_explore_data.py || goto :error

echo [3/6] Inspecting categories...
%PYTHON_EXE% 3_inspect_categories.py || goto :error

echo [4/6] Preprocessing and splitting (with cleanlab audit)...
%PYTHON_EXE% 4_preprocess_and_split.py || goto :error

echo [5/6] Feature engineering (TF-IDF 1-3 grams + Chunked Embeddings)...
%PYTHON_EXE% 5_feature_engineering.py || goto :error

echo [6/6] Training classifiers (with Top-1 and Top-3)...
%PYTHON_EXE% 6_train_classifiers.py || goto :error

echo.
echo [DONE] Stages 1 to 6 completed successfully!
pause
exit /b 0

:error
echo.
echo [ERROR] Execution stopped due to an error in the previous step.
pause
exit /b 1
