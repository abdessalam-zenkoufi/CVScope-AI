@echo off
chcp 65001 >nul
echo ===================================================
echo [1/4] Creating Virtual Environment (venv)...
echo ===================================================
if not exist venv (
    python -m venv venv
)

echo.
echo ===================================================
echo [2/4] Activating venv and upgrading pip...
echo ===================================================
call venv\Scripts\activate.bat
python -m pip install --upgrade pip

echo.
echo ===================================================
echo [3/4] Installing required libraries (with CUDA)...
echo ===================================================
pip install datasets pandas pyarrow scikit-learn nltk spacy matplotlib seaborn jupyter sentence-transformers lightgbm cleanlab umap-learn

pip uninstall -y torch torchvision torchaudio
pip install torch==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118

echo.
echo ===================================================
echo [4/4] Downloading NLP language models (NLTK and spaCy)...
echo ===================================================
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
python -m spacy download en_core_web_sm

echo.
echo ===================================================
echo Verifying CUDA availability for PyTorch...
echo ===================================================
python -c "import torch; print('CUDA Available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU ONLY')"

echo.
echo ===================================================
echo Setup Complete! You can now start coding.
echo ===================================================
pause
