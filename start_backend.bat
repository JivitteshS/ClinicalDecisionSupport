@echo off
REM Clinical Decision Support — start backend server
REM Double-click this file OR run from terminal

cd /d D:\ClinicalDecisionSupport

REM Activate virtual environment
call .venv\Scripts\activate.bat

REM Verify model exists
if not exist "models\llama-3.2-3b-medical-q4_k_m.gguf" (
    echo.
    echo ERROR: Model file not found at models\llama-3.2-3b-medical-q4_k_m.gguf
    echo.
    echo Run the following to download the base model:
    echo   python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='bartowski/Llama-3.2-3B-Instruct-GGUF', filename='Llama-3.2-3B-Instruct-Q4_K_M.gguf', local_dir='models')"
    echo.
    echo Or after fine-tuning, copy your GGUF from Google Drive to:
    echo   D:\ClinicalDecisionSupport\models\llama-3.2-3b-medical-q4_k_m.gguf
    echo.
    pause
    exit /b 1
)

echo.
echo =========================================
echo  Clinical Decision Support Backend
echo =========================================
echo  Model : models\llama-3.2-3b-medical-q4_k_m.gguf
echo  API   : http://0.0.0.0:8000
echo  Docs  : http://localhost:8000/docs
echo =========================================
echo.
echo Loading model (first load takes 20-40 seconds) ...
echo.

python -m backend.main

pause
