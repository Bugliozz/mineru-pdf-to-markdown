@echo off
setlocal
title Convertitore PDF-Markdown (GLM-OCR + Ollama)

set "WORK_DIR=%~dp0"
cd /d "%WORK_DIR%"
set "VENV_DIR=glmocr_venv"
set "MODEL_NAME=glm-ocr:latest"
set "FIGURE_MODEL_NAME=gemma4:e4b"
if defined GLMOCR_MODEL set "MODEL_NAME=%GLMOCR_MODEL%"
if defined GLMOCR_FIGURE_MODEL set "FIGURE_MODEL_NAME=%GLMOCR_FIGURE_MODEL%"
if not defined GLMOCR_DPI set "GLMOCR_DPI=150"
if not defined GLMOCR_MAX_EDGE set "GLMOCR_MAX_EDGE=1600"
if not defined GLMOCR_TIMEOUT set "GLMOCR_TIMEOUT=240"
if not defined GLMOCR_FIGURE_TIMEOUT set "GLMOCR_FIGURE_TIMEOUT=180"
if not defined GLMOCR_VISUAL_POLICY set "GLMOCR_VISUAL_POLICY=auto"

if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [INFO] Primo avvio rilevato. Creazione dell'ambiente virtuale con Python 3.12...
    py -3.12 -m venv "%VENV_DIR%"
    if errorlevel 1 goto PYTHON_ERROR
)

"%VENV_DIR%\Scripts\python.exe" -c "import fitz, requests" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installazione dipendenze Python ^(PyMuPDF, requests^)...
    "%VENV_DIR%\Scripts\python.exe" -m pip show uv >nul 2>&1
    if errorlevel 1 "%VENV_DIR%\Scripts\python.exe" -m pip install uv
    "%VENV_DIR%\Scripts\python.exe" -m uv pip install -r requirements.txt
    if errorlevel 1 goto DEPS_ERROR
)

where ollama >nul 2>&1
if errorlevel 1 goto OLLAMA_MISSING

if not "%~1"=="" (
    if not exist "Output" mkdir "Output"
    call :PARSE_ARGS %*
    goto DONE
)

:PROMPT
echo ===================================================
echo     TRASFORMA PDF IN MARKDOWN CON GLM-OCR
echo ===================================================
echo.
echo Trascina qui dentro uno o piu' file PDF e premi INVIO:
set "INPUT_FILES="
set /p INPUT_FILES="Percorsi PDF: "

if not defined INPUT_FILES goto PROMPT

if not exist "Output" mkdir "Output"
call :PARSE_ARGS %INPUT_FILES%

:DONE
echo.
echo ===================================================
echo [COMPLETATO] Trovi il Markdown nella cartella "Output".
echo ===================================================
echo.
pause
exit /b

:PARSE_ARGS
if "%~1"=="" exit /b
call :PROCESS_FILE "%~1"
shift
goto PARSE_ARGS

:PROCESS_FILE
set "PDF_FILE=%~1"

if not exist "%PDF_FILE%" (
    echo [ERRORE] Il file "%PDF_FILE%" non esiste. Viene saltato.
    exit /b
)

echo.
echo ===================================================
echo [IN CORSO] Elaborazione di: "%PDF_FILE%"
echo ===================================================
echo.

call :ENSURE_OLLAMA
if errorlevel 1 exit /b

"%VENV_DIR%\Scripts\python.exe" "%WORK_DIR%convert_pdf_glmocr.py" "%PDF_FILE%" --output "%WORK_DIR%Output" --model "%MODEL_NAME%" --figure-model "%FIGURE_MODEL_NAME%" --dpi "%GLMOCR_DPI%" --max-edge "%GLMOCR_MAX_EDGE%" --timeout "%GLMOCR_TIMEOUT%" --figure-timeout "%GLMOCR_FIGURE_TIMEOUT%" --visual-policy "%GLMOCR_VISUAL_POLICY%"
if errorlevel 1 echo [AVVISO] Conversione terminata con errori per "%PDF_FILE%".

echo [INFO] Scarico i modelli da Ollama per liberare VRAM...
ollama stop "%MODEL_NAME%" >nul 2>&1
if errorlevel 1 echo [AVVISO] Non sono riuscito a scaricare il modello OCR ^(potrebbe essere gia' fermo^).
if /I not "%FIGURE_MODEL_NAME%"=="%MODEL_NAME%" ollama stop "%FIGURE_MODEL_NAME%" >nul 2>&1

exit /b

:ENSURE_OLLAMA
netstat -ano | findstr ":11434" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [INFO] Ollama gia' attivo.
    goto CHECK_MODEL
)

echo [INFO] Ollama non e' attivo. Avvio in background...
start /B "" ollama serve >nul 2>&1
set /a WAIT=0

:WAIT_OLLAMA
timeout /t 2 /nobreak >nul
netstat -ano | findstr ":11434" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 goto OLLAMA_READY
set /a WAIT+=2
if %WAIT% lss 30 goto WAIT_OLLAMA
echo [ERRORE] Ollama non si e' avviato entro 30 secondi.
exit /b 1

:OLLAMA_READY
echo [INFO] Ollama pronto.

:CHECK_MODEL
echo [INFO] Verifica modello Ollama OCR "%MODEL_NAME%"...
ollama list | findstr /I "%MODEL_NAME%" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Modello non trovato. Download con: ollama pull %MODEL_NAME%
    ollama pull "%MODEL_NAME%"
    if errorlevel 1 (
        echo [ERRORE] Impossibile scaricare il modello "%MODEL_NAME%".
        exit /b 1
    )
)
echo [INFO] Verifica modello Ollama figure "%FIGURE_MODEL_NAME%"...
ollama list | findstr /I "%FIGURE_MODEL_NAME%" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Modello non trovato. Download con: ollama pull %FIGURE_MODEL_NAME%
    ollama pull "%FIGURE_MODEL_NAME%"
    if errorlevel 1 (
        echo [ERRORE] Impossibile scaricare il modello "%FIGURE_MODEL_NAME%".
        exit /b 1
    )
)
exit /b 0

:PYTHON_ERROR
echo [ERRORE] Non riesco a creare il virtualenv con Python 3.12.
echo Verifica che il comando "py -3.12" funzioni.
pause
exit /b 1

:DEPS_ERROR
echo [ERRORE] Installazione dipendenze Python fallita.
pause
exit /b 1

:OLLAMA_MISSING
echo [ERRORE] Ollama non e' nel PATH.
echo Installa Ollama da https://ollama.com/download e riapri questo script.
pause
exit /b 1
