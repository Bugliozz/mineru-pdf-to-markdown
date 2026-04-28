@echo off
setlocal
title Convertitore PDF-Markdown (MinerU)

:: Imposta la cartella in cui si trova lo script
set "WORK_DIR=%~dp0"
cd /d "%WORK_DIR%"
set "VENV_DIR=mineru_venv"

:: Controllo e creazione automatica dell'ambiente virtuale
if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [INFO] Primo avvio rilevato! Creazione dell'ambiente virtuale con Python 3.12...
    py -3.12 -m venv "%VENV_DIR%"
    
    echo [INFO] Installazione del gestore pacchetti 'uv'...
    "%VENV_DIR%\Scripts\python.exe" -m pip install uv
    
    echo [INFO] Download e installazione di MinerU in corso ^(potrebbe richiedere qualche minuto^)...
    "%VENV_DIR%\Scripts\python.exe" -m uv pip install -U "mineru[all]"
    
    echo [INFO] Installazione moduli aggiuntivi per OCR immagini...
    "%VENV_DIR%\Scripts\python.exe" -m uv pip install requests Pillow
    
    echo [INFO] Installazione completata con successo!
    echo.
)

:: Se ci sono argomenti passati trascinando i file sull'icona dello script
if not "%~1"=="" (
    if not exist "Output" mkdir "Output"
    call :PARSE_ARGS %*
    goto DONE
)

:PROMPT
echo ===================================================
echo     TRASFORMA PDF IN MARKDOWN CON MINERU
echo ===================================================
echo.
echo Trascina qui dentro uno o piu' file PDF e premi INVIO:
set "INPUT_FILES="
set /p INPUT_FILES="Percorsi PDF: "

if not defined INPUT_FILES goto PROMPT

:: Crea la cartella Output se non esiste
if not exist "Output" mkdir "Output"

:: Passa l'input come argomenti alla subroutine
call :PARSE_ARGS %INPUT_FILES%

:DONE
echo.
echo ===================================================
echo [COMPLETATO] Hai a disposizione solo il Markdown e le immagini nella cartella "Output"!
echo ===================================================
echo.
pause
exit /b

:: Subroutine che itera gli argomenti uno alla volta con shift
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

:: Lancia MinerU forzando l'uso della CPU (-b pipeline)
"%VENV_DIR%\Scripts\mineru.exe" -p "%PDF_FILE%" -o "%WORK_DIR%Output" -b pipeline

echo.
echo [IN CORSO] Pulizia dei file non essenziali...
for /R "%WORK_DIR%Output" %%I in (*.json *.pdf) do del /Q "%%I" 2>nul

:: Sposta il contenuto delle cartelle "auto" un livello sopra e rimuovile
for /D %%D in ("%WORK_DIR%Output\*") do (
    if exist "%%D\auto" (
        xcopy "%%D\auto\*" "%%D\" /E /Y /Q >nul 2>nul
        rmdir /S /Q "%%D\auto" 2>nul
    )
)

echo.
echo [IN CORSO] Estrazione del testo dalle immagini (OCR)...

:: Controlla se Ollama è già in ascolto sulla porta 11434
netstat -ano | findstr ":11434" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [INFO] Ollama gia' attivo.
    goto RUN_OCR
)

echo [INFO] Ollama non e' attivo. Avvio in background...
start /B "" ollama serve >nul 2>&1
:: Attende fino a 30 secondi che il server sia pronto
set /a WAIT=0

:WAIT_OLLAMA
timeout /t 2 /nobreak >nul
netstat -ano | findstr ":11434" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 goto OLLAMA_READY
set /a WAIT+=2
if %WAIT% lss 30 goto WAIT_OLLAMA
echo [AVVISO] Ollama non si e' avviato entro 30 secondi. L'OCR potrebbe fallire.
goto RUN_OCR

:OLLAMA_READY
echo [INFO] Ollama pronto!

:RUN_OCR
"%VENV_DIR%\Scripts\python.exe" "%WORK_DIR%postprocess_ocr.py" "%WORK_DIR%Output"

exit /b
