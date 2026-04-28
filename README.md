# MinerU PDF → Markdown Converter con OCR via Gemma (Ollama)

Converte PDF in Markdown usando [MinerU](https://github.com/opendatalab/MinerU), poi esegue un post-processing OCR sulle immagini estratte usando un modello multimodale locale (`gemma4:e4b`) tramite [Ollama](https://ollama.com/).

Le immagini informative (grafici, tabelle, formule, codice, slide) vengono trascritte in Markdown. Le immagini decorative vengono rimosse automaticamente.

---

## Struttura del progetto

```
MinerU/
├── Converti.bat          # Script Windows per la conversione (drag & drop PDF)
├── postprocess_ocr.py    # Post-processing OCR immagini via Ollama/Gemma
├── requirements.txt      # Dipendenze Python aggiuntive
└── Output/               # Cartella di output (creata automaticamente, non tracciata)
```

---

## Prerequisiti

- **Python 3.12** installato e raggiungibile come `py -3.12`
- **Ollama** installato e nel PATH → [ollama.com](https://ollama.com/)
- Modello Gemma scaricato: `ollama pull gemma4:e4b`

---

## Setup su Windows (CPU / NVIDIA)

Basta fare **doppio clic** su `Converti.bat` oppure trascinarci sopra uno o più file PDF.

Al **primo avvio** lo script crea automaticamente un ambiente virtuale (`mineru_venv/`) e installa tutte le dipendenze.

---

## Setup su Linux con AMD ROCm

> Testato su ROCm 6.x con GPU AMD (es. RX 6800, RX 7900, ecc.)

### 1. Installa Ollama con supporto ROCm

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Ollama rileva automaticamente ROCm se installato correttamente. Verifica:

```bash
ollama run gemma4:e4b "Ciao"
```

### 2. Crea l'ambiente virtuale Python

```bash
python3.12 -m venv mineru_venv
source mineru_venv/bin/activate
pip install uv
```

### 3. Installa MinerU con backend CPU (pipeline)

```bash
uv pip install -U "mineru[all]"
uv pip install -r requirements.txt
```

> **Nota ROCm:** MinerU usa internamente PaddleOCR/PyTorch. Se vuoi accelerazione GPU AMD, installa le versioni ROCm di PyTorch:
> ```bash
> uv pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2
> ```

### 4. Converti un PDF

```bash
# Attiva il venv
source mineru_venv/bin/activate

# Converti (backend CPU, sempre funzionante)
mineru -p "/path/al/file.pdf" -o "./Output" -b pipeline

# Post-processing OCR
python postprocess_ocr.py ./Output
```

---

## Come funziona il post-processing OCR

1. Scansiona tutti i file `.md` nella cartella `Output/`
2. Per ogni immagine `![...]()` trovata nel Markdown:
   - La invia a Ollama (`gemma4:e4b`) in base64
   - Gemma decide se l'immagine è **informativa** o **decorativa**
   - Se informativa → estrae il testo/struttura e lo inserisce nel Markdown come citazione `>`
   - Se decorativa → rimuove il placeholder e cancella il file immagine
3. Salva il Markdown aggiornato

---

## Note sul modello

- Il modello usato è `gemma4:e4b` (4B parametri, efficiente anche su GPU con 6–8 GB VRAM)
- L'endpoint Ollama è `http://localhost:11434/api/generate`
- Su ROCm la GPU viene usata automaticamente da Ollama se il driver è corretto
