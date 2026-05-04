# PDF to Markdown con GLM-OCR via Ollama

Converte PDF in Markdown usando un modello locale `glm-ocr:latest` eseguito con
Ollama. La pipeline non usa piu' MinerU: ogni pagina del PDF viene renderizzata
come immagine e inviata all'endpoint nativo Ollama `/api/generate`.

## Struttura

```text
mineru-pdf-to-markdown/
|-- Converti.bat             # Script Windows drag-and-drop
|-- convert_pdf_glmocr.py    # Pipeline PDF -> pagina immagine -> GLM-OCR -> Markdown
|-- requirements.txt         # Dipendenze Python leggere
`-- Output/                  # Output generato automaticamente
```

## Prerequisiti

- Python 3.12 disponibile come `py -3.12`
- Ollama installato e nel PATH
- Modello GLM-OCR per Ollama:

```powershell
ollama pull glm-ocr:latest
```

Se il modello manca, `Converti.bat` prova a scaricarlo automaticamente.

## Uso su Windows

Trascina uno o piu' PDF sopra `Converti.bat`, oppure fai doppio clic sul batch e
trascina i PDF nella finestra del terminale.

Al primo avvio lo script crea `glmocr_venv/` e installa solo:

- `requests`
- `PyMuPDF`

Il risultato viene salvato in:

```text
Output/<nome-pdf>/<nome-pdf>.md
```

Le pagine vengono renderizzate solo in memoria per essere inviate a GLM-OCR.
Le immagini non decorative utili al contesto, come diagrammi, grafi, screenshot
e schemi incorporati nel PDF, vengono ritagliate in memoria e inviate a GLM-OCR
con un prompt dedicato. Nel Markdown finale non vengono inseriti placeholder,
link immagine o riferimenti a file: il contenuto utile della figura viene
trascritto o descritto come testo Markdown.

GLM-OCR viene usato attraverso l'endpoint nativo Ollama `/api/generate`, non
attraverso l'API OpenAI-compatible. Lo script invia sempre `model`,
`images`, `prompt`, `stream: false` e temperatura 0, come richiesto dal formato
nativo di Ollama.

GLM-OCR viene usato in due passaggi separati: prima text/table recognition su
tutta la pagina; poi figure recognition quando lo script rileva contenuto
visuale utile. Se possibile, il secondo passaggio lavora sul ritaglio della
figura; altrimenti usa un render della pagina in cui il testo selezionabile del
PDF e' mascherato. In questo modo formule e matrici gia' lette come testo non
vengono ripetute, mentre diagrammi non selezionabili, come reti di Petri o
schemi vettoriali, possono essere trascritti o descritti in Markdown.

Per i grafi vettoriali presenti nel PDF, lo script aggiunge anche un fallback
locale: quando riesce a riconoscere nodi, frecce e label direttamente dalla
struttura PDF, inserisce nel Markdown gli archi del grafo anche se il secondo
passaggio del modello non restituisce testo utile.

Immagini decorative, stock image, loghi, meme non essenziali e visuali puramente
illustrative vengono ignorati.

Dopo ogni PDF il batch esegue `ollama stop glm-ocr:latest` per liberare VRAM
prima di passare al file successivo.

## Configurazione

Il batch usa questi valori predefiniti:

```text
Endpoint: http://localhost:11434/api/generate
Modello:  glm-ocr:latest
DPI:      150
Max edge: 1600 px
Timeout pagina: 240s
Trascrizione figure utili: auto
Render pagina debug: no
Figure recognition: auto
Timeout figure: 90s
```

Puoi cambiare modello e rendering con variabili d'ambiente:

```powershell
$env:GLMOCR_MODEL = "glm-ocr:latest"
$env:GLMOCR_DPI = "150"
$env:GLMOCR_MAX_EDGE = "1600"
$env:GLMOCR_TIMEOUT = "240"
$env:GLMOCR_FIGURE_TIMEOUT = "90"
$env:GLMOCR_VISUAL_POLICY = "auto"  # auto, always, never
.\Converti.bat "C:\percorso\file.pdf"
```

Per disattivare la trascrizione testuale delle figure:

```powershell
.\glmocr_venv\Scripts\python.exe .\convert_pdf_glmocr.py "file.pdf" --output ".\Output" --model "glm-ocr:latest" --no-visual-text
```

Per debugging puoi salvare i render delle pagine senza linkarli nel Markdown:

```powershell
.\glmocr_venv\Scripts\python.exe .\convert_pdf_glmocr.py "file.pdf" --output ".\Output" --model "glm-ocr:latest" --keep-page-images
```

I render debug finiscono in `Output/<nome-pdf>/page_renders/`: `page_XXXX.png`
contiene la pagina completa, `figure_XXXX.png` contiene il render usato per il
secondo passaggio sulle figure con il testo selezionabile mascherato, e
`figure_crop_XXXX_YY.png` contiene gli eventuali ritagli delle figure rilevate.
Questi file servono solo per debug e non vengono linkati nel Markdown.

Il Markdown viene aggiornato dopo ogni pagina completata, quindi una conversione
interrotta lascia comunque un checkpoint leggibile.

Se vuoi saltare il secondo passaggio sulle figure, ad esempio per velocizzare una
conversione solo testuale:

```powershell
.\glmocr_venv\Scripts\python.exe .\convert_pdf_glmocr.py "file.pdf" --output ".\Output" --model "glm-ocr:latest" --no-figure-recognition
```

Se vuoi forzare il secondo passaggio su ogni pagina:

```powershell
.\glmocr_venv\Scripts\python.exe .\convert_pdf_glmocr.py "file.pdf" --output ".\Output" --model "glm-ocr:latest" --force-figure-recognition
```

### Nota GPU AMD / ROCm

Il batch non forza Vulkan o altri backend: usa il server Ollama gia' in
esecuzione, oppure avvia `ollama serve` lasciando a Ollama la tua configurazione
ROCm.

Verifica:

```powershell
ollama ps
```

La colonna `PROCESSOR` deve mostrare GPU o una percentuale CPU/GPU, non solo
`100% CPU`.

Lo script Python accetta anche opzioni dirette:

```powershell
.\glmocr_venv\Scripts\python.exe .\convert_pdf_glmocr.py "file.pdf" --output ".\Output" --model "glm-ocr:latest"
```

## Verifiche utili

```powershell
ollama --version
ollama list
ollama show glm-ocr:latest
ollama ps
```

Test endpoint:

```powershell
Invoke-RestMethod -Uri http://localhost:11434/api/generate -Method Post -Body '{"model":"glm-ocr:latest","prompt":"Hello","stream":false}' -ContentType "application/json"
```
