import os
import re
import sys
import base64
import requests

def postprocess_markdown(output_dir):
    md_files = []
    
    # Trova tutti i file markdown
    for root, dirs, files in os.walk(output_dir):
        for f in files:
            if f.endswith('.md'):
                md_files.append(os.path.join(root, f))
                
    if not md_files:
        print("[OCR] Nessun file Markdown trovato nell'output.")
        return

    # Regex per trovare tag immagini: ![alt](path)
    img_pattern = re.compile(r'!\[.*?\]\((.*?)\)')
    
    for md_path in md_files:
        print(f"[OCR] Analisi del file: {md_path}")
        with open(md_path, 'r', encoding='utf-8') as file:
            content = file.read()
            
        images_found = img_pattern.findall(content)
        if not images_found:
            continue
            
        modified_content = content
        md_dir = os.path.dirname(md_path)
        
        for img_rel_path in images_found:
            # MinerU di solito salva i percorsi in relativo rispetto al file md
            img_abs_path = os.path.normpath(os.path.join(md_dir, img_rel_path))
            
            if os.path.exists(img_abs_path):
                print(f"[OCR] Elaborazione immagine: {img_rel_path} ...", end=" ", flush=True)
                
                try:
                    with open(img_abs_path, "rb") as img_file:
                        img_base64 = base64.b64encode(img_file.read()).decode("utf-8")
                    
                    url = "http://localhost:11434/api/generate"
                    prompt = (
                        "Analizza questa immagine e determina se contiene informazioni rilevanti per appunti di studio.\n\n"
                        "Sono INFORMATIVE: grafici, tabelle, diagrammi, schemi, formule matematiche, pseudocodice, "
                        "codice sorgente, testo strutturato, slide con contenuto tecnico o teorico.\n\n"
                        "NON sono informative: foto decorative, meme, illustrazioni generiche, clipart, loghi, "
                        "immagini puramente estetiche senza contenuto testuale o dati.\n\n"
                        "Se l'immagine NON e' informativa, rispondi SOLO con la parola: SKIP\n\n"
                        "Se l'immagine E' informativa, estrai e trascrivi tutto il contenuto rilevante "
                        "(testo, dati, struttura di tabelle, assi di grafici, etichette). "
                        "Mantieni la formattazione Markdown dove appropriato (tabelle, codice in ```). "
                        "Non aggiungere introduzioni o commenti, solo il contenuto estratto."
                    )
                    
                    payload = {
                        "model": "gemma4:e4b",
                        "prompt": prompt,
                        "images": [img_base64],
                        "stream": False
                    }
                    
                    response = requests.post(url, json=payload, timeout=120)
                    response.raise_for_status()
                    raw_response = response.json().get("response", "").strip()
                    
                    # Se Gemma ha classificato l'immagine come non informativa, la saltiamo
                    if raw_response.upper().startswith("SKIP"):
                        full_text = ""
                    else:
                        full_text = raw_response
                        
                except Exception as e:
                    print(f"Errore API Ollama: {e}")
                    full_text = ""
                
                if full_text and len(full_text) > 3:
                    print(f"Contenuto informativo trovato ({len(full_text)} caratteri).")
                    # Sostituisci il tag immagine con il contenuto estratto
                    replacement = "\n> **Contenuto estratto dall'immagine:**\n> " + full_text.replace("\n", "\n> ") + "\n"
                    modified_content = re.sub(r'!\[.*?\]\(' + re.escape(img_rel_path) + r'\)', lambda m: replacement, modified_content)
                    
                    # Elimina l'immagine processata per fare pulizia
                    try:
                        os.remove(img_abs_path)
                    except Exception as e:
                        print(f"  [Avviso] Impossibile eliminare {img_abs_path}: {e}")
                else:
                    print("Immagine decorativa, saltata. Rimuovo il placeholder.")
                    # Rimuovi il placeholder immagine dal markdown (incluso eventuale a capo)
                    modified_content = re.sub(r'!\[.*?\]\(' + re.escape(img_rel_path) + r'\)\n?', '', modified_content)
                    
                    # Elimina l'immagine decorativa per fare pulizia nella cartella Output
                    try:
                        os.remove(img_abs_path)
                    except Exception as e:
                        print(f"  [Avviso] Impossibile eliminare {img_abs_path}: {e}")
            else:
                pass
                
        # Salva le modifiche se necessario
        if modified_content != content:
            with open(md_path, 'w', encoding='utf-8') as file:
                file.write(modified_content)
            print(f"[OCR] File aggiornato: {md_path}")

if __name__ == '__main__':
    if len(sys.argv) > 1:
        out_dir = sys.argv[1]
    else:
        out_dir = os.path.join(os.path.dirname(__file__), 'Output')
        
    print("===================================================")
    print("[OCR] Avvio scansione OCR sulle immagini esportate...")
    postprocess_markdown(out_dir)
    print("[OCR] Processo completato.")
    print("===================================================")
