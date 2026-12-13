# Intelligent Grammar Error Detection and Correction

A student project scaffold implementing a Flask REST API, browser frontend, hybrid correction engine, JFLEG dataset preparation helper, and a 30-sentence evaluation script.

## 1. Requirements

- Python 3.10 or newer
- Java runtime (recommended) for `language-tool-python`
- Internet access on first LanguageTool startup so the local LanguageTool package can obtain its engine
- Optional: a machine with adequate RAM/disk for the Hugging Face T5 model

## 2. Setup

### Windows PowerShell
```powershell
cd grammar_error_correction_project
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### macOS / Linux
```bash
cd grammar_error_correction_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Run the application

```bash
python app.py
```
Open http://127.0.0.1:5000 in a browser.

Check API health:
```bash
curl http://127.0.0.1:5000/health
```

Test the correction endpoint:
```bash
curl -X POST http://127.0.0.1:5000/correct \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"She go to college every day. They was playing cricket.\"}"
```

Windows PowerShell alternative:
```powershell
$body = @{ text = "She go to college every day. They was playing cricket." } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:5000/correct -Method Post -ContentType "application/json" -Body $body
```

## 4. Engine configuration

Default mode attempts to use LanguageTool locally and also includes conservative hand-written fallback rules. If Java is unavailable or LanguageTool cannot start, the app continues with fallback rules. Check `/health` for the active engine description.

To disable LanguageTool:
- Windows PowerShell: `$env:USE_LANGUAGETOOL="0"`
- macOS/Linux: `export USE_LANGUAGETOOL=0`

Optional T5 mode (downloads model weights on first use):
```bash
pip install transformers torch
```
Windows PowerShell:
```powershell
$env:USE_T5="1"
python app.py
```
macOS/Linux:
```bash
USE_T5=1 python app.py
```
The default model is `vennify/t5-base-grammar-correction`. Model availability and hardware requirements can change. T5 is optional because model downloads can be large and slow.

## 5. JFLEG dataset preparation (Task 1)

1. Download the JFLEG dataset from the Kaggle URL specified in the assignment.
2. Extract it into a folder, for example `datasets/JFLEG/`.
3. Run:
```bash
python prepare_jfleg.py datasets/JFLEG
```
This produces `data/jfleg_manifest.csv`, an inventory of the extracted source files. Inspect the dataset's actual file layout and create sentence/reference pairs according to its schema before any training or fine-tuning. This project uses pretrained inference by default; it does not claim to train or fine-tune T5.

Preprocessing principles:
- Preserve case, punctuation, articles, tense, number and word order.
- Avoid stemming or stop-word removal because these can destroy grammatical signals.
- Split sentences while retaining sentence punctuation.
- Keep original and reference-corrected versions aligned if constructing evaluation pairs.

## 6. Evaluation (Task 4)

Run:
```bash
python evaluate.py
```
The script evaluates 30 illustrative examples in `data/test_sentences.csv`. It reports sentence-level error-detection precision, recall, F0.5, exact-match correction accuracy, and overcorrection rate on correct controls.

Important: this is a small assignment test set, not a statistically robust benchmark. For your final report, add your own unseen sentences, manually verify reference corrections, and preferably evaluate each model/configuration separately. GLEU/ERRANT can be added if installed and configured with aligned reference/hypothesis files.

## 7. Two-approach comparison for Task 4

Run the same labelled test set under at least two configurations:
- Configuration A: fallback rules only (`USE_LANGUAGETOOL=0`, `USE_T5=0`)
- Configuration B: LanguageTool + fallback rules (default)
- Optional Configuration C: T5 + fallback (`USE_T5=1`)

Record the output metrics from each run in your report. Do not invent results: report the values produced by your actual execution environment.

## 8. Architecture / request-response flow

1. Browser collects text from the textarea.
2. `static/app.js` sends JSON to `POST /correct` with `fetch()`.
3. Flask validates the JSON and calls `GrammarCorrectionEngine.correct_text()`.
4. The engine splits the text into sentences, attempts LanguageTool, applies conservative fallback patterns, and optionally invokes T5.
5. Flask serializes original sentence, category, corrected sentence and explanation as JSON.
6. JavaScript renders results into the page without reloading.

## 9. Limitations to discuss

- The fallback rules cover only a small set of patterns.
- LanguageTool may return style suggestions, and its category mapping is approximate.
- T5 can overcorrect, alter meaning, or produce different outputs depending on model version.
- Sentence splitting can fail on abbreviations and complex punctuation.
- The 30 examples are small and partly illustrative; they do not represent all English varieties or domains.
- Context-dependent meaning, long-distance agreement, ambiguous pronouns and discourse context remain difficult.

## 10. Suggested report structure

Use `REPORT_TEMPLATE.md` as a report outline. Include screenshots of the running application and paste the real output table from your evaluation runs.
