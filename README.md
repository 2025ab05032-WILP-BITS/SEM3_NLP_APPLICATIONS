# Intelligent Grammar Error Detection & Correction (GED/GEC) Web Application

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask%203.0-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![HuggingFace](https://img.shields.io/badge/NLP-T5%20Transformer-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/vennify/t5-base-grammar-correction)
[![LanguageTool](https://img.shields.io/badge/Rules-LanguageTool-007ACC)](https://languagetool.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

An end-to-end, web-based **Intelligent Grammar Error Detection and Correction (GED/GEC)** application powered by a **Hybrid NLP Engine**. The system combines a pretrained **T5 Sequence-to-Sequence Transformer** (`vennify/t5-base-grammar-correction`) with **Rule-Based Linguistic Analysis** (`LanguageTool` + `difflib` heuristics) and an **Overcorrection Prevention Guard** to detect, classify, explain, and correct grammatical errors while preserving the original meaning and leaving valid sentences untouched.

---

## Table of Contents
- [Features](#-features)
- [System Architecture](#-system-architecture)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [REST API Specification](#-rest-api-specification)
- [NLP Engine & Overcorrection Prevention](#-nlp-engine--overcorrection-prevention)
- [Experimental Evaluation & Error Analysis](#-experimental-evaluation--error-analysis)
- [Analytical Design Notes](#-analytical-design-notes)
- [Limitations & Future Work](#-limitations--future-work)

---

## Features

- **Multi-Sentence & Paragraph Processing:** Automatically tokenizes multi-sentence inputs using `NLTK` (`punkt`) while preserving case, punctuation, and syntactic context.
- **Hybrid Error Detection & Classification:** Identifies and categorizes errors across key English grammar dimensions:
  - *Subject–Verb Agreement* (e.g., `"She go"` $\rightarrow$ `"She goes"`)
  - *Verb Tense and Aspect* (e.g., `"I have seen him yesterday"` $\rightarrow$ `"I saw him yesterday"`)
  - *Article and Determiner Errors* (e.g., `"an university book"` $\rightarrow$ `"a university book"`)
  - *Preposition Errors* (e.g., `"interested on NLP"` $\rightarrow$ `"interested in NLP"`)
  - *Incorrect Word Order & Syntax*
- **Overcorrection Prevention Guard:** Protects grammatically valid control sentences from unnecessary stylistic paraphrasing (`0.0%` overcorrection rate on benchmark control sentences).
- **Interactive Diff Highlighting:** Real-time frontend UI highlights deleted erroneous tokens in red strikethrough and inserted corrections in green, paired with human-readable grammatical explanations.

---

## System Architecture

The application follows a decoupled **Three-Layer Architecture**:

```text
+-----------------------------------------------------------------------+
|  Layer 1: Frontend (HTML5, CSS3, Vanilla JavaScript Fetch API)        |
|  - Responsive Text Input & Sample Loader                              |
|  - Asynchronous POST /correct JSON Communication                      |
|  - Dynamic DOM Rendering & Word-Level Diff Highlighting               |
+-----------------------------------+-----------------------------------+
                                    | HTTP POST /correct (JSON)
                                    v
+-----------------------------------------------------------------------+
|  Layer 2: Backend REST API (Python Flask)                             |
|  - Input Validation & Whitespace Normalization                        |
|  - NLTK Sentence Tokenization (nltk.sent_tokenize)                    |
|  - JSON Serialization & Error Handling (400 / 500 Status Codes)       |
+-----------------------------------+-----------------------------------+
                                    | Sentence Pipeline
                                    v
+-----------------------------------------------------------------------+
|  Layer 3: Hybrid NLP Processing Engine                                |
|  1. Rule-Based Scanner (LanguageTool en-US)                           |
|  2. Pretrained T5 Seq2Seq Model (vennify/t5-base-grammar-correction)  |
|  3. Overcorrection Prevention Guard (Word-Diff & Similarity Gates)    |
|  4. Linguistic Error Classifier & Explanation Generator               |
+-----------------------------------------------------------------------+
```

---

## Project Structure

```text
grammar-correction-app/
├── app.py                  # Flask REST API server & Hybrid NLP correction pipeline
├── evaluate.py             # Benchmark evaluation script (31 test sentences & metrics)
├── requirements.txt        # Python package dependencies
├── templates/
│   └── index.html          # Semantic HTML5 user interface
└── static/
    ├── style.css           # Responsive styling, status badges & diff highlights
    └── script.js           # Fetch API client, input validation & dynamic card rendering
```

---

## Installation & Setup

### Prerequisites
- **Python 3.10+**
- **Java Runtime Environment (JRE 17+)** *(required by `language-tool-python` for local rule checking)*

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/grammar-correction-app.git
cd grammar-correction-app
```

### 2. Install System & Python Dependencies
**Ubuntu / Debian / Google Colab:**
```bash
sudo apt-get update && sudo apt-get install -y openjdk-17-jre-headless
pip install -r requirements.txt
```

**Windows / macOS:**
Ensure Java 17+ is installed and on your `PATH`, then run:
```bash
pip install -r requirements.txt
```

### 3. Run the Flask Web Application
```bash
python app.py
```
On the first launch, the server automatically downloads the pretrained `vennify/t5-base-grammar-correction` weights (~890 MB) and initializes LanguageTool. Once running, open **`http://127.0.0.1:5000`** in your browser.

### 4. Run the Evaluation Suite
```bash
python evaluate.py
```

---

## REST API Specification

### `POST /correct`
Analyzes an English sentence or paragraph and returns per-sentence grammatical error classifications and corrections.

#### Request Headers
```http
Content-Type: application/json
```

#### Request Body
```json
{
  "text": "She go to college every day. The students completed their assignments."
}
```

#### Response (`200 OK`)
```json
{
  "results": [
    {
      "original": "She go to college every day.",
      "has_error": true,
      "identified_error": "'go' -> 'goes'",
      "error_category": "Subject-verb agreement",
      "corrected": "She goes to college every day.",
      "explanation": "The verb 'go' does not agree with its subject; use 'goes'."
    },
    {
      "original": "The students completed their assignments.",
      "has_error": false,
      "identified_error": "No grammatical errors detected.",
      "error_category": "None",
      "corrected": "The students completed their assignments.",
      "explanation": "Sentence is grammatically correct."
    }
  ]
}
```

#### Error Responses
- **`400 Bad Request`:** Missing `"text"` key, malformed JSON, or empty/whitespace-only string.

---

## NLP Engine & Overcorrection Prevention

### 1. Pretrained Inference vs. Model Training
This system utilizes `vennify/t5-base-grammar-correction` strictly for **inference** (forward pass with beam search decoding, `num_beams=4`) rather than training or fine-tuning weights from scratch. The T5 encoder builds bidirectional contextual embeddings across the entire sentence, allowing it to resolve long-distance dependencies (e.g., matching *"The results"* with *"are"* across *"of the experiment"*), while the decoder generates the corrected sequence autoregressively.

### 2. Three-Tier Overcorrection Prevention Guard
Pure sequence-to-sequence models can occasionally paraphrase grammatically valid sentences. To prevent overcorrection:
1. **Rule-Verification & Multi-Word Rewrite Gate:** If `LanguageTool` detects zero rule violations (`len(lt_matches) == 0`) and T5 alters the token length by $\ge 2$ words (`word_diff >= 2`), the edit is treated as stylistic paraphrasing and suppressed.
2. **Semantic Hallucination Guard:** If character-level `SequenceMatcher` similarity drops below `0.55`, the generative output is rejected in favor of `LanguageTool`'s conservative rule fix.
3. **Punctuation Preservation:** Terminal punctuation (`.`, `!`, `?`) from the original input is preserved if omitted during decoding.

---

## Experimental Evaluation & Error Analysis

The system was benchmarked on **31 unseen evaluation sentences** (23 ungrammatical sentences modeled on the **JFLEG** corpus across 6 error categories + 8 grammatically valid control sentences).

### Comparative Performance Metrics

| Approach | Precision | Recall | $F_{0.5}$ Score | Exact-Match Accuracy | Overcorrection Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rule-Based (`LanguageTool`)** | 1.000 | 0.478 | 0.821 | 54.8% | 0.0% |
| **Raw `T5` Pretrained Model** | 1.000 | 0.522 | 0.845 | 58.1% | 0.0% |
| **Hybrid `T5` + Tuned Guard** | **1.000** | **0.522** | **0.845** | **58.1%** | **0.0%** |

> **Why $F_{0.5}$?** In Grammar Error Correction, false positives (modifying valid user text) hurt usability more than missed subtle edits. $F_{0.5} = \frac{(1 + 0.5^2) \cdot P \cdot R}{0.5^2 \cdot P + R}$ weights **Precision twice as heavily as Recall**.

### Representative Failure-Case Analysis
1. **Undetected Prescriptive Error (False Negative):** *"Everyone must bring their own laptop."* — Modern Transformer models trained on contemporary corpora accept singular *they/their* as natural English rather than enforcing prescriptive *his or her* agreement.
2. **Ambiguous Discourse Context:** *"When I reached the station, the train left."* — Without surrounding paragraph context, sentence-level models may leave simple past *"left"* unchanged instead of shifting to past perfect *"had left"*.
3. **Strict String-Match Sensitivity:** Minor orthographical differences (e.g., *"everyday"* vs. *"every day"*) lower strict case-insensitive exact-match accuracy even when the underlying grammatical error is resolved.

---

## Analytical Design Notes

- **Flask–NLP Lifecycle:** The `T5` model and `LanguageTool` instance are initialized once in global server memory at startup (`app.py`), avoiding per-request model reload overhead during `/correct` API calls.
- **Asynchronous Frontend (`fetch` + JSON):** JavaScript `fetch()` sends non-blocking HTTP `POST` requests with `Content-Type: application/json`, updating DOM cards dynamically without full-page reloads while catching network or validation errors cleanly.

---

## Limitations & Future Work

- **Sentence-Level Scope:** Sentences are evaluated independently via `nltk.sent_tokenize()`. Passing a sliding window of adjacent sentences would enable cross-sentence tense and coreference consistency checks.
- **Heuristic Error Labeling:** Word-diff heuristics work reliably for single-error sentences but can under-classify multi-error edits. Integrating **ERRANT** (ERRor ANnotation Toolkit) would provide standardized 25-category linguistic alignment.
- **CPU Inference Latency:** Beam search (`num_beams=4`) on `T5-base` requires ~300–600 ms per sentence on CPU; exporting to **ONNX Runtime** with INT8 quantization can reduce latency by 2–3×.
