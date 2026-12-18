# Intelligent Grammar Error Detection & Correction (GED/GEC) Web Application

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask%203.0-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![HuggingFace](https://img.shields.io/badge/NLP-T5%20Transformer-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/vennify/t5-base-grammar-correction)
[![LanguageTool](https://img.shields.io/badge/Rules-LanguageTool%20(en--US)-007ACC)](https://languagetool.org/)
[![Dataset](https://img.shields.io/badge/Benchmark-JFLEG-4B8BBE)](https://huggingface.co/datasets/jhu-clsp/jfleg)
[![Security](https://img.shields.io/badge/Security-XSS--Safe-10b981)](#frontend-security--ux)

An end-to-end, web-based **Intelligent Grammar Error Detection and Correction (GED/GEC)** application developed by **Group 142**. The system combines a pretrained **T5 Sequence-to-Sequence Transformer** (`vennify/t5-base-grammar-correction`) with **Rule-Based Linguistic Analysis** (`LanguageTool` + `difflib.SequenceMatcher` heuristics) and a **Three-Tier Overcorrection Prevention Guard** to detect, classify, explain, and correct grammatical errors while preserving the original meaning and leaving valid sentences untouched.

---

## Table of Contents
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [REST API Specification](#rest-api-specification)
- [NLP Engine & Overcorrection Prevention](#nlp-engine--overcorrection-prevention)
- [Experimental Evaluation & Error Analysis](#experimental-evaluation--error-analysis)
- [Frontend Security & UX](#frontend-security--ux)
- [Analytical Design Notes](#analytical-design-notes)
- [Limitations & Future Work](#limitations--future-work)

---

## Key Features

- **Multi-Sentence & Paragraph Processing:** Automatically normalizes whitespace (`re.sub(r'\s+', ' ', raw_text)`) and tokenizes paragraphs into individual sentences using `nltk.sent_tokenize()` (`punkt` / `punkt_tab`) while preserving case, punctuation, articles, tense, and word order.
- **Selectable Inference Modes:** Switch dynamically via the UI dropdown or REST API payload between:
  - `hybrid` *(default)* — Pretrained T5 + LanguageTool + Overcorrection Prevention Guard
  - `t5_only` — Raw pretrained T5 Seq2Seq model (`num_beams=4`)
  - `lt_only` — Deterministic rule-based `LanguageTool` (`en-US`)
- **7 Grammatical Error Categories:** Exceeds the 4-category requirement with targeted detection and explanations:
  - *Subject–verb agreement* (e.g., `"She go"` → `"She goes"`)
  - *Verb tense and aspect* (e.g., `"When I arrived, they already leave."` → `"left"`)
  - *Article and determiner errors* (e.g., `"an university book"` → `"a university book"`)
  - *Preposition errors* (e.g., `"interested on NLP"` → `"interested in NLP"`)
  - *Pronoun agreement*
  - *Singular and plural noun errors* (e.g., `"many book"` → `"many books"`)
  - *Incorrect word order*
- **Context-Dependent Correction:** Resolves long-range subject–verb agreement across prepositional phrases (e.g., *"The results of the experiment **is** significant."* → *"are"*; *"The list of items **are** on the desk."* → *"is"*).
- **Zero Overcorrection on Control Sentences:** Achieved a **`0.0%` overcorrection rate** across all valid control sentences on both the 52-sentence final benchmark and the 31-sentence v2 baseline.
- **XSS-Safe Interactive UI:** Sanitizes all server-returned strings with `escapeHtml()` before DOM insertion, highlights inline deletions/additions, and handles loading and error states cleanly.

---

## System Architecture

The application follows a decoupled **Three-Layer Architecture**:

```text
+-----------------------------------------------------------------------+
|  Layer 1: Frontend (HTML5, CSS3, Vanilla JavaScript Fetch API)        |
|  - Responsive Text Input, Mode Selector & Check/Clear Controls        |
|  - Asynchronous POST /correct JSON Communication                      |
|  - XSS-Safe DOM Rendering (escapeHtml) & Inline Diff Highlighting     |
+-----------------------------------+-----------------------------------+
                                    | HTTP POST /correct (JSON)
                                    v
+-----------------------------------------------------------------------+
|  Layer 2: Backend REST API (Python Flask - app.py)                    |
|  - Payload Validation & HTTP 400 / 200 Error Handling                 |
|  - Whitespace Normalization & NLTK Sentence Tokenization              |
|  - Structured JSON Serialization                                      |
+-----------------------------------+-----------------------------------+
                                    | Per-Sentence Pipeline
                                    v
+-----------------------------------------------------------------------+
|  Layer 3: Hybrid NLP Processing Engine                                |
|  1. Rule-Based Scanner (LanguageTool en-US)                           |
|  2. Pretrained T5 Seq2Seq Model (vennify/t5-base-grammar-correction)  |
|  3. Overcorrection Prevention Guard (word_diff >= 2, sim < 0.85/0.60) |
|  4. Linguistic Error Classifier (difflib opcodes + Explanations)      |
+-----------------------------------------------------------------------+
```

---

## Project Structure

```text
Group_142/
├── app.py                  # Flask REST API server & Hybrid NLP correction pipeline
├── evaluate.py             # 52-sentence benchmark script (32 curated + 20 JFLEG)
├── evaluation_results.csv  # Detailed per-sentence benchmark predictions
├── jfleg_dev.csv           # JFLEG validation split (755 rows from Hugging Face)
├── requirements.txt        # Python package dependencies
├── README.md               # Project documentation & execution instructions
├── Group_142.ipynb         # Complete Google Colab notebook
├── Group_142_Notebook.pdf  # Exported Colab notebook printout
├── Group_142_Report.pdf    # Standalone Technical Report (with diagram & Q1–Q5)
├── templates/
│   └── index.html          # Semantic HTML5 user interface
├── static/
│   ├── style.css           # Responsive styling, status badges & diff highlights
│   └── script.js           # Fetch API client, XSS sanitizer & dynamic card renderer
└── screenshots/
    ├── Screenshot-1.png    # Multi-sentence error detection & classification
    ├── Screenshot-2.png    # Context-dependent SVA & verb tense demo
    ├── Screenshot-3.png    # Valid control sentences (0% overcorrection)
    └── Screenshot-4.png    # Empty-input validation error banner
```

---

## Installation & Setup

### Prerequisites
- **Python 3.10+**
- **Java Runtime Environment (JRE 17+)** *(required by `language-tool-python`)*

### 1. Install System & Python Dependencies
**Ubuntu / Debian / Google Colab:**
```bash
sudo apt-get update && sudo apt-get install -y openjdk-17-jre-headless
pip install -r requirements.txt
```

**Windows / macOS:**
Ensure Java 17+ is installed and available on your `PATH`, then run:
```bash
pip install -r requirements.txt
```

### 2. Run the Flask Web Application
```bash
python app.py
```
On first launch, `app.py` initializes `vennify/t5-base-grammar-correction` (~890 MB) and `LanguageTool('en-US')` **once at startup** to avoid per-request reload overhead. Once running, open **`http://127.0.0.1:5000`** in your browser.

### 3. Run the Evaluation Suite
```bash
python evaluate.py
```
Executes the 3-way comparative evaluation (`lt_only`, `t5_only`, `hybrid`) across 52 test sentences (32 curated + 20 JFLEG rows), prints the per-category accuracy breakdown and Task 4C failure-case analysis, and exports `evaluation_results.csv`.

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
  "text": "She go to college every day. The students completed their assignments.",
  "mode": "hybrid",
  "use_overcorrection_guard": true
}
```
*(Both `mode` and `use_overcorrection_guard` are optional and default to `"hybrid"` and `true`.)*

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
This system uses `vennify/t5-base-grammar-correction` strictly for **inference** (`max_length=128`, `num_beams=4`, `early_stopping=True`) rather than training or fine-tuning weights from scratch. The T5 encoder builds bidirectional contextual embeddings across the entire sentence via self-attention, enabling it to resolve long-distance dependencies, while the decoder generates the corrected sequence autoregressively.

### 2. Three-Tier Overcorrection Prevention Guard
To prevent unnecessary paraphrasing of grammatically valid sentences:
1. **Zero-Error Rule Gate:** If `LanguageTool` detects zero rule violations (`len(lt_matches) == 0`) and T5 changes token length by `word_diff >= 2` or drops below `difflib.SequenceMatcher` similarity `< 0.85`, the rewrite is rejected and the original sentence is preserved.
2. **Semantic-Drift Fallback:** When `LanguageTool` flags an error but T5 diverges severely (`similarity < 0.60`), the pipeline falls back to conservative rule-based `language_tool_python.utils.correct(sentence, lt_matches)`.
3. **Punctuation Preservation:** Terminal punctuation (`.`, `!`, `?`) from the original input is preserved if omitted during beam-search decoding.

---

## Experimental Evaluation & Error Analysis

The system was benchmarked on **52 test sentences**: **32 curated sentences** (25 ungrammatical across 7 categories + 7 valid control sentences) plus **20 rows** from the **JFLEG** validation split (`jfleg_dev.csv`, 755 rows total).

### Comparative Performance Metrics

| Benchmark & Configuration | Precision | Recall | F0.5 Score | Exact Match | Overcorrection Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Final (32 curated + 20 JFLEG): `lt_only (guard=OFF)` | 0.323 | 0.222 | 0.296 | 0.327 | 0.0% |
| Final (32 curated + 20 JFLEG): `t5_only (guard=OFF)` | 0.371 | 0.289 | 0.351 | 0.385 | 0.0% |
| Final (32 curated + 20 JFLEG): **`hybrid (guard=ON)`** | **0.371** | **0.289** | **0.351** | **0.385** | **0.0%** |
| Earlier v2 (31 curated only): `languagetool` | 1.000 | 0.478 | 0.821 | 0.548 | 0.0% |
| Earlier v2 (31 curated only): **`hybrid_guarded`** | **1.000** | **0.522** | **0.845** | **0.581** | **0.0%** |

> **Why F0.5?** In Grammar Error Correction, false positives (modifying valid text) hurt usability more than missed subtle edits. $F_{0.5} = \frac{(1 + 0.5^2) \cdot P \cdot R}{0.5^2 \cdot P + R}$ weights **Precision twice as heavily as Recall**.

### Per-Category Exact-Match Breakdown (Final Benchmark — `hybrid`, `guard=ON`)

| Grammatical Category | Matched | Total | Exact-Match Accuracy |
| :--- | :---: | :---: | :---: |
| Control (Valid Sentences) | 7 | 7 | **100.0%** |
| Subject–verb agreement | 6 | 6 | **100.0%** |
| Preposition errors | 3 | 4 | 75.0% |
| Incorrect word order | 1 | 2 | 50.0% |
| Singular and plural noun errors | 1 | 2 | 50.0% |
| Article and determiner errors | 1 | 4 | 25.0% |
| Verb tense and aspect | 1 | 5 | 20.0% |
| Pronoun agreement | 0 | 2 | 0.0% |
| JFLEG (Single-reference subset) | 0 | 20 | 0.0% |

### Task 4C: Failure-Case Analysis (`hybrid`, `guard=ON`)
1. **Missed Errors (`MISSED_ERROR`: 10 found):** Subtle tense–adverb conflicts (*"I have seen him yesterday."*) and phonetic article exceptions (*"He bought an university book."*) were left unchanged when both T5 and LanguageTool assigned low edit probability.
2. **Incorrect / Meaning-Changing Corrections (`INCORRECT_OR_MEANING_CHANGING`: 22 found):** *"I saw elephant at the zoo."* was pluralized to *"elephants"* instead of inserting *"an"* (changing singular meaning); open-ended JFLEG fluency paraphrases also failed strict single-reference Exact Match against `correction_0`.
3. **Unnecessary Corrections (`UNNECESSARY_CORRECTION`: 0 found):** All 7 valid control sentences remained untouched (`0.0%` overcorrection rate).

---

## Frontend Security & UX
- **XSS Prevention:** All server-returned strings pass through `escapeHtml()` before DOM insertion.
- **Validation & Resilience:** Empty inputs are rejected both client-side and server-side (`HTTP 400`). The submit button is disabled during inference to prevent duplicate requests, and network errors display user-friendly banners.

---

## Analytical Design Notes
- **Flask–NLP Lifecycle:** Both the `T5` model and `LanguageTool` instance are initialized once in global server memory at startup (`app.py`), avoiding per-request reload latency during `/correct` API calls.
- **Asynchronous Frontend (`fetch` + JSON):** JavaScript `fetch()` sends non-blocking HTTP `POST` requests with `Content-Type: application/json`, updating DOM cards dynamically without page reloads.

---

## Limitations & Future Work
- **Inference Latency:** Sequential CPU beam search (`num_beams=4`) on `T5-base` adds latency on long paragraphs; exporting to **ONNX Runtime** with INT8 quantization or enabling GPU batching would significantly speed up inference.
- **Single-Reference EM & Heuristic Tagging:** Strict single-reference Exact Match penalizes valid JFLEG paraphrases; integrating multi-reference **GLEU** and **ERRANT** (ERRor ANnotation Toolkit) would provide standardized linguistic evaluation.
- **Sentence-Level Scope & Static Threshold:** Passing a sliding window of preceding sentences would enable cross-sentence tense/coreference checks, and token-level T5 confidence scores could replace the static `0.85` similarity threshold.