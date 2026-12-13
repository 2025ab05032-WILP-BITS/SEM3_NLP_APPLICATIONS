# Technical Report: Intelligent Grammar Error Detection and Correction

## 1. Problem definition and objectives
Describe automatic identification, classification and correction of grammatical errors while preserving meaning.

## 2. Dataset description
- Dataset: JFLEG (JHU Fluency-Extended GUG).
- Source URL: https://www.kaggle.com/datasets/thedevastator/jfleg-english-grammatical-error-benchmark
- Describe the downloaded files, number of examples, references and splits based on the actual dataset you inspected.
- Do not claim model training unless you actually fine-tuned a model.

## 3. System architecture
Explain the HTML/CSS/JavaScript frontend, Flask REST backend and NLP processing engine. Add a diagram.

## 4. NLP model and preprocessing
Explain sentence splitting, preservation of grammatical features, LanguageTool/rule-based fallback and optional pretrained T5 inference. State model version/configuration and limitations.

## 5. Flask API implementation
Document `POST /correct`, request JSON, validation, response JSON and error handling.

## 6. Frontend implementation
Explain textarea, Check Grammar and Clear buttons, fetch(), JSON, dynamic output and error handling.

## 7. Sample input and output
Include screenshots and at least three examples, including a correct control sentence.

## 8. Evaluation results
Run at least 30 sentences. Report actual precision, recall, F0.5, GLEU or exact-match accuracy. Include a table comparing at least two configurations.

| Configuration | Precision | Recall | F0.5 | Exact match | Overcorrection rate |
|---|---:|---:|---:|---:|---:|
| Rules only | Fill from run | Fill from run | Fill from run | Fill from run | Fill from run |
| LanguageTool + rules | Fill from run | Fill from run | Fill from run | Fill from run | Fill from run |
| Optional T5 + rules | Fill from run | Fill from run | Fill from run | Fill from run | Fill from run |

## 9. Failure-case analysis
Document at least three real observed failures:
1. An error the system missed.
2. An incorrect or meaning-changing correction.
3. An unnecessary correction of a correct sentence.
For each, include input, actual output, expected output and likely cause.

## 10. Limitations and future improvements
Discuss limited rule coverage, context ambiguity, model overcorrection, data size and evaluation coverage. Suggest fine-tuning on aligned JFLEG data, ERRANT evaluation, confidence thresholds and human review.

## 11. Mandatory analytical questions

### Q1. How does Flask communicate with an NLP model?
The browser sends a POST request to `/correct`. Flask validates the JSON text, passes it to the correction engine, receives sentence-level results and returns them as JSON. The engine may call LanguageTool or a pretrained sequence-to-sequence model.

### Q2. What is the role of JavaScript fetch() and why JSON?
`fetch()` sends the user's text asynchronously and reads the response without reloading the page. JSON is lightweight, language-independent and maps naturally to structured fields such as original text, category and correction.

### Q3. How does a pretrained Transformer perform GEC?
An encoder-decoder Transformer encodes the input sentence into contextual representations. Self-attention lets each token use information from surrounding words. The decoder generates a corrected token sequence conditioned on those representations. Sequence-to-sequence training teaches the model to map noisy sentences to fluent references. In this project, optional T5 is used for inference, not fine-tuned training.

### Q4. How can the app avoid correcting valid sentences?
Use a no-change decision when no reliable rule/model suggestion exists; set confidence thresholds; compare original and candidate outputs; maintain control sentences; and penalize changes that are not supported by detected errors. The included fallback is conservative, but LanguageTool/T5 can still overcorrect.

### Q5. Discuss three limitations and improvements.
1. Limited coverage of rare or context-dependent errors — improve with broader annotated data and fine-tuning.
2. Incorrect or meaning-changing suggestions — add semantic similarity checks and human review.
3. Overcorrection of correct sentences — use conservative thresholds, no-change controls and precision-focused evaluation.
