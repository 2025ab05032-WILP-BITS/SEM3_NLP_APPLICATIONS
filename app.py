import difflib
import re
import nltk
from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import language_tool_python

for pkg in ['punkt', 'punkt_tab']:
    try:
        nltk.data.find(f'tokenizers/{pkg}')
    except LookupError:
        nltk.download(pkg, quiet=True)

app = Flask(__name__)

MODEL_NAME = "vennify/t5-base-grammar-correction"
print("Loading T5 Grammar Correction model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

print("Initializing LanguageTool...")
tool = language_tool_python.LanguageTool('en-US')


def classify_error(original: str, corrected: str, lt_matches: list) -> tuple[str, str, str]:
    if original.strip() == corrected.strip():
        return "None", "No grammatical errors detected.", "Sentence is grammatically correct."

    orig_words = original.split()
    corr_words = corrected.split()
    matcher = difflib.SequenceMatcher(None, orig_words, corr_words)
    removed, added = [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ('replace', 'delete'):
            removed.extend(orig_words[i1:i2])
        if tag in ('replace', 'insert'):
            added.extend(corr_words[j1:j2])

    removed_str = " ".join(removed).strip(".,!?")
    added_str = " ".join(added).strip(".,!?")
    error_span = f"'{removed_str}' -> '{added_str}'" if removed_str or added_str else "Structure/Punctuation"

    articles = {'a', 'an', 'the'}
    prepositions = {'in', 'on', 'at', 'to', 'for', 'with', 'about', 'by', 'from', 'of', 'into'}
    sva_pairs = {
        ('go', 'goes'), ('goes', 'go'), ('have', 'has'), ('has', 'have'),
        ('was', 'were'), ('were', 'was'), ('is', 'are'), ('are', 'is'),
        ('do', 'does'), ('does', 'do')
    }

    rem_lower, add_lower = removed_str.lower(), added_str.lower()

    if (rem_lower, add_lower) in sva_pairs:
        return "Subject-verb agreement", error_span, f"The verb '{removed_str}' does not agree with its subject; use '{added_str}'."
    elif rem_lower in articles or add_lower in articles:
        return "Article and determiner errors", error_span, f"Incorrect or missing article/determiner ({error_span})."
    elif rem_lower in prepositions or add_lower in prepositions:
        return "Preposition errors", error_span, f"Incorrect or redundant preposition ({error_span})."
    elif any(k in rem_lower or k in add_lower for k in ['seen', 'saw', 'went', 'gone', 'ate', 'eaten', 'did', 'done']) or rem_lower.endswith('ed') or add_lower.endswith('ed'):
        return "Verb tense and aspect", error_span, f"Verb tense/aspect mismatch with time context ({error_span})."
    elif sorted(orig_words) == sorted(corr_words):
        return "Incorrect word order", error_span, "Words are arranged in an unnatural or ungrammatical order."
    elif lt_matches:
        return f"Grammar ({lt_matches[0].category})", error_span, lt_matches[0].message
    else:
        return "Verb tense / Syntax error", error_span, f"Adjusted phrasing ({error_span}) to preserve intended meaning."


def generate_t5_correction(sentence: str) -> str:
    inputs = tokenizer(f"grammar: {sentence}", return_tensors="pt", max_length=128, truncation=True)
    outputs = model.generate(inputs.input_ids, max_length=128, num_beams=4, early_stopping=True)
    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


def process_sentence(sentence: str, use_overcorrection_guard: bool = True) -> dict:
    sentence = sentence.strip()
    if not sentence:
        return {
            "original": "",
            "has_error": False,
            "identified_error": "None",
            "error_category": "None",
            "corrected": "",
            "explanation": "Empty sentence."
        }

    lt_matches = tool.check(sentence)
    t5_corrected = generate_t5_correction(sentence)
    similarity = difflib.SequenceMatcher(None, sentence.lower(), t5_corrected.lower()).ratio()

    if use_overcorrection_guard:
        word_diff = abs(len(sentence.split()) - len(t5_corrected.split()))
        # Only suppress T5 if LanguageTool found 0 errors AND T5 rewrote 2+ words (large rewrite)
        if len(lt_matches) == 0 and word_diff >= 2:
            final_corrected = sentence
        elif similarity < 0.55:
            final_corrected = language_tool_python.utils.correct(sentence, lt_matches)
        else:
            final_corrected = t5_corrected
    else:
        final_corrected = t5_corrected

    # Safe punctuation guard
    if sentence and final_corrected and sentence[-1] in '.!?' and final_corrected[-1] not in '.!?':
        final_corrected += sentence[-1]

    category, error_span, explanation = classify_error(sentence, final_corrected, lt_matches)
    return {
        "original": sentence,
        "has_error": sentence != final_corrected,
        "identified_error": error_span,
        "error_category": category,
        "corrected": final_corrected,
        "explanation": explanation
    }


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/correct", methods=["POST"])
def correct_grammar():
    data = request.get_json(silent=True)
    if not data or "text" not in data:
        return jsonify({"error": "Invalid JSON payload. Expected key 'text'."}), 400
    raw_text = data["text"].strip()
    if not raw_text:
        return jsonify({"error": "Input text cannot be empty."}), 400
    cleaned_text = re.sub(r'\s+', ' ', raw_text)
    sentences = nltk.sent_tokenize(cleaned_text)
    results = [process_sentence(sent) for sent in sentences if sent.strip()]
    return jsonify({"results": results}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
