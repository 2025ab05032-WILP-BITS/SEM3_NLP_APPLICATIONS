"""
Hybrid grammar correction engine.
Primary: LanguageTool local Python integration (requires Java).
Fallback: conservative rule-based corrections for common assignment examples.
Optional: T5 model through Hugging Face Transformers (set USE_T5=1).
"""
import os
import re

USE_T5 = os.getenv("USE_T5", "0") == "1"
USE_LANGUAGETOOL = os.getenv("USE_LANGUAGETOOL", "1") == "1"
T5_MODEL_NAME = os.getenv("T5_MODEL_NAME", "vennify/t5-base-grammar-correction")

try:
    import language_tool_python
except Exception:
    language_tool_python = None

class GrammarCorrectionEngine:
    def __init__(self):
        self.tool = None
        self.t5 = None
        self.t5_tokenizer = None

        if USE_LANGUAGETOOL and language_tool_python is not None:
            try:
                self.tool = language_tool_python.LanguageTool("en-US")
            except Exception as exc:
                print("LanguageTool unavailable; using fallback rules:", exc)

        if USE_T5:
            try:
                from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
                self.t5_tokenizer = AutoTokenizer.from_pretrained(T5_MODEL_NAME)
                self.t5 = AutoModelForSeq2SeqLM.from_pretrained(T5_MODEL_NAME)
            except Exception as exc:
                print("T5 unavailable; continuing without it:", exc)

        active = []
        if self.tool: active.append("LanguageTool")
        if self.t5: active.append("T5")
        active.append("Conservative rules")
        self.engine_name = " + ".join(active)

    def split_sentences(self, text):
        # Keep punctuation attached to each sentence.
        parts = re.split(r'(?<=[.!?])\s+', text.strip())
        return [p.strip() for p in parts if p.strip()]

    def classify(self, message, sentence=""):
        m = message.lower()
        s = sentence.lower()
        if any(x in m for x in ["subject-verb", "verb agrees", "agreement", "singular verb", "plural verb"]):
            return "Subject–verb agreement"
        if any(x in m for x in ["tense", "past", "present perfect", "verb form"]):
            return "Verb tense and aspect"
        if any(x in m for x in ["article", "determiner", "a/an", "the"]):
            return "Article and determiner"
        if "preposition" in m or any(x in m for x in ["interested on", "depend of", "good in"]):
            return "Preposition"
        if "pronoun" in m:
            return "Pronoun agreement"
        if "plural" in m or "singular" in m or "number" in m:
            return "Singular/plural noun"
        if "word order" in m:
            return "Incorrect word order"
        return "Grammar / style"

    def rule_correction(self, sentence):
        """Small, transparent fallback set; not a substitute for a full GEC model."""
        original = sentence
        s = sentence

        replacements = [
            (r'\bShe go\b', 'She goes', 'Subject–verb agreement', 'Third-person singular subject requires “goes”.'),
            (r'\bHe go\b', 'He goes', 'Subject–verb agreement', 'Third-person singular subject requires “goes”.'),
            (r'\bIt go\b', 'It goes', 'Subject–verb agreement', 'Third-person singular subject requires “goes”.'),
            (r'\bHe have\b', 'He has', 'Subject–verb agreement', '“He” takes “has” in the present perfect.'),
            (r'\bShe have\b', 'She has', 'Subject–verb agreement', '“She” takes “has” in the present perfect.'),
            (r'\bThey was\b', 'They were', 'Subject–verb agreement', 'Plural subject “they” takes “were”.'),
            (r'\bWe was\b', 'We were', 'Subject–verb agreement', 'Plural subject “we” takes “were”.'),
            (r'\bYou was\b', 'You were', 'Subject–verb agreement', '“You” takes “were”.'),
            (r'\bEach student have\b', 'Each student has', 'Subject–verb agreement', '“Each” takes a singular verb.'),
            (r'\bThe results of the experiment is\b', 'The results of the experiment are', 'Subject–verb agreement', 'The head noun “results” is plural.'),
            (r'\binterested on\b', 'interested in', 'Preposition', 'The standard collocation is “interested in”.'),
            (r'\bdiscussed about\b', 'discussed', 'Preposition', '“Discuss” takes a direct object; “about” is unnecessary here.'),
            (r'\ban university\b', 'a university', 'Article and determiner', '“University” begins with a /y/ consonant sound, so use “a”.'),
            (r'\ba hour\b', 'an hour', 'Article and determiner', '“Hour” begins with a vowel sound, so use “an”.'),
            (r'\bI have seen him yesterday\b', 'I saw him yesterday', 'Verb tense and aspect', 'A finished past-time expression such as “yesterday” normally takes simple past.'),
            (r'\bShe don\'t\b', "She doesn't", 'Subject–verb agreement', 'Third-person singular subjects take “doesn’t”.'),
            (r'\bHe don\'t\b', "He doesn't", 'Subject–verb agreement', 'Third-person singular subjects take “doesn’t”.'),
        ]
        for pattern, replacement, category, explanation in replacements:
            updated, count = re.subn(pattern, replacement, s, flags=re.IGNORECASE)
            if count:
                return updated, category, explanation
        return original, None, None

    def languagetool_correction(self, sentence):
        if not self.tool:
            return None
        matches = self.tool.check(sentence)
        if not matches:
            return None
        # LanguageTool's built-in corrector chooses a replacement for detected matches.
        corrected = language_tool_python.utils.correct(sentence, matches)
        if corrected == sentence:
            return None
        # Use the highest-priority match to provide a useful category and explanation.
        match = sorted(matches, key=lambda x: getattr(x, "rule_issue_type", "") == "misspelling")[0]
        category = self.classify(
            f"{getattr(match, 'message', '')} {getattr(match, 'rule_id', '')}", sentence
        )
        explanation = getattr(match, "message", "LanguageTool identified a possible grammar issue.")
        return corrected, category, explanation

    def t5_correction(self, sentence):
        if not self.t5 or not self.t5_tokenizer:
            return None
        import torch
        inputs = self.t5_tokenizer("grammar: " + sentence, return_tensors="pt",
                                   truncation=True, max_length=256)
        with torch.no_grad():
            output = self.t5.generate(**inputs, max_length=256, num_beams=4)
        corrected = self.t5_tokenizer.decode(output[0], skip_special_tokens=True).strip()
        if corrected and corrected != sentence:
            return corrected, "Model-based correction", "Suggested by the optional T5 sequence-to-sequence model."
        return None

    def correct_sentence(self, sentence):
        # Prefer high-confidence LanguageTool suggestions; then transparent local rules.
        lt_result = self.languagetool_correction(sentence)
        if lt_result:
            corrected, category, explanation = lt_result
            return self._result(sentence, corrected, category, explanation)

        rule_result = self.rule_correction(sentence)
        if rule_result[1]:
            return self._result(sentence, *rule_result)

        # T5 is optional and only used if enabled; conservative guard avoids large changes.
        t5_result = self.t5_correction(sentence)
        if t5_result:
            corrected, category, explanation = t5_result
            if self._similarity_ratio(sentence, corrected) >= 0.55:
                return self._result(sentence, corrected, category, explanation)

        return self._result(sentence, sentence, "No error detected",
                            "No correction was made. The sentence may already be correct or the issue may be outside the engine's coverage.")

    @staticmethod
    def _similarity_ratio(a, b):
        from difflib import SequenceMatcher
        return SequenceMatcher(None, a.lower(), b.lower()).ratio()

    @staticmethod
    def _result(original, corrected, category, explanation):
        return {
            "original": original,
            "detected_error": None if original == corrected else original,
            "error_category": category,
            "corrected": corrected,
            "explanation": explanation,
            "changed": original != corrected
        }

    def correct_text(self, text):
        return [self.correct_sentence(s) for s in self.split_sentences(text)]
