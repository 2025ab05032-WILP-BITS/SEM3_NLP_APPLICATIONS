"""Evaluate the local engine against the 30 labelled examples in data/test_sentences.csv."""
import csv
from pathlib import Path
from correction_engine import GrammarCorrectionEngine

def safe_div(a, b):
    return a / b if b else 0.0

engine = GrammarCorrectionEngine()
rows = list(csv.DictReader(open(Path("data/test_sentences.csv"), newline="", encoding="utf-8")))
tp = fp = fn = tn = 0
exact = 0
overcorrections = 0
print("Engine:", engine.engine_name)
print("-" * 100)
for row in rows:
    result = engine.correct_text(row["input"])[0]
    changed = result["changed"]
    should_change = row["should_change"] == "1"
    if should_change and changed: tp += 1
    elif should_change and not changed: fn += 1
    elif not should_change and changed:
        fp += 1
        overcorrections += 1
    else: tn += 1
    if result["corrected"].strip() == row["expected"].strip(): exact += 1
    print(f'{row["id"]:>2}. {row["input"]} -> {result["corrected"]}')
precision = safe_div(tp, tp + fp)
recall = safe_div(tp, tp + fn)
f05 = safe_div(1.25 * precision * recall, 0.25 * precision + recall)
accuracy = safe_div(exact, len(rows))
over_rate = safe_div(overcorrections, sum(r["should_change"] == "0" for r in rows))
print("\nDetection metrics (sentence-level proxy)")
print(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}")
print(f"Precision: {precision:.3f}")
print(f"Recall:    {recall:.3f}")
print(f"F0.5:      {f05:.3f}")
print(f"Exact-match correction accuracy: {accuracy:.3f}")
print(f"Overcorrection rate on correct controls: {over_rate:.3f}")
print("\nNote: These are results on this small illustrative set, not a benchmark claim.")
