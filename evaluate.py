import csv
import os
from collections import defaultdict
from typing import List, Dict, Any
from app import process_sentence

TEST_SET: List[Dict[str, str]] = [
    {"input": "She go to college every day.", "expected": "She goes to college every day.", "category": "Subject-verb agreement"},
    {"input": "He have completed the assignment.", "expected": "He has completed the assignment.", "category": "Subject-verb agreement"},
    {"input": "They was playing cricket.", "expected": "They were playing cricket.", "category": "Subject-verb agreement"},
    {"input": "Each student have submitted the report.", "expected": "Each student has submitted the report.", "category": "Subject-verb agreement"},
    {"input": "The results of the experiment is significant.", "expected": "The results of the experiment are significant.", "category": "Subject-verb agreement"},
    {"input": "The list of items are on the desk.", "expected": "The list of items is on the desk.", "category": "Subject-verb agreement"},
    {"input": "I have seen him yesterday.", "expected": "I saw him yesterday.", "category": "Verb tense and aspect"},
    {"input": "She go to the market last night.", "expected": "She went to the market last night.", "category": "Verb tense and aspect"},
    {"input": "By next year, I finish my degree.", "expected": "By next year, I will have finished my degree.", "category": "Verb tense and aspect"},
    {"input": "When I arrived, they already leave.", "expected": "When I arrived, they had already left.", "category": "Verb tense and aspect"},
    {"input": "He is knowing the answer since morning.", "expected": "He has known the answer since morning.", "category": "Verb tense and aspect"},
    {"input": "He bought an university book.", "expected": "He bought a university book.", "category": "Article and determiner errors"},
    {"input": "She is a honest person.", "expected": "She is an honest person.", "category": "Article and determiner errors"},
    {"input": "I saw elephant at the zoo.", "expected": "I saw an elephant at the zoo.", "category": "Article and determiner errors"},
    {"input": "Sun rises in the east.", "expected": "The sun rises in the east.", "category": "Article and determiner errors"},
    {"input": "I am interested on NLP.", "expected": "I am interested in NLP.", "category": "Preposition errors"},
    {"input": "She discussed about the research proposal.", "expected": "She discussed the research proposal.", "category": "Preposition errors"},
    {"input": "We are good in mathematics.", "expected": "We are good at mathematics.", "category": "Preposition errors"},
    {"input": "He depends in his parents.", "expected": "He depends on his parents.", "category": "Preposition errors"},
    {"input": "Everyone should bring their own book.", "expected": "Everyone should bring his or her own book.", "category": "Pronoun agreement"},
    {"input": "The team celebrated their victory yesterday.", "expected": "The team celebrated its victory yesterday.", "category": "Pronoun agreement"},
    {"input": "Yesterday went I to the library.", "expected": "Yesterday I went to the library.", "category": "Incorrect word order"},
    {"input": "Always she arrives on time.", "expected": "She always arrives on time.", "category": "Incorrect word order"},
    {"input": "There are many book on the table.", "expected": "There are many books on the table.", "category": "Singular and plural noun errors"},
    {"input": "She gave me several advices.", "expected": "She gave me several pieces of advice.", "category": "Singular and plural noun errors"},
    {"input": "The students completed their assignments.", "expected": "The students completed their assignments.", "category": "Control (Correct)"},
    {"input": "She plays the piano every evening.", "expected": "She plays the piano every evening.", "category": "Control (Correct)"},
    {"input": "The experiment produced accurate results.", "expected": "The experiment produced accurate results.", "category": "Control (Correct)"},
    {"input": "We visited the museum during our vacation.", "expected": "We visited the museum during our vacation.", "category": "Control (Correct)"},
    {"input": "Neither the teacher nor the students were late.", "expected": "Neither the teacher nor the students were late.", "category": "Control (Correct)"},
    {"input": "He wrote a comprehensive report on climate change.", "expected": "He wrote a comprehensive report on climate change.", "category": "Control (Correct)"},
    {"input": "Had I known about the meeting, I would have attended.", "expected": "Had I known about the meeting, I would have attended.", "category": "Control (Correct)"},
]


def load_jfleg_subset(csv_path: str = "jfleg_dev.csv", max_rows: int = 20) -> List[Dict[str, str]]:
    if not os.path.exists(csv_path):
        return []
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, r in enumerate(reader):
            if i >= max_rows:
                break
            src = (r.get("sentence") or "").strip()
            exp = (r.get("correction_0") or r.get("correction") or "").strip()
            if src and exp:
                rows.append({"input": src, "expected": exp, "category": "JFLEG"})
    return rows


def compute_metrics(dataset: List[Dict[str, str]], mode: str, use_guard: bool) -> Dict[str, Any]:
    tp = fp = fn = tn = 0
    exact_matches = 0
    overcorrections = 0
    total_controls = 0
    predictions = []

    for item in dataset:
        orig = item["input"].strip()
        exp = item["expected"].strip()
        is_control = (orig == exp)

        out = process_sentence(orig, use_overcorrection_guard=use_guard, mode=mode)
        pred = out["corrected"].strip()
        changed = (pred != orig)

        if pred == exp:
            exact_matches += 1

        if is_control:
            total_controls += 1
            if changed:
                fp += 1
                overcorrections += 1
            else:
                tn += 1
        else:
            if pred == exp:
                tp += 1
            elif changed and pred != exp:
                fp += 1
                fn += 1
            else:
                fn += 1

        predictions.append({
            "input": orig,
            "expected": exp,
            "predicted": pred,
            "category": item["category"],
            "is_control": is_control,
            "changed": changed,
            "exact_match": pred == exp,
            "detected_category": out["error_category"],
            "explanation": out["explanation"],
        })

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    beta_sq = 0.5 ** 2
    f05 = ((1 + beta_sq) * precision * recall) / (beta_sq * precision + recall) if (precision + recall) > 0 else 0.0
    exact_match_acc = exact_matches / len(dataset) if dataset else 0.0
    overcorrection_rate = overcorrections / total_controls if total_controls > 0 else 0.0

    return {
        "mode": f"{mode} (guard={'ON' if use_guard else 'OFF'})",
        "precision": precision,
        "recall": recall,
        "f05": f05,
        "exact_match": exact_match_acc,
        "overcorrection_rate": overcorrection_rate,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "predictions": predictions,
    }


def print_category_breakdown(predictions: List[Dict[str, Any]]) -> None:
    stats = defaultdict(lambda: {"total": 0, "em": 0})
    for p in predictions:
        cat = p["category"]
        stats[cat]["total"] += 1
        if p["exact_match"]:
            stats[cat]["em"] += 1
    print("\n=== PER-CATEGORY EXACT MATCH BREAKDOWN (Hybrid + Guard) ===")
    header = f"{'Category':<32} {'Matched':>8} {'Total':>6} {'Accuracy':>10}"
    print(header)
    print("-" * len(header))
    for cat, s in sorted(stats.items()):
        acc = s["em"] / s["total"] if s["total"] else 0.0
        print(f"{cat:<32} {s['em']:>8} {s['total']:>6} {acc:>9.1%}")


def categorize_failures(predictions: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    missed, wrong_or_meaning_changing, unnecessary = [], [], []
    for p in predictions:
        if p["exact_match"]:
            continue
        if p["is_control"] and p["changed"]:
            unnecessary.append(p)
        elif (not p["is_control"]) and (not p["changed"]):
            missed.append(p)
        elif (not p["is_control"]) and p["changed"] and (not p["exact_match"]):
            wrong_or_meaning_changing.append(p)
    return {
        "missed_error": missed,
        "incorrect_or_meaning_changing": wrong_or_meaning_changing,
        "unnecessary_correction": unnecessary,
    }


def main():
    dataset = list(TEST_SET)
    jfleg_subset = load_jfleg_subset("jfleg_dev.csv", max_rows=20)
    if jfleg_subset:
        print(f"Loaded {len(jfleg_subset)} JFLEG rows from jfleg_dev.csv.")
        dataset.extend(jfleg_subset)
    else:
        print("jfleg_dev.csv not found; running on built-in 32-sentence test set.")

    configs = [("lt_only", False), ("t5_only", False), ("hybrid", True)]
    print("\n=== COMPARATIVE EVALUATION RESULTS ===")
    header = f"{'Configuration':<28} {'Prec':>7} {'Rec':>7} {'F0.5':>7} {'EM':>7} {'Overcorr':>9}"
    print(header)
    print("-" * len(header))

    hybrid_result = None
    for mode, guard in configs:
        res = compute_metrics(dataset, mode=mode, use_guard=guard)
        print(
            f"{res['mode']:<28} "
            f"{res['precision']:>7.3f} "
            f"{res['recall']:>7.3f} "
            f"{res['f05']:>7.3f} "
            f"{res['exact_match']:>7.3f} "
            f"{res['overcorrection_rate']:>8.1%}"
        )
        if mode == "hybrid" and guard:
            hybrid_result = res

    print_category_breakdown(hybrid_result["predictions"])

    print("\n=== TASK 4C: FAILURE-CASE ANALYSIS (Hybrid + Guard) ===")
    failures = categorize_failures(hybrid_result["predictions"])
    for ftype, items in failures.items():
        print(f"\n[{ftype.upper()}] ({len(items)} found)")
        for ex in items[:3]:
            print(f"  Input:     {ex['input']}")
            print(f"  Expected:  {ex['expected']}")
            print(f"  Predicted: {ex['predicted']}")
            print(f"  Category:  {ex['category']} -> {ex['detected_category']}")

    out_csv = "evaluation_results.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(hybrid_result["predictions"][0].keys()))
        writer.writeheader()
        writer.writerows(hybrid_result["predictions"])
    print(f"\nSaved detailed predictions to {out_csv}")


if __name__ == "__main__":
    main()
