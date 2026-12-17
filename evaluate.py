import language_tool_python
from app import generate_t5_correction, process_sentence, tool

TEST_DATASET = [
    ("She go to college every day.", "She goes to college every day.", True),
    ("He have completed the assignment.", "He has completed the assignment.", True),
    ("They was playing cricket.", "They were playing cricket.", True),
    ("Each student have submitted the report.", "Each student has submitted the report.", True),
    ("The results of the experiment is significant.", "The results of the experiment are significant.", True),
    ("Neither of the answers are correct.", "Neither of the answers is correct.", True),
    ("I am interested on NLP.", "I am interested in NLP.", True),
    ("She discussed about the research proposal.", "She discussed the research proposal.", True),
    ("He is good in mathematics.", "He is good at mathematics.", True),
    ("We arrived to the airport late.", "We arrived at the airport late.", True),
    ("He bought an university book.", "He bought a university book.", True),
    ("She is honest girl.", "She is an honest girl.", True),
    ("Sun rises in the east.", "The sun rises in the east.", True),
    ("I saw an European tourist yesterday.", "I saw a European tourist yesterday.", True),
    ("I have seen him yesterday.", "I saw him yesterday.", True),
    ("She is working here since 2020.", "She has been working here since 2020.", True),
    ("When I reached the station, the train left.", "When I reached the station, the train had left.", True),
    ("He didn't went to the office.", "He didn't go to the office.", True),
    ("One of my friend lives in Delhi.", "One of my friends lives in Delhi.", True),
    ("Everyone must bring their own laptop.", "Everyone must bring his or her own laptop.", True),
    ("There are many informations in this book.", "There is much information in this book.", True),
    ("She speaks very well English.", "She speaks English very well.", True),
    ("I don't know where is the library.", "I don't know where the library is.", True),
    ("The bank by the river had high interest rates.", "The bank by the river had high interest rates.", False),
    ("The students completed their assignments.", "The students completed their assignments.", False),
    ("Natural language processing enables machines to understand human text.", "Natural language processing enables machines to understand human text.", False),
    ("Although it was raining, we decided to walk.", "Although it was raining, we decided to walk.", False),
    ("She has been studying computer science for three years.", "She has been studying computer science for three years.", False),
    ("The algorithm achieved high accuracy on the benchmark dataset.", "The algorithm achieved high accuracy on the benchmark dataset.", False),
    ("Please submit your project report before Friday.", "Please submit your project report before Friday.", False),
    ("Data preprocessing is a crucial step in machine learning.", "Data preprocessing is a crucial step in machine learning.", False),
]


def evaluate_system(mode: str):
    tp = fp = fn = exact_matches = overcorrections = 0
    control_count = sum(1 for _, _, has_err in TEST_DATASET if not has_err)
    failures = []

    for orig, expected, has_err in TEST_DATASET:
        if mode == "languagetool":
            pred = language_tool_python.utils.correct(orig, tool.check(orig))
        elif mode == "raw_t5":
            pred = generate_t5_correction(orig)
        elif mode == "hybrid_guarded":
            pred = process_sentence(orig, use_overcorrection_guard=True)["corrected"]

        system_modified = (pred.strip() != orig.strip())
        if has_err and system_modified:
            tp += 1
        elif has_err and not system_modified:
            fn += 1
            failures.append(("Missed Error (FN)", orig, expected, pred))
        elif not has_err and system_modified:
            fp += 1
            overcorrections += 1
            failures.append(("Overcorrection (FP)", orig, expected, pred))

        if pred.strip().lower() == expected.strip().lower():
            exact_matches += 1
        elif has_err and system_modified:
            failures.append(("Incorrect/Different Correction", orig, expected, pred))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f05 = (1.25 * precision * recall) / (0.25 * precision + recall) if (precision + recall) else 0.0
    accuracy = exact_matches / len(TEST_DATASET)
    overcorr_rate = overcorrections / control_count if control_count else 0.0

    return {
        "Precision": round(precision, 3),
        "Recall": round(recall, 3),
        "F0.5": round(f05, 3),
        "Exact_Match": round(accuracy, 3),
        "Overcorrection_Rate": round(overcorr_rate, 3),
    }, failures


if __name__ == "__main__":
    print("=== Comparative Evaluation on 31 Test Sentences ===")
    print(f"{'Approach':<16} {'Precision':>10} {'Recall':>8} {'F0.5':>8} {'ExactMatch':>12} {'Overcorr':>10}")
    print("-" * 70)

    hybrid_failures = []
    for approach in ["languagetool", "raw_t5", "hybrid_guarded"]:
        metrics, fails = evaluate_system(approach)
        print(
            f"{approach:<16} {metrics['Precision']:>10.3f} {metrics['Recall']:>8.3f} "
            f"{metrics['F0.5']:>8.3f} {metrics['Exact_Match']:>12.3f} {metrics['Overcorrection_Rate']:>10.3f}"
        )
        if approach == "hybrid_guarded":
            hybrid_failures = fails

    print("\n=== Context-Dependent Correction Demo ===")
    ctx_demo = process_sentence("I have seen him yesterday.", use_overcorrection_guard=True)
    print(f"Original:    {ctx_demo['original']}")
    print(f"Corrected:   {ctx_demo['corrected']}")
    print(f"Category:    {ctx_demo['error_category']}")
    print(f"Explanation: {ctx_demo['explanation']}")

    print("\n=== Hybrid Guarded Failure Cases (for Error Analysis) ===")
    for kind, orig, exp, pred in hybrid_failures[:6]:
        print(f"- [{kind}]")
        print(f"    Original:  {orig}")
        print(f"    Expected:  {exp}")
        print(f"    Predicted: {pred}")
