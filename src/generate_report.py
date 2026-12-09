
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
input_file = os.path.join(BASE_DIR, "output", "evaluation_results.json")
report_file = os.path.join(BASE_DIR, "output", "evaluation_report.txt")

with open(input_file, "r", encoding="utf-8") as f:
    results = json.load(f)

total_marks = sum(item["marks_awarded"] for item in results)
maximum_marks = sum(item["maximum_marks"] for item in results)

with open(report_file, "w", encoding="utf-8") as f:
    f.write("HANDWRITTEN ANSWER EVALUATION REPORT\n")
    f.write("=" * 45 + "\n\n")

    for item in results:
        f.write(f"Question: {item['question']}\n")
        f.write(f"Extracted Answer: {item['extracted_answer']}\n")
        f.write(
            f"Marks: {item['marks_awarded']} / "
            f"{item['maximum_marks']}\n"
        )
        f.write(f"Confidence: {item['confidence']}\n")
        f.write(f"Reason: {item['reason']}\n")
        f.write(
            f"Human Review Required: "
            f"{item['human_review_required']}\n"
        )

        f.write("\nRubric Breakdown:\n")
        for criterion in item["rubric_details"]:
            f.write(
                f"- {criterion['criterion']}: "
                f"{criterion['marks_awarded']} / "
                f"{criterion['maximum_marks']}\n"
            )

        f.write("\n" + "-" * 45 + "\n\n")

    f.write(f"Total Marks: {total_marks} / {maximum_marks}\n")
    f.write(
        f"Answers Requiring Review: "
        f"{sum(item['human_review_required'] for item in results)}\n"
    )

print("Evaluation report generated:", report_file)
