
import json
import os
import re

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

input_file = os.path.join(BASE_DIR, "output", "ocr_results.json")
output_file = os.path.join(BASE_DIR, "output", "structured_answers.json")

# Read OCR results
with open(input_file, "r", encoding="utf-8") as file:
    ocr_data = json.load(file)

# Assign OCR lines to questions using the observed line ranges
structured_answers = {
    "Q1": [],
    "Q2": [],
    "Q3": []
}

for item in ocr_data:
    line_name = item.get("line", "")
    extracted_text = item.get("extracted_text", "").strip()

    # Get the number from filenames such as line_12.jpg
    match = re.search(r"line_(\d+)", line_name)

    if not match or not extracted_text:
        continue

    line_number = int(match.group(1))

    if 1 <= line_number <= 13:
        structured_answers["Q1"].append(extracted_text)

    elif 14 <= line_number <= 28:
        structured_answers["Q2"].append(extracted_text)

    elif 29 <= line_number <= 47:
        structured_answers["Q3"].append(extracted_text)

# Join the lines into complete answers
for question in structured_answers:
    structured_answers[question] = " ".join(
        structured_answers[question]
    )

# Save output
with open(output_file, "w", encoding="utf-8") as file:
    json.dump(
        structured_answers,
        file,
        indent=4,
        ensure_ascii=False
    )

print("Question-wise structuring completed!")
print(json.dumps(structured_answers, indent=4))
print("\nSaved to:", output_file)
