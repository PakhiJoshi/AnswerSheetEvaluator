
import json
import os
import csv

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

answers_file = os.path.join(BASE_DIR, "output", "structured_answers.json")
key_file = os.path.join(BASE_DIR, "answer_key.json")
json_output = os.path.join(BASE_DIR, "output", "evaluation_results.json")
csv_output = os.path.join(BASE_DIR, "output", "evaluation_results.csv")
review_output = os.path.join(BASE_DIR, "output", "human_review_queue.json")

with open(answers_file, "r", encoding="utf-8") as f:
    student_answers = json.load(f)

with open(key_file, "r", encoding="utf-8") as f:
    answer_key = json.load(f)

print("Loading semantic similarity model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("Model loaded successfully!")

suspicious_words = [
    "governors", "flour", "change", "amperature",
    "ohris", "republican", "physicians", "album",
    "nethere", "pomey"
]

results = []

for question, key_data in answer_key.items():

    student_text = student_answers.get(question, "").strip()
    correct_text = key_data["answer"]
    max_marks = key_data["max_marks"]

    answer_lower = student_text.lower()

    # Overall semantic similarity
    if student_text:
        embeddings = model.encode([student_text, correct_text])
        similarity = cosine_similarity(
            [embeddings[0]], [embeddings[1]]
        )[0][0]
        similarity = max(0.0, min(1.0, float(similarity)))
    else:
        similarity = 0.0

    # Rubric-based scoring
    rubric_score = 0.0
    rubric_details = []

    for criterion in key_data["criteria"]:

        concept = criterion["concept"]
        criterion_marks = criterion["marks"]

        embeddings = model.encode([student_text, concept])
        criterion_similarity = cosine_similarity(
            [embeddings[0]], [embeddings[1]]
        )[0][0]

        criterion_similarity = max(
            0.0, min(1.0, float(criterion_similarity))
        )

        # Conservative threshold for awarding criterion marks
        if criterion_similarity >= 0.65:
            awarded = criterion_marks
        elif criterion_similarity >= 0.45:
            awarded = criterion_marks * 0.5
        else:
            awarded = 0.0

        rubric_score += awarded

        rubric_details.append({
            "criterion": concept,
            "similarity": round(float(criterion_similarity), 3),
            "maximum_marks": criterion_marks,
            "marks_awarded": round(awarded, 2)
        })

    rubric_score = min(rubric_score, max_marks)
    marks = round(rubric_score, 2)

    # OCR warning check
    ocr_error_detected = any(
        word in answer_lower for word in suspicious_words
    )

    # Confidence assessment
    if ocr_error_detected:
        confidence = "Low"
        reason = "Possible OCR errors detected. Human verification required."
    elif similarity >= 0.75:
        confidence = "High"
        reason = "Strong semantic similarity and no known OCR warning."
    elif similarity >= 0.50:
        confidence = "Medium"
        reason = "Partial semantic similarity; verify answer."
    else:
        confidence = "Low"
        reason = "Weak semantic similarity. Human verification required."

    human_review_required = confidence == "Low"

    results.append({
        "question": question,
        "extracted_answer": student_text,
        "model_answer": correct_text,
        "semantic_similarity": round(similarity, 3),
        "rubric_details": rubric_details,
        "marks_awarded": marks,
        "maximum_marks": max_marks,
        "confidence": confidence,
        "reason": reason,
        "human_review_required": human_review_required
    })

# Save JSON results
with open(json_output, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

# Save CSV results
csv_rows = []

for result in results:
    csv_rows.append({
        "question": result["question"],
        "extracted_answer": result["extracted_answer"],
        "marks_awarded": result["marks_awarded"],
        "maximum_marks": result["maximum_marks"],
        "semantic_similarity": result["semantic_similarity"],
        "confidence": result["confidence"],
        "reason": result["reason"],
        "human_review_required": result["human_review_required"]
    })

with open(csv_output, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
    writer.writeheader()
    writer.writerows(csv_rows)

# Save answers requiring human review
review_queue = [
    result for result in results
    if result["human_review_required"]
]

with open(review_output, "w", encoding="utf-8") as f:
    json.dump(review_queue, f, indent=4, ensure_ascii=False)

print("\nEvaluation completed!")

for result in results:
    print(
        result["question"],
        "| Marks:", result["marks_awarded"],
        "/", result["maximum_marks"],
        "| Confidence:", result["confidence"],
        "| Human review:", result["human_review_required"]
    )

print("\nJSON saved:", json_output)
print("CSV saved:", csv_output)
print("Human review queue saved:", review_output)
