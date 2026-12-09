# Handwritten Answer Sheet Evaluation Pipeline

## Project Overview
This project evaluates handwritten student answers using OCR and semantic similarity.

## Technologies Used
- Python
- OpenCV
- TrOCR
- Sentence Transformers
- Scikit-learn
- Pandas

## Project Structure
- `data/input/` – Input answer-sheet images
- `data/processed/` – Preprocessed images and segmented lines
- `src/` – Python source code
- `output/` – OCR and evaluation results
- `answer_key.json` – Reference answers and maximum marks
- `approach_note.txt` – Methodology and limitations
- `requirements.txt` – Python dependencies

## How to Run

Open PowerShell in the project folder and execute:

1. `py src/preprocessing.py`
2. `py src/line_segmentation.py`
3. `py src/ocr_pipeline.py`
4. `py src/question_structuring.py`
5. `py src/answer_evaluation.py`

## Output
The pipeline generates:
- `output/ocr_results.json`
- `output/structured_answers.json`
- `output/evaluation_results.json`
- `output/evaluation_results.csv`

## Important Limitation
Question grouping currently uses predefined line ranges for the sample sheet. OCR output and marks require human verification, especially when handwriting is unclear.