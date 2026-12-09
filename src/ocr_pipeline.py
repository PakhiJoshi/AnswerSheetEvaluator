
import os
import json

from handwriting_ocr import recognize_handwriting


def recognize_all_lines():

    input_folder = "data/processed/lines"

    results = []

    files = sorted(
        [f for f in os.listdir(input_folder) if f.endswith(".jpg")],
        key=lambda name: int(
            name.replace("line_", "").replace(".jpg", "")
        )
    )

    for filename in files:

        image_path = os.path.join(input_folder, filename)

        print("Recognizing:", filename)

        try:
            text = recognize_handwriting(image_path)

            results.append({
                "line": filename,
                "extracted_text": text
            })

        except Exception as error:
            results.append({
                "line": filename,
                "extracted_text": "",
                "error": str(error)
            })

    os.makedirs("output", exist_ok=True)

    with open("output/ocr_results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print("\nOCR completed!")
    print("Total lines processed:", len(results))
    print("Saved to output/ocr_results.json")


if __name__ == "__main__":
    recognize_all_lines()
