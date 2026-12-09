

import cv2
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image

# Select the device
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load the pretrained TrOCR model
MODEL_NAME = "microsoft/trocr-base-handwritten"

print("Loading TrOCR model...")

processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)

model.to(device)
model.eval()

print("TrOCR model loaded successfully!")


def recognize_handwriting(image_path):

    # Open the handwritten image
    image = Image.open(image_path).convert("RGB")

    # Convert image into model input
    pixel_values = processor(
        images=image,
        return_tensors="pt"
    ).pixel_values

    pixel_values = pixel_values.to(device)

    # Generate recognized text
    with torch.no_grad():
        generated_ids = model.generate(
    pixel_values,
    max_new_tokens=128
)

    # Convert generated tokens into readable text
    text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]

    return text


if __name__ == "__main__":

    image_path = "data/processed/page1_processed.jpg"

    # Read the processed page
    page = cv2.imread(image_path)

    if page is None:
        raise FileNotFoundError("Processed page not found!")

    print("Select ONE handwritten text line.")
    print("Drag your mouse around the line and press ENTER.")

    # Select a single line manually
    x, y, w, h = cv2.selectROI(
        "Select Handwritten Line",
        page,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    if w == 0 or h == 0:
        raise ValueError("No text line selected!")

    # Crop the selected line
    cropped_line = page[y:y+h, x:x+w]

    # Save the cropped line
    cv2.imwrite(
        "data/processed/line_test.jpg",
        cropped_line
    )

    # Recognize handwriting
    result = recognize_handwriting(
        "data/processed/line_test.jpg"
    )

    print("\nRecognized Text:")
    print(result)