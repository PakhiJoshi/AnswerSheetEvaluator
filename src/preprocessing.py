
print("Python file is executing!")

import cv2
import os

def preprocess_image(image_path, output_path):

    # Step 1: Read the input image
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError("Image not found!")

    # Step 2: Resize the image
    image = cv2.resize(
        image,
        None,
        fx=1.5,
        fy=1.5,
        interpolation=cv2.INTER_CUBIC
    )

    # Step 3: Convert image into grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Step 4: Remove noise
    denoised = cv2.fastNlMeansDenoising(
        gray,
        None,
        10,
        7,
        21
    )

    # Step 5: Improve image contrast using CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(denoised)

    # Step 6: Save the processed image
    cv2.imwrite(output_path, enhanced)

    print("Image preprocessing completed!")
    print("Saved at:", output_path)


if __name__ == "__main__":

    input_path = "data/input/page1.jpg"
    output_path = "data/processed/page1_processed.jpg"

    os.makedirs("data/processed", exist_ok=True)

    preprocess_image(input_path, output_path)
