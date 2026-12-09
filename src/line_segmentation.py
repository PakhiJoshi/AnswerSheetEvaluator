
import cv2
import os

def segment_lines(image_path):

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError("Image not found!")

    # Convert text to white and background to black
    _, binary = cv2.threshold(
        image, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Connect letters horizontally without joining separate lines
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (45, 2)
    )

    connected = cv2.dilate(binary, kernel, iterations=1)

    # Find connected text regions
    contours, _ = cv2.findContours(
        connected,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    line_boxes = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        # Filter tiny regions and noise
        if w > 100 and h > 15:
            line_boxes.append((x, y, w, h))

    # Sort detected regions from top to bottom
    line_boxes.sort(key=lambda box: box[1])

    output_dir = "data/processed/lines"

    os.makedirs(output_dir, exist_ok=True)

    # Remove old cropped images
    for file in os.listdir(output_dir):
        if file.endswith(".jpg"):
            os.remove(os.path.join(output_dir, file))

    for index, (x, y, w, h) in enumerate(line_boxes):

        padding = 8

        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)

        cropped_line = image[y1:y2, x1:x2]

        output_path = os.path.join(
            output_dir,
            f"line_{index+1}.jpg"
        )

        cv2.imwrite(output_path, cropped_line)

        print("Saved:", output_path)

    print("\nTotal detected regions:", len(line_boxes))


if __name__ == "__main__":
    segment_lines("data/processed/page1_processed.jpg")
