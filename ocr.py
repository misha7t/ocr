import cv2
import numpy as np
import os


def split_sentence(image_path, output_dir="words"):
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        _, thresh = cv2.threshold(img, 220, 255, cv2.THRESH_BINARY_INV)
        kernel = np.ones((2, 2), np.uint8)
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[0])

        word_images = []
        for i, contour in enumerate(contours):
            x, y, w, h = cv2.boundingRect(contour)
            word_img = img[y:y+h, x:x+w]
            word_images.append(word_img)
            cv2.imwrite(f"{output_dir}/word_{i}.jpg", word_img)

        return word_images


def split_and_resize_letters(image_path, count, output_dir="letters", target_size=(28, 28)):
    """
    Splits a word image into individual letter images, resizes them, and saves them.

    Args:
        image_path (str): Path to the input word image.
        output_dir (str, optional): Directory to save the letter images. Defaults to "letters".
        target_size (tuple, optional): Target size for resizing (width, height). Defaults to (28, 28).
    """

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found at {image_path}")

    # Threshold to get a binary image
    _, thresh = cv2.threshold(img, 180, 255, cv2.THRESH_BINARY_INV)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Sort contours from left to right
    contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[0])

    for i, contour in enumerate(contours):
        # Get bounding box
        x, y, w, h = cv2.boundingRect(contour)

        # Extract letter
        letter_img = img[y:y+h, x:x+w]

        #padding image
        padded_img = cv2.copyMakeBorder(letter_img, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=(255, 255, 255))

        # Resize letter to target size
        resized_letter = cv2.resize(padded_img, target_size, interpolation=cv2.INTER_AREA)

        # Save the letter image
        cv2.imwrite(f"{output_dir}/letter_{i+count}.jpg", resized_letter)
    return i


def main():
    # You can call other functions or perform operations here
    split_sentence("test image.jpg")

    j = -1
    files = os.listdir("words")
    for f in files:
        if os.path.isfile(os.path.join("words", f)):
            i = split_and_resize_letters("words/" + f, j+1)
            j = j + i + 1

if __name__ == "__main__":
    main()

# Example usage
# split_and_resize_letters("word_image.png")