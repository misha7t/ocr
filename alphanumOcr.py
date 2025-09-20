import cv2
from PIL import Image
import numpy as np
import os

TEST = True

DATA_DIR = 'data/alphanum/'
TEST_DIR = 'test/'
TRAIN_DIR = 'train/'
DATASET = 'alphanum'
ASCII_DICT = {65: 'A', 66: 'B', 67: 'C', 68: 'D', 69: 'E', 
70: 'F', 71: 'G', 72: 'H', 73: 'I', 74: 'J', 75: 'K', 
76: 'L', 77: 'M', 78: 'N', 79: 'O', 80: 'P', 81: 'Q', 
82: 'R', 83: 'S', 84: 'T', 85: 'U', 86: 'V', 87: 'W', 
88: 'X', 89: 'Y', 90: 'Z'}

def split_sentence(image_path, output_dir="words"):
    """
    Splits a sentence into individual words images, resizes them, and saves them.

    Args:
        image_path (str): Path to the input sentence image.
        output_dir (str, optional): Directory to save the words images. Defaults to "words".
    """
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

def split_and_resize_letters(image_path, output_dir="letters", target_size=(28, 28)):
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
        cv2.imwrite(f"{output_dir}/letter_{i}.jpg", resized_letter)
    return i

def read_images(dir_path):
    """
    Reads and formats the image of a letter files from `dir_path` and puts in the images array.
    """
    images = []
    files = os.listdir(dir_path)
    for i in range(len(files)):
        image_path = os.path.join(dir_path, "letter_") + str(i) + ".jpg"
        print(image_path)
        if os.path.isfile(image_path):
            _, file_extension = os.path.splitext(image_path)
            if file_extension.lower() == ".jpg":
                pixel_array = jpg_to_28x28_array(image_path)
                flatten_array = flatten_list(pixel_array)
                if flatten_array is not None:
                    images.append(flatten_array)         
    return images

def flatten_list(l):
    """
    Returns single array out of double array `l`
    """
    return [pixel for sublist in l for pixel in sublist]

def jpg_to_28x28_array(image_path):
    """
    Converts a JPG image to a 28x28 pixel array.

    Args:
        image_path (str): The path to the JPG image.

    Returns:
        numpy.ndarray: A 28x28 numpy array representing the image, or None if an error occurs.
    """
    try:
        img = Image.open(image_path).convert('L')  # Open image and convert to grayscale
        img = img.resize((28, 28), Image.LANCZOS)  # Resize to 28x28 using LANCZOS filter
        img_array = np.array(img)  # Convert to numpy array
        return img_array

    except FileNotFoundError:
        print(f"Error: Image file not found at {image_path}")
        return None
    except Exception as e:
        print(f"An error occurred: {e}")
        return None

def write_image(image, path):
    """
    Writes the image file to `path` created from the array of pixels `image`.
    """
    img = Image.fromarray(np.array(image), 'L')
    img.save(path)

def traverse(n, minDir, maxDir, dirName, images, labels):
    """
    Reads `n` image files from the numerically named dirs between `minDir' and `maxDir` 
    and puts them all in the `images' array and the dirs names in the `labels` array.
    """        
    dirs = os.listdir(dirName)
    for d in dirs:
        dir_path = os.path.join(dirName, d)
        if os.path.isdir(dir_path):
            if minDir <= int(d) <= maxDir:
                files = os.listdir(dir_path)
                count = 0
                for f in files:
                    if count < n:
                        count = count + 1
                        image_path = os.path.join(dir_path, f)
                        if os.path.isfile(image_path):
                            pixel_array = jpg_to_28x28_array(image_path)
                            flatten_array = flatten_list(pixel_array)
                            if flatten_array is not None:
                                images.append(flatten_array)
                                labels.append(d)
    print(f'images size: {len(images)}, labels size: {len(labels)}')

def bytes_to_int(byte_data):
    """
    Converts bytes to int.
    """
    return int.from_bytes(byte_data, 'big')

def dist(x, y):
    """
    Returns the Euclidean distance between vectors `x` and `y`.
    """
    return sum(
        [
            (bytes_to_int(x_i) - bytes_to_int(y_i)) ** 2
            for x_i, y_i in zip(x, y)
        ]
    ) ** (0.5)

def get_training_distances_for_test_sample(X_train, test_sample):
    """
    Returns the array of distances between `test_sample` image and all images in `X_train`.
    """
    return [dist(train_sample, test_sample) for train_sample in X_train]

def get_most_frequent_element(l):
    """
    Returns the most often encontered element in the array `l`.
    """
    return max(l, key=l.count)

def knn(X_train, y_train, X_test, k=3):
    """
    Compares each image in `X_test` array to all images in `X_train` array,
    finds the best match out of `k` candidates, and returns array of best matches.

    Args:
        X-train - array of images to compare to, y_train - array of labels,
        X_test - array of images being compared, k - number of the candidates.

    Returns:
        y_pred - the array of labels best matched to each of the images in the X_test.
    """
    y_pred = []
    for test_sample_idx, test_sample in enumerate(X_test):
        print(test_sample_idx, end=' ', flush=True) # Print the index of the image in the X_test
        training_distances = get_training_distances_for_test_sample( # Get the array of distances from the image to X_train images
            X_train, test_sample 
        )
        sorted_distance_indices = [ # Create the array of X_train indexes sorted by the distance from the image
            pair[0]
            for pair in sorted(
                enumerate(training_distances),
                key=lambda x: x[1]
            )
        ]
        candidates = [ # From the array of labels y_train get the labels that correspond to k first elements in the sorted_distance_indices
            y_train[idx]
            for idx in sorted_distance_indices[:k]
        ]
        top_candidate = get_most_frequent_element(candidates) # Choose the best match from the k candidate labels
        y_pred.append(top_candidate) # Add the matched label to y_pred array to be returned
    print()
    return y_pred

def main():

    train_images = []
    train_labels = []
    k = 5
    n = 200
    print(f'k: {k}, n: {n}')

    traverse(n, 65, 90, DATA_DIR + TRAIN_DIR, train_images, train_labels)
    X_train = train_images
    y_train = [int(num_str) for num_str in train_labels]

    if TEST:
        test_images = []
        test_labels = []
        n_test_begin = 383
        n_test_end = 393
        print(f'n_test start: {n_test_begin}')
        print(f'n_test end: {n_test_end}')
        traverse(n, 65, 90, DATA_DIR + TEST_DIR, test_images, test_labels)
        X_test = test_images[n_test_begin:n_test_end]
        y_test = test_labels[n_test_begin:n_test_end]
        y_test = [int(num_str) for num_str in y_test]
        y_pred = knn(X_train, y_train, X_test, k)
        print(y_pred)
        accuracy = sum([
            int(y_pred_i == y_test_i)
            for y_pred_i, y_test_i
            in zip(y_pred, y_test)
        ]) / len(y_test)
        print(f'Accuracy: {accuracy * 100}%')
    else:
        split_sentence("test image.jpg")
        files = os.listdir("words")
        j = 0
        for i in range(len(files)):
            word_file = os.path.join("words", "word_") + str(i) + ".jpg"
            if os.path.isfile(word_file):
                dir_path = "words/word_" + str(i)
                if not os.path.exists(dir_path):
                    os.makedirs(dir_path)
                split_and_resize_letters(word_file, dir_path)
                j = i

        print(f'j: {j}')
        words_pred = []
        for i in range(j+1):
            word_dir = "words/word_" + str(i)
            X_test = read_images(word_dir)
            y_pred = knn(X_train, y_train, X_test, k)

            letters_pred = [
                ASCII_DICT[label]
                for label in y_pred
            ]
            print(f'Predicted letters: {letters_pred}')
            words_pred.append(letters_pred)

        for i in range(len(words_pred)):
            for j in range(len(words_pred[i])):
                print(f'{words_pred[i][j]}', end='', flush=True)
            print(f' ', end='', flush=True)

if __name__ == '__main__':
    main()