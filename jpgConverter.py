from PIL import Image
import numpy as np
import os

DEBUG = True

if DEBUG:
    def read_images(dir_path):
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
                        #print(i)           
        return images

DATA_DIR = 'data/alphanum/'
TEST_DIR = 'test/'
TRAIN_DIR = 'train/'
DATASET = 'alphanum'
MY_DICT = {65: 'A', 66: 'B', 67: 'C', 68: 'D', 69: 'E', 
70: 'F', 71: 'G', 72: 'H', 73: 'I', 74: 'J', 75: 'K', 
76: 'L', 77: 'M', 78: 'N', 79: 'O', 80: 'P', 81: 'Q', 
82: 'R', 83: 'S', 84: 'T', 85: 'U', 86: 'V', 87: 'W', 
88: 'X', 89: 'Y', 90: 'Z'}

def flatten_list(l):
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
        img = Image.fromarray(np.array(image), 'L')
        img.save(path)

def traverse(minDir, maxDir, dirName, images, labels):
    dirs = os.listdir(dirName)
    for d in dirs:
        dir_path = os.path.join(dirName, d)
        if os.path.isdir(dir_path):
            if minDir <= int(d) <= maxDir:
                files = os.listdir(dir_path)
                for f in files:
                    image_path = os.path.join(dir_path, f)
                    if os.path.isfile(image_path):
                        pixel_array = jpg_to_28x28_array(image_path)
                        flatten_array = flatten_list(pixel_array)
                        if flatten_array is not None:
                            images.append(flatten_array)
                            labels.append(d)

def bytes_to_int(byte_data):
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
    return [dist(train_sample, test_sample) for train_sample in X_train]

def get_most_frequent_element(l):
    return max(l, key=l.count)

def knn(X_train, y_train, X_test, k=3):
    y_pred = []
    for test_sample_idx, test_sample in enumerate(X_test):
        print(test_sample_idx, end=' ', flush=True)
        training_distances = get_training_distances_for_test_sample(
            X_train, test_sample
        )
        sorted_distance_indices = [
            pair[0]
            for pair in sorted(
                enumerate(training_distances),
                key=lambda x: x[1]
            )
        ]
        candidates = [
            y_train[idx]
            for idx in sorted_distance_indices[:k]
        ]
        top_candidate = get_most_frequent_element(candidates)
        y_pred.append(top_candidate)
    print()
    return y_pred

def main():

    train_images = []
    train_labels = []
    test_images = []
    test_labels = []
    traverse(65, 90, DATA_DIR + TRAIN_DIR, train_images, train_labels)
    traverse(65, 90, DATA_DIR + TEST_DIR, test_images, test_labels)
    #print(len(test_images))
    #print(len(test_labels))
    n_test_begin = 383
    n_test_end = 393
    k = 5
    print(f'n_test start: {n_test_begin}')
    print(f'n_test end: {n_test_end}')
    print(f'k: {k}')
    X_train = train_images
    y_train = [int(num_str) for num_str in train_labels]
    X_test = test_images[n_test_begin:n_test_end]
    y_test = test_labels[n_test_begin:n_test_end]
    y_test = [int(num_str) for num_str in y_test]

    if DEBUG:
        X_test = read_images('letters/')
        # Write some images out just so we can see them visually.
        #for idx, test_sample in enumerate(X_my_test):
        #write_image(test_sample, f'{TEST_DIR}{idx}.png')
        # Load in the `our_test.png` we drew ourselves!
        # y_test = [5]

    y_pred = knn(X_train, y_train, X_test, k)

    accuracy = sum([
        int(y_pred_i == y_test_i)
        for y_pred_i, y_test_i
        in zip(y_pred, y_test)
    ]) / len(y_test)

    if DATASET == 'alphanum':
        letters_pred = [
            MY_DICT[label]
            for label in y_pred
        ]
        print(f'Predicted letters: {letters_pred}')
    else:
        print(f'Predicted labels: {y_pred}')

    print(f'Accuracy: {accuracy * 100}%')
    
    #image_path = "data/alphanum/test/65/1.jpg"  # Replace with the actual path to your image
    #pixel_array = jpg_to_28x28_array(image_path)
    #flatten_array = flatten_list(pixel_array)
    #if flatten_array is not None:
        #print("Image converted to 28x28 pixel array successfully.")
        #print("Size of array:")
        #print(len(flatten_array))
        #write_image(pixel_array, f'test/1.jpg')

if __name__ == '__main__':
    main()