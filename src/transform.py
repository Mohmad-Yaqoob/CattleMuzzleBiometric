# Assisted by ChatGPT
import os
import shutil
import yaml
import numpy as np
from skimage.feature import hog
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.transform import resize

SRC = "data/processed_v1"
DST = "features"

with open("params.yaml") as f:
    params = yaml.safe_load(f)

FEATURE_METHOD = params["features"]["method"]
ORIENTATIONS = params["features"]["orientations"]
PIXELS_PER_CELL = params["features"]["pixels_per_cell"]
CELLS_PER_BLOCK = params["features"]["cells_per_block"]
IMAGE_SIZE = params["image_size"]


def extract_hog(img_path):
    img = imread(img_path)

    # Handle grayscale or RGBA images
    if img.ndim == 2:
        pass  # already grayscale
    else:
        img = rgb2gray(img)

    # Ensure consistent size
    img = resize(img, (IMAGE_SIZE, IMAGE_SIZE), anti_aliasing=True)

    features = hog(
        img,
        orientations=ORIENTATIONS,
        pixels_per_cell=(PIXELS_PER_CELL, PIXELS_PER_CELL),
        cells_per_block=(CELLS_PER_BLOCK, CELLS_PER_BLOCK),
        feature_vector=True
    )

    return features


def main():

    if os.path.exists(DST):
        shutil.rmtree(DST)

    os.makedirs(DST)

    X_train, y_train = [], []
    X_test, y_test = [], []

    # Extract features for train split
    train_dir = os.path.join(SRC, "train")
    for label in sorted(os.listdir(train_dir)):
        label_path = os.path.join(train_dir, label)
        if not os.path.isdir(label_path):
            continue
        for img_name in os.listdir(label_path):
            img_path = os.path.join(label_path, img_name)
            try:
                feat = extract_hog(img_path)
                X_train.append(feat)
                y_train.append(label)
            except Exception as e:
                print(f"Skipping {img_path}: {e}")

    # Extract features for test split (needed by evaluate.py for classical models)
    test_dir = os.path.join(SRC, "test")
    for label in sorted(os.listdir(test_dir)):
        label_path = os.path.join(test_dir, label)
        if not os.path.isdir(label_path):
            continue
        for img_name in os.listdir(label_path):
            img_path = os.path.join(label_path, img_name)
            try:
                feat = extract_hog(img_path)
                X_test.append(feat)
                y_test.append(label)
            except Exception as e:
                print(f"Skipping {img_path}: {e}")

    np.save(os.path.join(DST, "X_train.npy"), np.array(X_train))
    np.save(os.path.join(DST, "y_train.npy"), np.array(y_train))
    np.save(os.path.join(DST, "X_test.npy"), np.array(X_test))
    np.save(os.path.join(DST, "y_test.npy"), np.array(y_test))

    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")


if __name__ == "__main__":
    main()
