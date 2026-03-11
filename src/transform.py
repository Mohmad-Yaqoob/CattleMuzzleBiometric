"""
transform.py — Stage 2: Feature Extraction & Augmentation
==========================================================
This stage handles two very different workflows depending on
which model we're training (set in params.yaml):

  For SVM and MLP (traditional/shallow models):
    - Extract HOG (Histogram of Oriented Gradients) features
    - HOG captures edge/shape info without the full pixel grid
    - Saves X_train, y_train, X_test, y_test as .npy files
    - Also saves a label encoder so we can decode predictions later

  For ResNet50 (transfer learning):
    - Apply random augmentations to training images
    - Augmentation = artificially expand the dataset
    - Test images are NOT augmented (only resized/normalized)
    - Saves augmented images to data/processed/

Why HOG for traditional models?
  Raw 128x128 pixels = 49,152 features per image. That's way too
  many for SVM/MLP to handle well. HOG reduces this to ~1764
  meaningful gradient features, which is much more manageable
  and actually works better for texture-based identification.

Output:
    data/processed/
        features/
            X_train.npy     ← HOG feature matrix (n_samples, n_features)
            y_train.npy     ← integer class labels
            X_test.npy
            y_test.npy
            label_encoder.pkl  ← maps integer → class name
        augmented/          ← only for resnet50
            train/
                Brindavan/
                    ...
            test/
                Brindavan/
                    ...
        transform_info.json ← summary of what was done
"""

import os
import sys
import json
import shutil
import pickle
import numpy as np
import yaml
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# scikit-image for HOG feature extraction
from skimage.feature import hog
from skimage import color

# scikit-learn for label encoding
from sklearn.preprocessing import LabelEncoder


def load_params():
    """Load all settings from params.yaml."""
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)
    return params["transform"], params["train"], params["prepare"]


def load_image_as_array(img_path, size):
    """
    Open an image and return it as a numpy array.
    Always converts to RGB so we never get grayscale or RGBA surprises.
    """
    img = Image.open(img_path).convert("RGB")
    img = img.resize((size, size), Image.LANCZOS)
    return np.array(img)


def extract_hog_features(img_array, orientations, pixels_per_cell, cells_per_block):
    """
    Extract HOG features from a single image array.

    HOG works by:
      1. Dividing the image into small cells
      2. Computing gradient orientations in each cell
      3. Normalizing across blocks of cells
    
    The result is a compact vector that describes the shape/texture
    of the image — much better than raw pixels for SVM/MLP.

    # Assisted by Claude
    """
    # convert to grayscale for HOG (color info less useful for shape)
    gray = color.rgb2gray(img_array)

    features = hog(
        gray,
        orientations=orientations,
        pixels_per_cell=(pixels_per_cell, pixels_per_cell),
        cells_per_block=(cells_per_block, cells_per_block),
        feature_vector=True   # flatten to 1D array
    )
    return features


def build_feature_dataset(split_dir, t_params, p_params, label_encoder=None, fit_encoder=False):
    """
    Walk through a split folder (train/ or test/), extract HOG features
    from every image, and return X (features) and y (labels) arrays.

    If fit_encoder=True, we fit the LabelEncoder on the class names.
    If fit_encoder=False, we use the already-fitted encoder (for test set).
    """
    X = []
    y_raw = []  # class name strings first

    split_path = Path(split_dir)
    class_dirs = sorted([d for d in split_path.iterdir() if d.is_dir()])

    print(f"\n  Extracting HOG features from {split_path.name}/")
    print(f"  Found {len(class_dirs)} classes")

    for class_dir in tqdm(class_dirs, desc=f"  {split_path.name}"):
        images = [f for f in class_dir.iterdir()
                  if f.suffix.lower() in [".jpg", ".jpeg", ".png"]]

        for img_path in images:
            try:
                img_array = load_image_as_array(
                    img_path,
                    p_params["image_size"]
                )
                features = extract_hog_features(
                    img_array,
                    orientations=t_params["hog_orientations"],
                    pixels_per_cell=t_params["hog_pixels_per_cell"],
                    cells_per_block=t_params["hog_cells_per_block"]
                )
                X.append(features)
                y_raw.append(class_dir.name)
            except Exception as e:
                print(f"\n  [warn] Could not process {img_path.name}: {e}")

    X = np.array(X)

    # encode string class names to integers
    if fit_encoder:
        label_encoder = LabelEncoder()
        label_encoder.fit(y_raw)

    y = label_encoder.transform(y_raw)

    print(f"  Feature matrix shape: {X.shape}")
    print(f"  Labels shape        : {y.shape}")
    print(f"  Feature vector size : {X.shape[1]} values per image")

    return X, y, label_encoder


def apply_augmentations(img_array, t_params, rng):
    """
    Apply random augmentations to a single image for the ResNet pipeline.
    
    We do this manually with PIL/numpy so we don't need torchvision
    at this stage — keeps the transform stage framework-independent.

    Augmentations applied:
      - Random horizontal flip
      - Random rotation (±rotation_degrees)
      - Brightness and contrast jitter

    # Assisted by Claude
    """
    img = Image.fromarray(img_array)

    # horizontal flip
    if t_params["horizontal_flip"] and rng.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    # random rotation
    if t_params["rotation_degrees"] > 0:
        angle = rng.uniform(
            -t_params["rotation_degrees"],
             t_params["rotation_degrees"]
        )
        img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=(128, 128, 128))

    # brightness jitter
    if t_params["brightness_jitter"] > 0:
        from PIL import ImageEnhance
        factor = 1.0 + rng.uniform(
            -t_params["brightness_jitter"],
             t_params["brightness_jitter"]
        )
        img = ImageEnhance.Brightness(img).enhance(factor)

    # contrast jitter
    if t_params["contrast_jitter"] > 0:
        from PIL import ImageEnhance
        factor = 1.0 + rng.uniform(
            -t_params["contrast_jitter"],
             t_params["contrast_jitter"]
        )
        img = ImageEnhance.Contrast(img).enhance(factor)

    return np.array(img)


def build_augmented_dataset(prepared_dir, augmented_dir, t_params, p_params, random_seed):
    """
    Copy the prepared dataset to processed/augmented/, applying
    augmentations to training images only. Test images are copied as-is.
    """
    rng = np.random.default_rng(random_seed)  # seeded for reproducibility

    for split in ["train", "test"]:
        src_split = Path(prepared_dir) / split
        dst_split = Path(augmented_dir) / split

        class_dirs = sorted([d for d in src_split.iterdir() if d.is_dir()])
        print(f"\n  Processing {split}/ ({len(class_dirs)} classes)")

        for class_dir in tqdm(class_dirs, desc=f"  {split}"):
            dst_class = dst_split / class_dir.name
            dst_class.mkdir(parents=True, exist_ok=True)

            images = [f for f in class_dir.iterdir()
                      if f.suffix.lower() in [".jpg", ".jpeg", ".png"]]

            for img_path in images:
                img_array = load_image_as_array(img_path, p_params["image_size"])

                # only augment training images
                if split == "train" and t_params["augment"]:
                    img_array = apply_augmentations(img_array, t_params, rng)

                # save as jpg
                dst_path = dst_class / (img_path.stem + ".jpg")
                Image.fromarray(img_array).save(dst_path, "JPEG", quality=95)


def main():
    t_params, train_params, p_params = load_params()
    model_type = train_params["model_type"]

    prepared_dir  = Path("data/prepared")
    processed_dir = Path("data/processed")

    # wipe previous processed data for clean re-run
    if processed_dir.exists():
        shutil.rmtree(processed_dir)
    processed_dir.mkdir(parents=True)

    print(f"\n{'='*55}")
    print(f"  STAGE 2: transform")
    print(f"{'='*55}")
    print(f"  Model type    : {model_type}")
    print(f"  Feature type  : {t_params['feature_type']}")
    print(f"  Augment       : {t_params['augment']}")
    print(f"{'='*55}")

    transform_info = {"model_type": model_type}

    # -------------------------------------------------------
    # Path A: SVM or MLP — extract HOG features into .npy files
    # -------------------------------------------------------
    if model_type in ["svm", "mlp"]:
        print("\n  → HOG feature extraction path (for SVM/MLP)")

        features_dir = processed_dir / "features"
        features_dir.mkdir()

        # extract train features and fit the label encoder
        X_train, y_train, label_encoder = build_feature_dataset(
            prepared_dir / "train",
            t_params, p_params,
            fit_encoder=True
        )

        # extract test features using the SAME label encoder
        X_test, y_test, _ = build_feature_dataset(
            prepared_dir / "test",
            t_params, p_params,
            label_encoder=label_encoder,
            fit_encoder=False
        )

        # save everything
        np.save(features_dir / "X_train.npy", X_train)
        np.save(features_dir / "y_train.npy", y_train)
        np.save(features_dir / "X_test.npy",  X_test)
        np.save(features_dir / "y_test.npy",  y_test)

        with open(features_dir / "label_encoder.pkl", "wb") as f:
            pickle.dump(label_encoder, f)

        # save class names for reference
        classes = list(label_encoder.classes_)
        with open(features_dir / "classes.json", "w") as f:
            json.dump(classes, f, indent=2)

        print(f"\n  Classes: {classes}")
        print(f"\n  Saved to: {features_dir}")

        transform_info.update({
            "feature_type": "hog",
            "n_train": len(X_train),
            "n_test": len(X_test),
            "feature_dim": X_train.shape[1],
            "n_classes": len(classes),
            "classes": classes
        })

    # -------------------------------------------------------
    # Path B: ResNet50 — augment images and save to folders
    # -------------------------------------------------------
    elif model_type == "resnet50":
        print("\n  → Image augmentation path (for ResNet50)")

        augmented_dir = processed_dir / "augmented"
        augmented_dir.mkdir()

        build_augmented_dataset(
            prepared_dir,
            augmented_dir,
            t_params, p_params,
            random_seed=p_params["random_seed"]
        )

        # count total images saved
        total_train = sum(
            len(list((augmented_dir / "train" / c).iterdir()))
            for c in os.listdir(augmented_dir / "train")
        )
        total_test = sum(
            len(list((augmented_dir / "test" / c).iterdir()))
            for c in os.listdir(augmented_dir / "test")
        )

        print(f"\n  Saved to: {augmented_dir}")

        transform_info.update({
            "augmented": t_params["augment"],
            "n_train": total_train,
            "n_test": total_test
        })

    else:
        print(f"  [ERROR] Unknown model_type: '{model_type}'")
        print("  Valid options: svm, mlp, resnet50")
        sys.exit(1)

    # save summary
    with open(processed_dir / "transform_info.json", "w") as f:
        json.dump(transform_info, f, indent=2)

    print(f"\n{'='*55}")
    print(f"  Transform complete!")
    print(f"  Info saved to: {processed_dir / 'transform_info.json'}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()