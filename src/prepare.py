"""
prepare.py — Stage 1: Data Preparation
=======================================
This script does three things:
  1. Scans data/raw/ and filters out any class with fewer than
     `min_images_per_class` images (as required by the assignment)
  2. Resizes every image to a fixed square size (default 128x128)
  3. Splits the data into 90% train+val and 10% test sets

The split is STRATIFIED — meaning each class gets proportionally
represented in both sets. This is important for imbalanced datasets
like ours where some cattle breeds have 4 images and others have 267.

All settings come from params.yaml so changing them triggers a
DVC re-run of only this stage (and anything downstream of it).

Output structure:
    data/prepared/
        train/
            Brindavan/
                img1.jpg
                img2.jpg
            Gir/
                ...
        test/
            Brindavan/
                img3.jpg
            ...
        dataset_info.json   ← summary stats saved here
"""

import os
import sys
import json
import shutil
import random
import yaml
from pathlib import Path
from PIL import Image
from tqdm import tqdm


def load_params():
    """Read our settings from params.yaml."""
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)
    return params["prepare"]


def find_valid_classes(raw_dir, min_images):
    """
    Walk through data/raw/ and return only the folders
    that have at least `min_images` image files in them.
    Also skips any non-folder entries (like Image Tracker.xlsx).
    """
    valid_classes = {}
    skipped = []

    raw_path = Path(raw_dir)

    for entry in sorted(raw_path.iterdir()):
        # skip files entirely (like the Excel tracker)
        if not entry.is_dir():
            print(f"  [skip] '{entry.name}' is not a folder, ignoring")
            continue

        # count only image files, not sub-folders or hidden files
        images = [
            f for f in entry.iterdir()
            if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
        ]

        if len(images) < min_images:
            skipped.append((entry.name, len(images)))
        else:
            valid_classes[entry.name] = images

    return valid_classes, skipped


def resize_and_save(src_path, dst_path, size):
    """
    Open an image, resize it to (size x size) pixels,
    convert to RGB (handles RGBA pngs etc.), and save as JPEG.
    """
    img = Image.open(src_path).convert("RGB")
    img = img.resize((size, size), Image.LANCZOS)  # LANCZOS = best quality downscale
    img.save(dst_path, "JPEG", quality=95)


def split_images(image_list, test_split, random_seed):
    """
    Split a list of image paths into train and test sets.
    Shuffles with a fixed seed so the split is always identical.
    """
    images = list(image_list)  # make a copy so we don't mutate the original
    random.seed(random_seed)
    random.shuffle(images)

    n_test = max(1, int(len(images) * test_split))  # at least 1 test image
    test_images = images[:n_test]
    train_images = images[n_test:]

    return train_images, test_images


def main():
    params = load_params()

    raw_dir        = Path("data/raw")
    prepared_dir   = Path("data/prepared")
    image_size     = params["image_size"]
    test_split     = params["test_split"]
    random_seed    = params["random_seed"]
    min_images     = params["min_images_per_class"]

    print(f"\n{'='*55}")
    print(f"  STAGE 1: prepare")
    print(f"{'='*55}")
    print(f"  Image size      : {image_size}x{image_size}")
    print(f"  Test split      : {test_split*100:.0f}%")
    print(f"  Random seed     : {random_seed}")
    print(f"  Min images/class: {min_images}")
    print(f"{'='*55}\n")

    # --- Step 1: Find valid classes ---
    print("Scanning data/raw for valid classes...")
    valid_classes, skipped = find_valid_classes(raw_dir, min_images)

    print(f"\n  Classes kept   : {len(valid_classes)}")
    print(f"  Classes skipped: {len(skipped)}")
    if skipped:
        print("  Skipped (too few images):")
        for name, count in skipped:
            print(f"    - '{name}': {count} image(s)")

    # --- Step 2: Create output folder structure ---
    train_dir = prepared_dir / "train"
    test_dir  = prepared_dir / "test"

    # wipe and recreate so re-runs are clean
    if prepared_dir.exists():
        shutil.rmtree(prepared_dir)
    prepared_dir.mkdir(parents=True)
    train_dir.mkdir()
    test_dir.mkdir()

    # --- Step 3: Resize and split each class ---
    stats = {
        "image_size": image_size,
        "test_split": test_split,
        "random_seed": random_seed,
        "min_images_per_class": min_images,
        "classes": {},
        "totals": {"train": 0, "test": 0}
    }

    print(f"\nResizing and splitting {len(valid_classes)} classes...\n")

    for class_name, images in tqdm(valid_classes.items(), desc="Classes"):
        train_imgs, test_imgs = split_images(images, test_split, random_seed)

        # create class subfolders in train and test
        (train_dir / class_name).mkdir(parents=True, exist_ok=True)
        (test_dir  / class_name).mkdir(parents=True, exist_ok=True)

        # resize and copy train images
        for img_path in train_imgs:
            dst = train_dir / class_name / (img_path.stem + ".jpg")
            resize_and_save(img_path, dst, image_size)

        # resize and copy test images
        for img_path in test_imgs:
            dst = test_dir / class_name / (img_path.stem + ".jpg")
            resize_and_save(img_path, dst, image_size)

        stats["classes"][class_name] = {
            "train": len(train_imgs),
            "test": len(test_imgs),
            "total": len(images)
        }
        stats["totals"]["train"] += len(train_imgs)
        stats["totals"]["test"]  += len(test_imgs)

    # --- Step 4: Save summary ---
    info_path = prepared_dir / "dataset_info.json"
    with open(info_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n{'='*55}")
    print(f"  Done!")
    print(f"  Train images : {stats['totals']['train']}")
    print(f"  Test images  : {stats['totals']['test']}")
    print(f"  Saved to     : {prepared_dir}")
    print(f"  Info file    : {info_path}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()