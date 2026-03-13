"""
augment_data.py — Aggressive Data Augmentation
================================================
The core problem with our dataset:
  - Merithan Cross: 3 images  → after aug: ~45 images
  - Kangeyam Cross: 7 images  → after aug: ~70 images
  - Brindavan: 241 images     → after aug: ~241 images (already enough)

Strategy:
  - Small classes (< 50 images): generate up to target_per_class copies
  - Large classes (>= 50 images): keep as-is, just copy
  - Test set: NEVER augmented (that would be cheating)

This runs AFTER prepare.py and REPLACES transform.py for the
resnet50 path. The augmented data goes to data/processed/augmented/
"""

import os
import random
import numpy as np
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm
import shutil
import yaml
import json


def load_params():
    with open("params.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def augment_image(img, rng):
    """
    Apply a random combination of augmentations to a single PIL image.
    Each call produces a DIFFERENT random result — that's the whole point.

    Augmentations used:
      - Horizontal flip
      - Rotation (±25 degrees)
      - Brightness / contrast / saturation jitter
      - Random crop and resize back
      - Gaussian blur (mild)
      - Sharpness adjustment

    # Assisted by Claude
    """
    # horizontal flip — 50% chance
    if rng.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    # random rotation ±25 degrees
    angle = rng.uniform(-25, 25)
    img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=(128, 128, 128))

    # brightness jitter
    factor = rng.uniform(0.7, 1.3)
    img = ImageEnhance.Brightness(img).enhance(factor)

    # contrast jitter
    factor = rng.uniform(0.7, 1.4)
    img = ImageEnhance.Contrast(img).enhance(factor)

    # saturation jitter
    factor = rng.uniform(0.8, 1.3)
    img = ImageEnhance.Color(img).enhance(factor)

    # random crop — crop 85-100% of the image then resize back
    w, h = img.size
    crop_frac = rng.uniform(0.80, 1.0)
    new_w = int(w * crop_frac)
    new_h = int(h * crop_frac)
    left = rng.randint(0, w - new_w)
    top  = rng.randint(0, h - new_h)
    img = img.crop((left, top, left + new_w, top + new_h))
    img = img.resize((w, h), Image.LANCZOS)

    # mild blur — 20% chance (simulates camera focus variation)
    if rng.random() > 0.8:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))

    # sharpness adjustment
    factor = rng.uniform(0.8, 1.5)
    img = ImageEnhance.Sharpness(img).enhance(factor)

    # vertical flip — 20% chance (muzzles can be photographed from below)
    if rng.random() > 0.8:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)

    return img


def augment_split(src_dir, dst_dir, target_per_class, random_seed, is_train=True):
    """
    Process one split (train or test).
    For train: augment small classes up to target_per_class.
    For test:  just copy images as-is — no augmentation ever.
    """
    rng = random.Random(random_seed)
    np_rng = np.random.default_rng(random_seed)

    src_path = Path(src_dir)
    dst_path = Path(dst_dir)
    dst_path.mkdir(parents=True, exist_ok=True)

    class_dirs = sorted([d for d in src_path.iterdir() if d.is_dir()])

    stats = {}

    for class_dir in tqdm(class_dirs, desc=f"  {'train' if is_train else 'test '}"):
        dst_class = dst_path / class_dir.name
        dst_class.mkdir(exist_ok=True)

        images = [f for f in class_dir.iterdir()
                  if f.suffix.lower() in [".jpg", ".jpeg", ".png"]]

        if not is_train:
            # test set: just copy, never augment
            for img_path in images:
                dst = dst_class / img_path.name
                img = Image.open(img_path).convert("RGB")
                img.save(dst, "JPEG", quality=95)
            stats[class_dir.name] = len(images)
            continue

        # --- training set: augment small classes ---
        n_original = len(images)
        n_needed   = max(0, target_per_class - n_original)

        # first copy all original images
        for img_path in images:
            dst = dst_class / img_path.name
            img = Image.open(img_path).convert("RGB")
            img.save(dst, "JPEG", quality=95)

        # then generate augmented copies until we hit target
        generated = 0
        aug_idx   = 0

        while generated < n_needed:
            # pick a random source image to augment
            src_img_path = images[generated % n_original]
            img = Image.open(src_img_path).convert("RGB")

            # apply random augmentations
            aug_img = augment_image(img, rng)

            # save with a clear naming convention
            dst_name = f"aug_{aug_idx:04d}_{src_img_path.stem}.jpg"
            aug_img.save(dst_class / dst_name, "JPEG", quality=90)

            generated += 1
            aug_idx   += 1

        total = n_original + generated
        stats[class_dir.name] = {
            "original": n_original,
            "augmented": generated,
            "total": total
        }

        if generated > 0:
            tqdm.write(f"    {class_dir.name:25s}: {n_original} → {total} (+{generated} aug)")

    return stats


def main():
    params     = load_params()
    prep       = params["prepare"]
    seed       = prep["random_seed"]

    # how many images per class we want after augmentation
    # set this based on your largest reasonable class
    target_per_class = 150

    prepared_dir  = Path("data/prepared")
    processed_dir = Path("data/processed")
    augmented_dir = processed_dir / "augmented"

    # clean previous run
    if augmented_dir.exists():
        shutil.rmtree(augmented_dir)
    augmented_dir.mkdir(parents=True)

    print(f"\n{'='*55}")
    print(f"  Data Augmentation")
    print(f"{'='*55}")
    print(f"  Target per class : {target_per_class} images")
    print(f"  Random seed      : {seed}")
    print(f"  Test set         : NO augmentation (never)")
    print(f"{'='*55}\n")

    # augment training set
    print("Processing training set...")
    train_stats = augment_split(
        src_dir=prepared_dir / "train",
        dst_dir=augmented_dir / "train",
        target_per_class=target_per_class,
        random_seed=seed,
        is_train=True
    )

    # copy test set as-is
    print("\nCopying test set (no augmentation)...")
    test_stats = augment_split(
        src_dir=prepared_dir / "test",
        dst_dir=augmented_dir / "test",
        target_per_class=0,
        random_seed=seed,
        is_train=False
    )

    # count totals
    total_train = sum(
        v["total"] if isinstance(v, dict) else v
        for v in train_stats.values()
    )
    total_test = sum(test_stats.values())

    print(f"\n{'='*55}")
    print(f"  Augmentation complete!")
    print(f"  Train images: {total_train}  (was 1074)")
    print(f"  Test images : {total_test}")
    print(f"  Saved to    : {augmented_dir}")
    print(f"{'='*55}\n")

    # save summary
    summary = {
        "target_per_class": target_per_class,
        "total_train": total_train,
        "total_test": total_test,
        "train_stats": train_stats
    }
    with open(processed_dir / "augmentation_info.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()