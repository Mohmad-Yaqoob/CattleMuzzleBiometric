"""
augment_data.py — Smart Data Augmentation
==========================================
Key insight: Don't make all classes equal by generating hundreds of
fake copies from 2-3 real images. That causes overfitting on synthetic
data. Instead, augment each REAL image a fixed number of times.

Strategy:
  - Each real image gets augmented N times (augment_multiplier)
  - A class with 3 images → 3 + (3×3) = 12 images
  - A class with 267 images → 267 + (267×3) = 1068 images
  - Natural class distribution is preserved
  - No class is artificially inflated beyond recognition

This is better because:
  - Augmented images stay close to real distribution
  - Model doesn't memorize synthetic copies
  - Small classes stay appropriately uncertain
  - Big classes get proportionally more data too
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


def augment_image(img, rng, strength=1.0):
    """
    Apply random augmentations to a PIL image.
    strength controls how aggressive the augmentations are (0-1).

    # Assisted by Claude
    """
    s = strength

    # horizontal flip — 50% chance
    if rng.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    # random rotation
    angle = rng.uniform(-20 * s, 20 * s)
    img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=(128, 128, 128))

    # brightness
    factor = 1.0 + rng.uniform(-0.3 * s, 0.3 * s)
    img = ImageEnhance.Brightness(img).enhance(factor)

    # contrast
    factor = 1.0 + rng.uniform(-0.3 * s, 0.3 * s)
    img = ImageEnhance.Contrast(img).enhance(factor)

    # saturation
    factor = 1.0 + rng.uniform(-0.2 * s, 0.2 * s)
    img = ImageEnhance.Color(img).enhance(factor)

    # random crop (mild)
    w, h = img.size
    crop_frac = rng.uniform(0.88, 1.0)
    new_w = int(w * crop_frac)
    new_h = int(h * crop_frac)
    left = rng.randint(0, w - new_w)
    top  = rng.randint(0, h - new_h)
    img  = img.crop((left, top, left + new_w, top + new_h))
    img  = img.resize((w, h), Image.LANCZOS)

    # mild blur — 15% chance
    if rng.random() > 0.85:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.6)))

    return img


def augment_split(src_dir, dst_dir, augment_multiplier, random_seed, is_train=True):
    """
    For train: each real image gets augmented `augment_multiplier` times.
    For test:  just copy as-is, never augment.
    """
    rng = random.Random(random_seed)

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

        # always copy originals first
        for img_path in images:
            dst = dst_class / img_path.name
            Image.open(img_path).convert("RGB").save(dst, "JPEG", quality=95)

        if not is_train:
            stats[class_dir.name] = len(images)
            continue

        # augment each real image N times
        n_original  = len(images)
        aug_idx     = 0

        for img_path in images:
            img = Image.open(img_path).convert("RGB")
            for _ in range(augment_multiplier):
                aug_img  = augment_image(img, rng, strength=0.8)
                dst_name = f"aug_{aug_idx:04d}_{img_path.stem}.jpg"
                aug_img.save(dst_class / dst_name, "JPEG", quality=90)
                aug_idx += 1

        total = n_original + (n_original * augment_multiplier)
        stats[class_dir.name] = {
            "original":  n_original,
            "augmented": n_original * augment_multiplier,
            "total":     total
        }

    return stats


def main():
    params = load_params()
    seed   = params["prepare"]["random_seed"]

    # each real image gets this many augmented copies
    # 3 means: 1 original + 3 augmented = 4x your real data
    augment_multiplier = 3

    prepared_dir  = Path("data/prepared")
    processed_dir = Path("data/processed")
    augmented_dir = processed_dir / "augmented"

    if augmented_dir.exists():
        shutil.rmtree(augmented_dir)
    augmented_dir.mkdir(parents=True)

    print(f"\n{'='*55}")
    print(f"  Smart Data Augmentation")
    print(f"{'='*55}")
    print(f"  Augment multiplier : {augment_multiplier}x per image")
    print(f"  Random seed        : {seed}")
    print(f"  Test set           : NO augmentation (never)")
    print(f"{'='*55}\n")

    print("Processing training set...")
    train_stats = augment_split(
        src_dir=prepared_dir / "train",
        dst_dir=augmented_dir / "train",
        augment_multiplier=augment_multiplier,
        random_seed=seed,
        is_train=True
    )

    print("\nCopying test set (no augmentation)...")
    test_stats = augment_split(
        src_dir=prepared_dir / "test",
        dst_dir=augmented_dir / "test",
        augment_multiplier=0,
        random_seed=seed,
        is_train=False
    )

    total_train = sum(
        v["total"] if isinstance(v, dict) else v
        for v in train_stats.values()
    )
    total_test = sum(test_stats.values())

    print(f"\n{'='*55}")
    print(f"  Augmentation complete!")
    print(f"  Train images : {total_train}  (was 1074, {augment_multiplier}x multiplier)")
    print(f"  Test images  : {total_test}")
    print(f"  Saved to     : {augmented_dir}")
    print(f"{'='*55}\n")

    # show class distribution
    print("  Class distribution after augmentation:")
    for cls, v in sorted(train_stats.items(), key=lambda x: x[1]["total"] if isinstance(x[1], dict) else x[1]):
        if isinstance(v, dict):
            print(f"    {cls:25s}: {v['original']:3d} orig → {v['total']:4d} total")

    summary = {
        "augment_multiplier": augment_multiplier,
        "total_train": total_train,
        "total_test":  total_test,
        "train_stats": train_stats
    }
    with open(processed_dir / "augmentation_info.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()