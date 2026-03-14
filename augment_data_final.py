"""
Deterministic Multi-Type Augmentation
=========================================================

15 augmentation types used:
  flip_h, flip_v, rot15, rot30, rot_neg15, rot_neg30,
  bright_up, bright_down, contrast_up, contrast_down,
  blur, sharpen, flip_h_rot15, flip_h_bright, color_jitter

Strategy:
  - Cycle through all 15 aug types in order for each class
  - Keep generating until target_per_class is reached
  - Test set: NEVER augmented
  - target_per_class = 80
"""

import os
import random
import shutil
import json
import yaml
from pathlib import Path
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
from tqdm import tqdm


def load_params():
    with open("params.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def augment_one(img, aug_type):
    """
    Apply a SINGLE specific augmentation to a PIL image.
    Each type produces a clean, realistic variation.
    """

    if aug_type == "flip_h":
        return ImageOps.mirror(img)

    elif aug_type == "flip_v":
        return ImageOps.flip(img)

    elif aug_type == "rot15":
        return img.rotate(15, expand=False, fillcolor=(128, 128, 128))

    elif aug_type == "rot30":
        return img.rotate(30, expand=False, fillcolor=(128, 128, 128))

    elif aug_type == "rot_neg15":
        return img.rotate(-15, expand=False, fillcolor=(128, 128, 128))

    elif aug_type == "rot_neg30":
        return img.rotate(-30, expand=False, fillcolor=(128, 128, 128))

    elif aug_type == "bright_up":
        return ImageEnhance.Brightness(img).enhance(1.4)

    elif aug_type == "bright_down":
        return ImageEnhance.Brightness(img).enhance(0.7)

    elif aug_type == "contrast_up":
        return ImageEnhance.Contrast(img).enhance(1.5)

    elif aug_type == "contrast_down":
        return ImageEnhance.Contrast(img).enhance(0.7)

    elif aug_type == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=1.5))

    elif aug_type == "sharpen":
        return ImageEnhance.Sharpness(img).enhance(2.0)

    elif aug_type == "flip_h_rot15":
        return ImageOps.mirror(img).rotate(15, expand=False, fillcolor=(128, 128, 128))

    elif aug_type == "flip_h_bright":
        return ImageEnhance.Brightness(ImageOps.mirror(img)).enhance(1.3)

    elif aug_type == "color_jitter":
        rng = random.Random(42)
        img = ImageEnhance.Color(img).enhance(rng.uniform(0.7, 1.3))
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.2))
        return img

    else:
        return img


# all 15 augmentation types:  cycled in order
ALL_AUGS = [
    "flip_h", "flip_v", "rot15", "rot30", "rot_neg15", "rot_neg30",
    "bright_up", "bright_down", "contrast_up", "contrast_down",
    "blur", "sharpen", "flip_h_rot15", "flip_h_bright", "color_jitter"
]


def process_split(src_dir, dst_dir, target_per_class, is_train=True, seed=42):
    """
    For train: copy originals + augment up to target_per_class.
    For test:  copy originals only, never augment.
    """
    random.seed(seed)

    src_path = Path(src_dir)
    dst_path = Path(dst_dir)
    dst_path.mkdir(parents=True, exist_ok=True)

    class_dirs = sorted([d for d in src_path.iterdir() if d.is_dir()])
    stats = {}

    for class_dir in tqdm(class_dirs, desc=f"  {'train' if is_train else 'test '}"):
        dst_class = dst_path / class_dir.name
        dst_class.mkdir(exist_ok=True)

        images = sorted([
            f for f in class_dir.iterdir()
            if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

        # always copy originals first
        for img_path in images:
            img = Image.open(img_path).convert("RGB")
            img.save(dst_class / img_path.name, "JPEG", quality=95)

        if not is_train:
            stats[class_dir.name] = len(images)
            continue

        # augment training images up to target
        n_original = len(images)
        needed     = max(0, target_per_class - n_original)

        if needed == 0:
            stats[class_dir.name] = {"original": n_original, "augmented": 0, "total": n_original}
            continue

        aug_idx = 0
        generated = 0

        while generated < needed:
            # pick source image and aug type by cycling
            src_img_path = images[generated % n_original]
            aug_type     = ALL_AUGS[aug_idx % len(ALL_AUGS)]
            aug_idx     += 1

            img = Image.open(src_img_path).convert("RGB")
            aug_img = augment_one(img, aug_type)

            dst_name = f"{src_img_path.stem}_aug{aug_idx}_{aug_type}.jpg"
            aug_img.save(dst_class / dst_name, "JPEG", quality=90)

            generated += 1

        total = n_original + generated
        stats[class_dir.name] = {
            "original":  n_original,
            "augmented": generated,
            "total":     total
        }

        if generated > 0:
            tqdm.write(f"    {class_dir.name:25s}: {n_original} → {total} (+{generated})")

    return stats


def main():
    params = load_params()
    seed   = params["prepare"]["random_seed"]

    # same target as friend's proven config
    target_per_class = 80

    prepared_dir  = Path("data/prepared")
    processed_dir = Path("data/processed")
    augmented_dir = processed_dir / "augmented"

    if augmented_dir.exists():
        shutil.rmtree(augmented_dir)
    augmented_dir.mkdir(parents=True)

    print(f"\n{'='*55}")
    print(f"  Deterministic Augmentation (15 types)")
    print(f"{'='*55}")
    print(f"  Target per class : {target_per_class}")
    print(f"  Aug types        : {len(ALL_AUGS)}")
    print(f"  Seed             : {seed}")
    print(f"  Test set         : NO augmentation (never)")
    print(f"{'='*55}\n")

    print("Processing training set...")
    train_stats = process_split(
        src_dir=prepared_dir / "train",
        dst_dir=augmented_dir / "train",
        target_per_class=target_per_class,
        is_train=True,
        seed=seed
    )

    print("\nCopying test set...")
    test_stats = process_split(
        src_dir=prepared_dir / "test",
        dst_dir=augmented_dir / "test",
        target_per_class=0,
        is_train=False,
        seed=seed
    )

    total_train = sum(v["total"] if isinstance(v, dict) else v for v in train_stats.values())
    total_test  = sum(test_stats.values())

    print(f"\n{'='*55}")
    print(f"  Done!")
    print(f"  Train images : {total_train}  (was 1074)")
    print(f"  Test images  : {total_test}")
    print(f"{'='*55}\n")

    with open(processed_dir / "augmentation_info.json", "w") as f:
        json.dump({
            "target_per_class": target_per_class,
            "aug_types": ALL_AUGS,
            "total_train": total_train,
            "total_test":  total_test,
            "train_stats": train_stats
        }, f, indent=2)


if __name__ == "__main__":
    main()