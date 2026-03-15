# Assisted by ChatGPT
# Pipeline design, augmentation strategy, and experiment logic implemented by Ajaz Hussain

import os
import shutil
import random
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import yaml

RAW_DIR = "data/raw"
PROCESSED_V1 = "data/processed_v1"
PROCESSED_V2 = "data/processed_v2"

with open("params.yaml") as f:
    params = yaml.safe_load(f)

IMAGE_SIZE = params["image_size"]
TRAIN_RATIO = params["split"]["train_ratio"]
SEED = params["split"]["seed"]
MIN_IMAGES = params["split"]["min_images"]
TARGET_TRAIN = params["split"]["target_train_per_class"]

random.seed(SEED)


def resize_image(src, dst):
    img = Image.open(src).convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    img.save(dst)


def augment_one(img, aug_type):
    """Apply a single augmentation to a PIL image and return the result."""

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
        img = ImageEnhance.Color(img).enhance(random.uniform(0.7, 1.3))
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.2))
        return img

    else:
        return img


# All available augmentation types
ALL_AUGS = [
    "flip_h", "flip_v", "rot15", "rot30", "rot_neg15", "rot_neg30",
    "bright_up", "bright_down", "contrast_up", "contrast_down",
    "blur", "sharpen", "flip_h_rot15", "flip_h_bright", "color_jitter"
]


def generate_augmented_training(src_images, src_dir, dst_dir, label, target_count, augment=True):
    """
    Copy original train images, then augment to reach target_count.
    Test images are NEVER augmented.
    """
    os.makedirs(dst_dir, exist_ok=True)

    # First copy all originals
    for img_name in src_images:
        src = os.path.join(src_dir, img_name)
        dst = os.path.join(dst_dir, img_name)
        resize_image(src, dst)

    if not augment:
        return

    current_count = len(src_images)
    needed = max(0, target_count - current_count)

    if needed == 0:
        return

    print(f"  [{label}] {current_count} originals → generating {needed} augmented images to reach {target_count}")

    aug_idx = 0
    while needed > 0:
        # Pick a random source image and a random augmentation
        img_name = random.choice(src_images)
        src = os.path.join(src_dir, img_name)
        aug_type = ALL_AUGS[aug_idx % len(ALL_AUGS)]
        aug_idx += 1

        img = Image.open(src).convert("RGB")
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
        augmented = augment_one(img, aug_type)

        base = os.path.splitext(img_name)[0]
        ext = os.path.splitext(img_name)[1]
        new_name = f"{base}_aug{aug_idx}{ext}"
        augmented.save(os.path.join(dst_dir, new_name))

        needed -= 1


def process_dataset(output_dir, augment=False):

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    train_dir = os.path.join(output_dir, "train")
    test_dir = os.path.join(output_dir, "test")

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    total_train = 0
    total_test = 0
    kept_classes = 0

    for label in sorted(os.listdir(RAW_DIR)):

        label_path = os.path.join(RAW_DIR, label)

        if not os.path.isdir(label_path):
            continue

        images = [
            f for f in os.listdir(label_path)
            if os.path.isfile(os.path.join(label_path, f))
            and f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        # Assignment rule: ignore folders with fewer than 3 images
        if len(images) < MIN_IMAGES:
            print(
                f"  Skipping [{label}]: only {len(images)} images (min={MIN_IMAGES})")
            continue

        kept_classes += 1
        random.shuffle(images)

        split_idx = max(1, int(len(images) * TRAIN_RATIO))
        train_imgs = images[:split_idx]
        test_imgs = images[split_idx:]

        # Ensure at least 1 test image
        if len(test_imgs) == 0:
            test_imgs = [train_imgs.pop()]

        # Create label directories
        dst_train_label = os.path.join(train_dir, label)
        dst_test_label = os.path.join(test_dir, label)
        os.makedirs(dst_train_label, exist_ok=True)
        os.makedirs(dst_test_label, exist_ok=True)

        # Generate training images (with augmentation if v2)
        generate_augmented_training(
            src_images=train_imgs,
            src_dir=label_path,
            dst_dir=dst_train_label,
            label=label,
            target_count=TARGET_TRAIN,
            augment=augment
        )

        # Test images — always just resize, NEVER augment
        for img_name in test_imgs:
            src = os.path.join(label_path, img_name)
            dst = os.path.join(dst_test_label, img_name)
            resize_image(src, dst)

        total_train += len(os.listdir(dst_train_label))
        total_test += len(test_imgs)

    print(
        f"\nDataset: {kept_classes} classes | Train: {total_train} images | Test: {total_test} images")


def main():
    print("=== Processing dataset v1 (resize only, no augmentation) ===")
    process_dataset(PROCESSED_V1, augment=False)

    print("\n=== Processing dataset v2 (with aggressive augmentation) ===")
    process_dataset(PROCESSED_V2, augment=True)


if __name__ == "__main__":
    main()
