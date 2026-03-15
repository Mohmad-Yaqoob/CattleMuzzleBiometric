"""
download_data.py - Download the cattle muzzle dataset
Run this once before dvc repro:
    python download_data.py
"""
import os
import gdown

GDRIVE_URL = "https://drive.google.com/drive/folders/19VlsQWjrBxTXxigJFQadBsjt9XwjBVwW"

os.makedirs("data/raw", exist_ok=True)
print("Downloading dataset...")
gdown.download_folder(GDRIVE_URL, output="data/raw", quiet=False)
print("Done! Now run: dvc repro")
