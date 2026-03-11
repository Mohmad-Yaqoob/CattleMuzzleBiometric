#!/bin/bash
# ============================================================
# setup_project.sh
# Run this ONCE inside your cloned empty repo directory.
# It sets up Git config, DVC, and the initial commit.
#
# Usage:
#   cd your-private-repo-folder
#   bash setup_project.sh
# ============================================================

set -e  # stop on any error

echo "=== Step 1: Install dependencies ==="
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

echo ""
echo "=== Step 2: Initialize DVC ==="
dvc init
# This creates a .dvc/ folder and .dvc/.gitignore
# DVC is now watching this repo

echo ""
echo "=== Step 3: First Git commit — project skeleton ==="
git add .gitignore .dvcignore requirements.txt params.yaml dvc.yaml README.md src/
git commit -m "chore: initialize project scaffold with DVC and pipeline skeleton"

echo ""
echo "=== Step 4: Add raw data to DVC ==="
# Put your downloaded dataset inside data/raw/ first, then run this
# dvc add data/raw
# git add data/raw.dvc data/.gitignore
# git commit -m "data: add raw cattle muzzle dataset (dvc tracked)"
# git tag data-v1
echo "  --> SKIPPED: Add your dataset to data/raw/ first, then uncomment above lines"

echo ""
echo "=== Setup complete! ==="
echo "Next steps:"
echo "  1. Download the dataset into data/raw/"
echo "  2. Run: dvc add data/raw"
echo "  3. Run: git add data/raw.dvc && git commit -m 'data: add raw dataset'"
echo "  4. Run: git tag data-v1"
echo "  5. Then we build the pipeline stages one by one"