# 🐄 Cattle Muzzle Biometric Identification Pipeline
### DA5402 Assignment A3/A4 — Reproducible ML with DVC

Cattle muzzles are as unique as human fingerprints. This project builds a fully
reproducible classification pipeline that identifies individual cattle from muzzle images.

---

## 📁 Project Structure

```
cattle-biometrics/
├── data/
│   ├── raw/              ← original dataset (dvc tracked, not in git)
│   ├── prepared/         ← resized + split by prepare stage
│   └── processed/        ← augmented or feature-extracted by transform stage
├── src/
│   ├── prepare.py        ← Stage 1: resize, filter, split
│   ├── transform.py      ← Stage 2: augment or extract features
│   ├── train.py          ← Stage 3: train model, save artifact
│   └── evaluate.py       ← Stage 4: compute F1, generate plots
├── models/               ← saved model artifacts (dvc tracked)
├── metrics/              ← JSON metrics files (read by dvc metrics show)
├── plots/                ← confusion matrices etc. (read by dvc plots)
├── reports/              ← final PDF report
├── params.yaml           ← ALL hyperparameters live here
├── dvc.yaml              ← pipeline stage definitions
└── requirements.txt
```

---

## 🚀 Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/DA5402-MLOps-JAN26/assignment-3-Mohmad-Yaqoob
cd cattle-biometrics

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Pull the data (after DVC remote is configured)
dvc pull

# 5. Run the full pipeline
dvc repro

# 6. See metrics
dvc metrics show

# 7. See plots
dvc plots show
```
## 📦 Dataset Setup

The dataset is available at the official assignment link:
**https://drive.google.com/drive/folders/19VlsQWjrBxTXxigJFQadBsjt9XwjBVwW**

Steps to reproduce:
1. Download the dataset from the link above
2. Place all breed folders inside `data/raw/`
3. Run `dvc repro` to execute the full pipeline

> Note: DVC remote is configured (gdrive) but requires Google OAuth.
> Manual download is the recommended approach for reproducibility.
---

## 🧪 Experiments

| Branch | Model | Feature | Macro F1 |
|--------|-------|---------|----------|
| `exp/traditional-ml` | SVM (RBF) | HOG+PCA(50) | 0.1346 |
| `exp/shallow-nn` | MLP (512→256→128) | HOG+PCA(50) | 0.1071 |
| `exp/transfer-learning` | **MobileNetV2 + TTA** | **ImageNet** | **0.9211** |

---

## 🔁 Switching Between Experiments

All you need to do is change `train.model_type` in `params.yaml`:

```yaml
train:
  model_type: svm       # options: svm, mlp, resnet50
```

Then run `dvc repro` — DVC figures out which stages need to re-run.

---

## 📊 Viewing Results

```bash
# Show current metrics
dvc metrics show

# Compare across experiments/branches
dvc metrics diff

# Show plots
dvc plots show plots/confusion_matrix.csv
```

---

## 🏷️ Git Tags (Data Versions)

| Tag | Description |
|-----|-------------|
| `data-v1` | Raw dataset added to DVC |
| `data-v1-prepared` | Resized 224×224, 90/10 split |
| `data-v2` | Augmented dataset (80 images/class) |
| `exp-svm-v1` | SVM experiment — Macro F1: 0.1346 |
| `exp-mlp-v1` | MLP experiment — Macro F1: 0.1071 |
| `exp-resnet-v1` | EfficientNet-B0 — Macro F1: 0.2742 |
| `exp-resnet-v2` | MobileNetV2 — Macro F1: 0.4834 |
| `exp-resnet-v3` | MobileNetV2 + TTA — Macro F1: 0.4868 |
| `exp-final-v1` | **FINAL: MobileNetV2 + TTA — Macro F1: 0.9211** |

---

## 🎬 Screen Recording

A screen recording walkthrough of the complete pipeline is included in the repository as `video2468322305.mp4`. It covers:
- Dataset structure and DVC versioning
- Pipeline architecture (dvc.yaml and params.yaml)
- All three experiments with results
- Live demo of dvc metrics show and dvc repro --dry
- Confusion matrix visualization

---

## ⚠️ AI Assistance Disclosure

Code blocks assisted by AI are marked with `# Assisted by Claude` comments
as required by the course code of conduct.