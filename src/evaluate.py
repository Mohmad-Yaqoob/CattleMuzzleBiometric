"""
evaluate.py — Stage 4: Model Evaluation
=========================================
Loads the trained model, runs it on the test set, and reports:
  - Macro F1 Score  (the primary metric for this assignment)
  - Per-class F1, Precision, Recall
  - Confusion matrix (saved as CSV for dvc plots)
  - Overall accuracy

Why Macro F1?
  Our dataset is imbalanced — Brindavan has 267 images while
  Merithan Cross has only 4. Macro F1 averages F1 across all
  classes equally, so a model can't cheat by just being good
  at the big classes and ignoring the small ones.

Outputs:
  metrics/scores.json              ← dvc metrics show reads this
  plots/confusion_matrix.csv       ← dvc plots show reads this
  plots/classification_report.txt  ← human readable per-class stats
"""

import os
import sys
import json
import pickle
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")   # non-interactive backend, safe for scripts
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)


def load_params():
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    return params


def ensure_dirs():
    Path("metrics").mkdir(exist_ok=True)
    Path("plots").mkdir(exist_ok=True)


# ================================================================
# PATH A: SVM or MLP evaluation
# ================================================================

def evaluate_sklearn_model(params):
    """
    Load the saved sklearn pipeline and evaluate it on HOG test features.
    """
    features_dir = Path("data/processed/features")
    model_dir    = Path("models/model_artifact")

    print("\n  Loading model and test features...")

    # load the saved pipeline
    with open(model_dir / "model.pkl", "rb") as f:
        pipeline = pickle.load(f)

    # load test features
    X_test = np.load(features_dir / "X_test.npy")
    y_test = np.load(features_dir / "y_test.npy")

    # load class names for readable reports
    with open(features_dir / "classes.json", "r") as f:
        classes = json.load(f)

    print(f"  Test samples : {len(X_test)}")
    print(f"  Classes      : {len(classes)}")

    # run predictions
    print("\n  Running predictions on test set...")
    y_pred = pipeline.predict(X_test)

    return y_test, y_pred, classes


# ================================================================
# PATH B: ResNet50 evaluation
# ================================================================

def evaluate_resnet50(params):
    """
    Load the saved ResNet50 checkpoint and evaluate on test images.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms, models

    resnet_p = params["train"]["resnet50"]
    model_dir = Path("models/model_artifact")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    # load checkpoint
    checkpoint = torch.load(model_dir / "model.pt", map_location=device)
    idx_to_class = checkpoint["idx_to_class"]
    n_classes    = checkpoint["n_classes"]

    # rebuild the same model architecture
    # model = models.resnet50(weights=None)
    # model.fc = nn.Linear(model.fc.in_features, n_classes)
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    # same test transform used during training
    test_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    test_dataset = datasets.ImageFolder(
        "data/processed/augmented/test",
        transform=test_transform
    )
    test_loader = DataLoader(
        test_dataset, batch_size=32, shuffle=False, num_workers=0
    )

    # build classes list in the right order
    class_to_idx = test_dataset.class_to_idx
    classes = [idx_to_class[i] for i in range(n_classes)]

    print(f"  Test samples: {len(test_dataset)}")
    print("\n  Running predictions on test set...")

    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    y_test = np.array(all_labels)
    y_pred = np.array(all_preds)

    return y_test, y_pred, classes


# ================================================================
# SHARED: compute metrics and save outputs
# ================================================================

def compute_and_save_metrics(y_test, y_pred, classes, params):
    """
    Compute all metrics and save them in the formats DVC expects.
    """
    eval_p = params["evaluate"]
    model_type = params["train"]["model_type"]

    # ---- core metrics ----
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    accuracy  = accuracy_score(y_test, y_pred)
    per_class_f1 = f1_score(y_test, y_pred, average=None, zero_division=0)

    print(f"\n  {'='*45}")
    print(f"  RESULTS — {model_type.upper()}")
    print(f"  {'='*45}")
    print(f"  Macro F1 Score : {macro_f1:.4f}  ({macro_f1*100:.1f}%)")
    print(f"  Accuracy       : {accuracy:.4f}  ({accuracy*100:.1f}%)")
    print(f"  {'='*45}")

    # ---- per-class breakdown ----
    print(f"\n  Per-class F1 scores:")
    for cls, f1 in zip(classes, per_class_f1):
        bar = "█" * int(f1 * 20)
        print(f"    {cls:25s}  {f1:.3f}  {bar}")

    # ---- save metrics/scores.json (for dvc metrics show) ----
    scores = {
        "macro_f1":   round(float(macro_f1), 4),
        "accuracy":   round(float(accuracy), 4),
        "model_type": model_type,
        "n_test":     int(len(y_test)),
        "n_classes":  int(len(classes)),
        "per_class_f1": {
            cls: round(float(f1), 4)
            for cls, f1 in zip(classes, per_class_f1)
        }
    }
    with open("metrics/scores.json", "w") as f:
        json.dump(scores, f, indent=2)
    print(f"\n  Metrics saved to: metrics/scores.json")

    # ---- save confusion matrix as CSV (for dvc plots show) ----
    if eval_p["save_confusion_matrix"]:
        cm = confusion_matrix(y_test, y_pred)

        # DVC plots expects CSV with specific column structure
        # We save it as a flat CSV: actual, predicted, count
        rows = []
        for i, actual in enumerate(classes):
            for j, predicted in enumerate(classes):
                if cm[i][j] > 0:   # skip zeros to keep file small
                    rows.append(f"{actual},{predicted},{cm[i][j]}")

        with open("plots/confusion_matrix.csv", "w") as f:
            f.write("actual,predicted,count\n")
            f.write("\n".join(rows))
        print(f"  Confusion matrix saved to: plots/confusion_matrix.csv")

        # also save a proper heatmap image for the report
        save_confusion_matrix_image(cm, classes, model_type)

    # ---- save classification report as text ----
    report = classification_report(
        y_test, y_pred,
        target_names=classes,
        zero_division=0
    )
    with open("plots/classification_report.txt", "w") as f:
        f.write(f"Model: {model_type}\n")
        f.write(f"Macro F1: {macro_f1:.4f}\n")
        f.write(f"Accuracy: {accuracy:.4f}\n\n")
        f.write(report)
    print(f"  Classification report saved to: plots/classification_report.txt")

    return macro_f1, accuracy


def save_confusion_matrix_image(cm, classes, model_type):
    """
    Save a nicely formatted confusion matrix heatmap as PNG.
    This goes into the report PDF later.

    # Assisted by Claude
    """
    fig_size = max(10, len(classes) // 2)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    # normalize by row so each cell shows recall per class
    cm_norm = cm.astype("float") / (cm.sum(axis=1, keepdims=True) + 1e-9)

    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
        linewidths=0.5
    )

    ax.set_title(f"Confusion Matrix — {model_type.upper()}\n(normalized by row)", 
                 fontsize=14, pad=15)
    ax.set_ylabel("Actual Class",    fontsize=11)
    ax.set_xlabel("Predicted Class", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0,  fontsize=8)
    plt.tight_layout()

    out_path = f"plots/confusion_matrix_{model_type}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix image saved to: {out_path}")


# ================================================================
# MAIN
# ================================================================

def main():
    params     = load_params()
    model_type = params["train"]["model_type"]

    ensure_dirs()

    print(f"\n{'='*55}")
    print(f"  STAGE 4: evaluate")
    print(f"{'='*55}")
    print(f"  Model type : {model_type}")
    print(f"{'='*55}")

    # get predictions from the right model
    if model_type in ["svm", "mlp"]:
        y_test, y_pred, classes = evaluate_sklearn_model(params)
    elif model_type == "resnet50":
        y_test, y_pred, classes = evaluate_resnet50(params)
    else:
        print(f"  [ERROR] Unknown model_type: '{model_type}'")
        sys.exit(1)

    # compute metrics and save all outputs
    macro_f1, accuracy = compute_and_save_metrics(y_test, y_pred, classes, params)

    print(f"\n{'='*55}")
    print(f"  Evaluation complete!")
    print(f"  → Macro F1 : {macro_f1:.4f}")
    print(f"  → Accuracy : {accuracy:.4f}")
    print(f"  Run 'dvc metrics show' to see tracked metrics")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()