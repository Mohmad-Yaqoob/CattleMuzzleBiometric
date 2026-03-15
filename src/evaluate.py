# Assisted by Claude
# Evaluation logic, TTA strategy, and model selection implemented by Mohmad Yaqoob

import os
import json
import csv
import numpy as np
import joblib
import yaml

from sklearn.metrics import f1_score, classification_report

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader

TEST_DIR = "data/processed_v1/test"
FEATURE_DIR = "features"
MODEL_DIR = "models"
PLOTS_DIR = "plots"

with open("params.yaml") as f:
    params = yaml.safe_load(f)

MODEL_TYPE = params["training"]["model"]
BACKBONE = params["training"]["backbone"]
IMAGE_SIZE = params["image_size"]


def evaluate_classical(model_path):
    X_test = np.load(os.path.join(FEATURE_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(FEATURE_DIR, "y_test.npy"))

    saved = joblib.load(model_path)

    if isinstance(saved, dict):
        model = saved["model"]
        le = saved["label_encoder"]
        preds_encoded = model.predict(X_test)
        preds = le.inverse_transform(preds_encoded)
    else:
        model = saved
        preds = model.predict(X_test)

    macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    print(classification_report(y_test, preds, zero_division=0))
    return macro_f1


def build_model_for_eval(backbone, num_classes):
    """Rebuild the exact same architecture used during training."""
    if backbone == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    elif backbone == "resnet50":
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif backbone == "mobilenet_v2":
        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)

    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    return model


def get_tta_transforms(image_size):
    """5 diverse TTA transforms for robust test-time augmentation."""
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    def make(aug_list):
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            *aug_list,
            transforms.ToTensor(),
            normalize
        ])

    return [
        make([]),
        make([transforms.RandomHorizontalFlip(p=1.0)]),
        make([transforms.RandomRotation((10, 10))]),
        make([transforms.RandomRotation((-10, -10))]),
        make([transforms.ColorJitter(brightness=0.3)]),
    ]


def evaluate_cnn():
    mapping_path = os.path.join(MODEL_DIR, "class_mapping.json")
    with open(mapping_path) as f:
        idx_to_class = json.load(f)

    num_classes = len(idx_to_class)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build correct architecture based on backbone param
    model = build_model_for_eval(BACKBONE, num_classes)
    model.load_state_dict(torch.load(
        os.path.join(MODEL_DIR, "cnn_model.pth"),
        map_location=device
    ))
    model.to(device)
    model.eval()

    print(f"Evaluating with backbone: {BACKBONE}")

    # Get true labels
    base_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    base_dataset = datasets.ImageFolder(TEST_DIR, transform=base_transform)
    all_labels = [label for _, label in base_dataset.samples]
    y_true = [base_dataset.classes[i] for i in all_labels]

    # TTA
    tta_transforms = get_tta_transforms(IMAGE_SIZE)
    accumulated_probs = None

    for t_idx, tta_transform in enumerate(tta_transforms):
        dataset = datasets.ImageFolder(TEST_DIR, transform=tta_transform)
        loader = DataLoader(dataset, batch_size=16,
                            shuffle=False, num_workers=0)

        probs_this_aug = []
        with torch.no_grad():
            for imgs, _ in loader:
                imgs = imgs.to(device)
                outputs = model(imgs)
                probs = F.softmax(outputs, dim=1)
                probs_this_aug.append(probs.cpu().numpy())

        probs_this_aug = np.concatenate(probs_this_aug, axis=0)

        if accumulated_probs is None:
            accumulated_probs = probs_this_aug
        else:
            accumulated_probs += probs_this_aug

        print(f"  TTA pass {t_idx+1}/{len(tta_transforms)} done")

    final_preds = np.argmax(accumulated_probs, axis=1)
    y_pred = [idx_to_class[str(i)] for i in final_preds]

    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(classification_report(y_true, y_pred, zero_division=0))
    return macro_f1


def save_plots_csv(model_name, macro_f1):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    csv_path = os.path.join(PLOTS_DIR, "f1_scores.csv")

    rows = []
    if os.path.exists(csv_path):
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            rows = [r for r in reader if r["model"] != model_name]

    rows.append({"model": model_name, "macro_f1": f"{macro_f1:.5f}"})

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "macro_f1"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Plots CSV saved: {csv_path}")


def main():
    metrics = {}

    if MODEL_TYPE == "svm":
        print("\n=== Evaluating SVM ===")
        f1 = evaluate_classical(os.path.join(MODEL_DIR, "svm_model.pkl"))
        metrics["macro_f1"] = float(f1)
        metrics["model"] = "svm"

    elif MODEL_TYPE == "mlp":
        print("\n=== Evaluating MLP ===")
        f1 = evaluate_classical(os.path.join(MODEL_DIR, "mlp_model.pkl"))
        metrics["macro_f1"] = float(f1)
        metrics["model"] = "mlp"

    elif MODEL_TYPE == "cnn":
        print(f"\n=== Evaluating CNN ({BACKBONE}) with TTA ===")
        f1 = evaluate_cnn()
        metrics["macro_f1"] = float(f1)
        metrics["model"] = f"cnn_{BACKBONE}"

    else:
        raise ValueError(f"Unknown model type: {MODEL_TYPE}")

    print(
        f"\n>>> Macro F1 Score ({metrics['model']}): {metrics['macro_f1']:.5f}")

    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    save_plots_csv(metrics["model"], metrics["macro_f1"])


if __name__ == "__main__":
    main()
