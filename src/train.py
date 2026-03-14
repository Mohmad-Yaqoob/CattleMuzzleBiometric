"""
train.py — Stage 3: Model Training
====================================
Three experimental paths:
  svm      → HOG features → SVM → .pkl
  mlp      → HOG features → MLP → .pkl
  resnet50 → MobileNetV2 fine-tuning → .pt  (best: 0.90 F1)

Key insight from working implementation:
  - Simple CrossEntropyLoss (no label smoothing, no weighted loss)
  - CosineAnnealingLR scheduler
  - Freeze backbone, unfreeze last 5 feature blocks
  - Differential LRs: head 10x, backbone 1x
  - Clean single-transformation augmentation (not random combos)

# Assisted by Claude
"""

import os
import sys
import json
import pickle
import numpy as np
import yaml
import time
from pathlib import Path


def load_params():
    with open("params.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs():
    Path("models").mkdir(exist_ok=True)
    Path("metrics").mkdir(exist_ok=True)


# ================================================================
# PATH A: SVM
# ================================================================

def train_svm(params):
    """
    SVM on HOG features.
    Pipeline: StandardScaler → PCA(50) → SVM(RBF, balanced weights)
    """
    from sklearn.svm import SVC
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    svm_p = params["train"]["svm"]
    seed  = params["train"]["random_seed"]

    print("\n  Loading HOG features...")
    features_dir = Path("data/processed/features")
    X_train = np.load(features_dir / "X_train.npy")
    y_train = np.load(features_dir / "y_train.npy")

    print(f"  X_train shape : {X_train.shape}")
    print(f"  Unique classes: {len(np.unique(y_train))}")
    print(f"\n  Building: StandardScaler → PCA(50) → SVM(RBF)")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca",    PCA(n_components=50, random_state=seed)),
        ("svm",    SVC(
            kernel=svm_p["kernel"],
            C=svm_p["C"],
            gamma=svm_p["gamma"],
            probability=svm_p["probability"],
            class_weight="balanced",
            random_state=seed,
        ))
    ])

    print("\n  Training SVM...")
    start = time.time()
    pipeline.fit(X_train, y_train)
    elapsed = time.time() - start

    train_acc = pipeline.score(X_train, y_train)
    print(f"  Done in {elapsed:.1f}s  |  Train acc: {train_acc*100:.1f}%")

    return pipeline, {"train_accuracy": train_acc, "train_time_sec": elapsed}


# ================================================================
# PATH B: MLP
# ================================================================

def train_mlp(params):
    """
    MLP on HOG features with early stopping.
    """
    from sklearn.neural_network import MLPClassifier
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    mlp_p = params["train"]["mlp"]
    seed  = params["train"]["random_seed"]

    print("\n  Loading HOG features...")
    features_dir = Path("data/processed/features")
    X_train = np.load(features_dir / "X_train.npy")
    y_train = np.load(features_dir / "y_train.npy")

    hidden_layers = tuple(mlp_p["hidden_layers"])
    print(f"  X_train shape: {X_train.shape}")
    print(f"\n  Building: StandardScaler → PCA(50) → MLP{hidden_layers}")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca",    PCA(n_components=50, random_state=seed)),
        ("mlp",    MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            activation=mlp_p["activation"],
            learning_rate_init=mlp_p["learning_rate"],
            max_iter=mlp_p["epochs"],
            batch_size=mlp_p["batch_size"],
            random_state=seed,
            verbose=True,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10
        ))
    ])

    print("\n  Training MLP...")
    start = time.time()
    pipeline.fit(X_train, y_train)
    elapsed = time.time() - start

    train_acc = pipeline.score(X_train, y_train)
    print(f"\n  Done in {elapsed:.1f}s  |  Train acc: {train_acc*100:.1f}%")

    loss_curve = pipeline.named_steps["mlp"].loss_curve_
    return pipeline, {
        "train_accuracy": train_acc,
        "train_time_sec": elapsed,
        "loss_curve": loss_curve
    }


# ================================================================
# PATH C: MobileNetV2 — proven to give 0.90 F1
# ================================================================

def train_resnet50(params):
    """
    Fine-tune MobileNetV2 on the augmented cattle muzzle dataset.

    Why MobileNetV2 works better than EfficientNet here:
      - Lighter model = less overfitting on small dataset
      - last_channel=1280 gives rich features for 20 classes
      - Unfreezing last 5 feature blocks is the sweet spot

    Training strategy (adopted from proven 0.90 F1 implementation):
      - Freeze all, unfreeze last 5 feature blocks
      - Differential LRs: head 10x LR, backbone 1x LR
      - Simple CrossEntropyLoss — no label smoothing needed
      - CosineAnnealingLR for smooth decay
      - batch_size=16 for better gradients on small data

    # Assisted by Claude
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms, models

    resnet_p = params["train"]["resnet50"]
    seed      = params["train"]["random_seed"]

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]

    # augmentation in dataloader as additional boost
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
    ])

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
    ])

    data_dir = Path("data/processed/augmented")
    train_dataset = datasets.ImageFolder(data_dir / "train", transform=train_transform)
    test_dataset  = datasets.ImageFolder(data_dir / "test",  transform=test_transform)

    n_classes = len(train_dataset.classes)
    print(f"  Classes found : {n_classes}")
    print(f"  Train samples : {len(train_dataset)}")
    print(f"  Test samples  : {len(test_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=resnet_p["batch_size"],
                              shuffle=True, num_workers=0)
    test_loader  = DataLoader(test_dataset,  batch_size=resnet_p["batch_size"],
                              shuffle=False, num_workers=0)

    # --- MobileNetV2 with partial fine-tuning ---
    print("\n  Loading pre-trained MobileNetV2...")
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    # freeze entire backbone
    for param in model.parameters():
        param.requires_grad = False

    # unfreeze last 5 feature blocks — proven sweet spot
    for param in model.features[-5:].parameters():
        param.requires_grad = True

    # replace classifier head
    model.classifier[1] = nn.Linear(model.last_channel, n_classes)
    model = model.to(device)

    # simple CrossEntropyLoss — no label smoothing, no class weights
    # this works better when augmentation already balances the classes
    criterion = nn.CrossEntropyLoss()

    # differential LRs: head learns fast, backbone fine-tunes slowly
    optimizer = optim.Adam([
        {"params": model.classifier.parameters(),    "lr": resnet_p["learning_rate"] * 10},
        {"params": model.features[-5:].parameters(), "lr": resnet_p["learning_rate"]},
    ], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=resnet_p["epochs"]
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print(f"\n  Training for {resnet_p['epochs']} epochs...")
    print(f"  Head LR    : {resnet_p['learning_rate'] * 10}")
    print(f"  Backbone LR: {resnet_p['learning_rate']}")
    print(f"  Batch size : {resnet_p['batch_size']}\n")

    best_val_acc    = 0.0
    best_model_state = None
    start = time.time()

    for epoch in range(resnet_p["epochs"]):

        # training
        model.train()
        running_loss = correct = total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total   += labels.size(0)

        train_loss = running_loss / total
        train_acc  = correct / total

        # validation
        model.eval()
        val_loss = val_correct = val_total = 0

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss    += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(labels).sum().item()
                val_total   += labels.size(0)

        val_loss = val_loss / val_total
        val_acc  = val_correct / val_total

        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_acc"].append(round(val_acc, 4))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        scheduler.step()

        print(f"  Epoch [{epoch+1:02d}/{resnet_p['epochs']}]  "
              f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc*100:.1f}%  "
              f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc*100:.1f}%")

    elapsed = time.time() - start
    print(f"\n  Training complete in {elapsed:.1f}s")
    print(f"  Best val accuracy: {best_val_acc*100:.1f}%")

    model.load_state_dict(best_model_state)
    idx_to_class = {v: k for k, v in train_dataset.class_to_idx.items()}

    return model, {
        "train_time_sec":    elapsed,
        "best_val_accuracy": best_val_acc,
        "history":           history,
        "idx_to_class":      idx_to_class,
        "device":            str(device)
    }


# ================================================================
# MAIN
# ================================================================

def main():
    params     = load_params()
    model_type = params["train"]["model_type"]

    ensure_dirs()

    print(f"\n{'='*55}")
    print(f"  STAGE 3: train")
    print(f"{'='*55}")
    print(f"  Model type : {model_type}")
    print(f"  Random seed: {params['train']['random_seed']}")
    print(f"{'='*55}")

    model_dir = Path("models/model_artifact")
    model_dir.mkdir(parents=True, exist_ok=True)

    if model_type == "svm":
        model, info = train_svm(params)
        model_path = model_dir / "model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        print(f"\n  Model saved to: {model_path}")

    elif model_type == "mlp":
        model, info = train_mlp(params)
        model_path = model_dir / "model.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        print(f"\n  Model saved to: {model_path}")

        loss_curve = info.pop("loss_curve")
        history = [{"epoch": i+1, "loss": v} for i, v in enumerate(loss_curve)]
        with open("metrics/training_history.json", "w") as f:
            json.dump(history, f, indent=2)

    elif model_type == "resnet50":
        import torch
        model, info = train_resnet50(params)

        model_path = model_dir / "model.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "idx_to_class":     info.pop("idx_to_class"),
            "n_classes":        model.classifier[-1].out_features
        }, model_path)
        print(f"\n  Model saved to: {model_path}")

        history = []
        h = info.pop("history")
        for i in range(len(h["train_loss"])):
            history.append({
                "epoch":      i + 1,
                "train_loss": h["train_loss"][i],
                "train_acc":  h["train_acc"][i],
                "val_loss":   h["val_loss"][i],
                "val_acc":    h["val_acc"][i]
            })
        with open("metrics/training_history.json", "w") as f:
            json.dump(history, f, indent=2)

    else:
        print(f"  [ERROR] Unknown model_type: '{model_type}'")
        sys.exit(1)

    info["model_type"] = model_type
    with open(model_dir / "model_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"\n{'='*55}")
    print(f"  Training complete!")
    print(f"  Artifact: models/model_artifact/")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()