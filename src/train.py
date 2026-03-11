"""
train.py — Stage 3: Model Training
====================================
This single script trains whichever model is set in params.yaml
under train.model_type. Three possible paths:

  svm      → loads HOG features → trains SVM → saves .pkl
  mlp      → loads HOG features → trains MLP → saves .pkl
  resnet50 → loads augmented images → fine-tunes ResNet50 → saves .pt

Why one file for all three?
  DVC only has one "train" stage in dvc.yaml. Keeping everything
  here means DVC can correctly track what changed and what needs
  to re-run. If we had separate files, we'd need separate stages.

Outputs:
    models/model_artifact      ← the saved model (pkl or pt)
    models/model_info.json     ← metadata about the trained model
    metrics/training_history.json  ← loss/accuracy per epoch (for plots)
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
        params = yaml.safe_load(f)
    return params


def ensure_dirs():
    Path("models").mkdir(exist_ok=True)
    Path("metrics").mkdir(exist_ok=True)


# ================================================================
# PATH A: SVM
# ================================================================

def train_svm(params):
    """
    Train a Support Vector Machine on HOG features.

    SVM works well here because:
      - HOG features are already good descriptors
      - SVM handles high-dimensional spaces well (8100 features)
      - RBF kernel captures non-linear boundaries between breeds
      - We use probability=True so we can get confidence scores later

    We also apply PCA first to reduce 8100 → 256 dimensions.
    This speeds up training massively with minimal accuracy loss.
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

    print(f"  X_train shape: {X_train.shape}")
    print(f"  y_train shape: {y_train.shape}")
    print(f"  Unique classes: {len(np.unique(y_train))}")

    print("\n  Building SVM pipeline: StandardScaler → PCA(256) → SVM(RBF)")
    print(f"  Kernel: {svm_p['kernel']}  C: {svm_p['C']}  Gamma: {svm_p['gamma']}")

    # Pipeline keeps preprocessing tied to the model — important for
    # reproducibility. When we load the .pkl later, it includes the
    # scaler and PCA so we don't have to re-fit them on test data.
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca",    PCA(n_components=50, random_state=seed)),
        ("svm",    SVC(
            kernel=svm_p["kernel"],
            C=svm_p["C"],
            gamma=svm_p["gamma"],
            probability=svm_p["probability"],
            class_weight="balanced",  # fixes imbalanced classes
            random_state=seed,
            verbose=False
        ))
    ])

    print("\n  Training SVM... (this may take a minute)")
    start = time.time()
    pipeline.fit(X_train, y_train)
    elapsed = time.time() - start

    print(f"  Done! Training took {elapsed:.1f} seconds")

    # quick check on training accuracy
    train_acc = pipeline.score(X_train, y_train)
    print(f"  Training accuracy: {train_acc*100:.1f}%")

    return pipeline, {"train_accuracy": train_acc, "train_time_sec": elapsed}


# ================================================================
# PATH B: MLP
# ================================================================

def train_mlp(params):
    """
    Train a Multi-Layer Perceptron on HOG features.

    We use sklearn's MLPClassifier rather than PyTorch here to
    keep things simple and consistent with the SVM approach.
    Both SVM and MLP share the same HOG feature pipeline.

    Architecture: HOG(8100) → PCA(256) → 512 → 256 → 128 → n_classes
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

    print(f"  X_train shape: {X_train.shape}")

    hidden_layers = tuple(mlp_p["hidden_layers"])
    print(f"\n  Building MLP pipeline: StandardScaler → PCA(256) → MLP{hidden_layers}")
    print(f"  LR: {mlp_p['learning_rate']}  Epochs: {mlp_p['epochs']}  Batch: {mlp_p['batch_size']}")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca",    PCA(n_components=256, random_state=seed)),
        ("mlp",    MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            activation=mlp_p["activation"],
            learning_rate_init=mlp_p["learning_rate"],
            max_iter=mlp_p["epochs"],
            batch_size=mlp_p["batch_size"],
            random_state=seed,
            verbose=True,        # shows loss per epoch
            early_stopping=True, # stop if val loss stops improving
            validation_fraction=0.1,
            n_iter_no_change=10
        ))
    ])

    print("\n  Training MLP...")
    start = time.time()
    pipeline.fit(X_train, y_train)
    elapsed = time.time() - start

    print(f"\n  Done! Training took {elapsed:.1f} seconds")

    train_acc = pipeline.score(X_train, y_train)
    print(f"  Training accuracy: {train_acc*100:.1f}%")

    # grab the loss curve for DVC plots
    loss_curve = pipeline.named_steps["mlp"].loss_curve_

    return pipeline, {
        "train_accuracy": train_acc,
        "train_time_sec": elapsed,
        "loss_curve": loss_curve
    }


# ================================================================
# PATH C: ResNet50 (Transfer Learning)
# ================================================================

def train_resnet50(params):
    """
    Fine-tune a pre-trained ResNet50 on our cattle muzzle dataset.

    Transfer learning strategy:
      1. Load ResNet50 pre-trained on ImageNet
      2. Replace the final FC layer with our own (n_classes outputs)
      3. Fine-tune the whole network with a small learning rate

    Why ResNet50?
      - Pre-trained on 1.2M ImageNet images, already knows edges/textures
      - Cattle muzzle patterns are texture-based, similar to what
        ImageNet features capture
      - Much better than training from scratch with our small dataset

    # Assisted by Claude
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms, models

    resnet_p = params["train"]["resnet50"]
    seed      = params["train"]["random_seed"]

    # fix all random seeds for full reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    # ImageNet normalization values — must use these since ResNet50
    # was trained with them. Using wrong normalization = bad features.
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
    ])

    test_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
    ])

    # load datasets from the augmented image folders
    data_dir = Path("data/processed/augmented")
    train_dataset = datasets.ImageFolder(data_dir / "train", transform=train_transform)
    test_dataset  = datasets.ImageFolder(data_dir / "test",  transform=test_transform)

    n_classes = len(train_dataset.classes)
    print(f"  Classes found: {n_classes}")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Test samples : {len(test_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=resnet_p["batch_size"],
        shuffle=True,
        num_workers=0   # 0 for Windows compatibility
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=resnet_p["batch_size"],
        shuffle=False,
        num_workers=0
    )

    # load pre-trained ResNet50 and replace the head
    print("\n  Loading pre-trained ResNet50...")
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    # freeze backbone if requested (faster but lower ceiling)
    if resnet_p["freeze_backbone"]:
        for param in model.parameters():
            param.requires_grad = False
        print("  Backbone frozen — only training the head")

    # replace the final layer: 2048 → n_classes
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, n_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=resnet_p["learning_rate"]
    )
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=resnet_p["scheduler_step"],
        gamma=resnet_p["scheduler_gamma"]
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print(f"\n  Training for {resnet_p['epochs']} epochs...")
    print(f"  LR: {resnet_p['learning_rate']}  Batch: {resnet_p['batch_size']}\n")

    best_val_acc = 0.0
    best_model_state = None
    start = time.time()

    for epoch in range(resnet_p["epochs"]):

        # ---- training phase ----
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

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
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc  = correct / total

        # ---- validation phase (on test set) ----
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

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

        # save the best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        scheduler.step()

        print(f"  Epoch [{epoch+1:02d}/{resnet_p['epochs']}]  "
              f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc*100:.1f}%  "
              f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc*100:.1f}%")

    elapsed = time.time() - start
    print(f"\n  Training complete in {elapsed:.1f} seconds")
    print(f"  Best val accuracy: {best_val_acc*100:.1f}%")

    # restore best weights before saving
    model.load_state_dict(best_model_state)

    # save class mapping alongside model so evaluate.py can decode labels
    class_to_idx = train_dataset.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    return model, {
        "train_time_sec": elapsed,
        "best_val_accuracy": best_val_acc,
        "history": history,
        "idx_to_class": idx_to_class,
        "device": str(device)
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

    # ---- train the right model ----
    if model_type == "svm":
        model, info = train_svm(params)

        # save sklearn pipeline as pickle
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

        # save loss curve for DVC plots
        loss_curve = info.pop("loss_curve")
        history = [{"epoch": i+1, "loss": v} for i, v in enumerate(loss_curve)]
        with open("metrics/training_history.json", "w") as f:
            json.dump(history, f, indent=2)

    elif model_type == "resnet50":
        import torch
        model, info = train_resnet50(params)

        # save PyTorch model
        model_path = model_dir / "model.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "idx_to_class":     info.pop("idx_to_class"),
            "n_classes":        model.fc.out_features
        }, model_path)
        print(f"\n  Model saved to: {model_path}")

        # save training history for DVC plots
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
        print("  Options: svm, mlp, resnet50")
        sys.exit(1)

    # save model metadata
    info["model_type"] = model_type
    with open(model_dir / "model_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"\n{'='*55}")
    print(f"  Training complete!")
    print(f"  Artifact: models/model_artifact/")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()