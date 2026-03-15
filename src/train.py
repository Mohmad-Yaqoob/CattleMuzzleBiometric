# Assisted by ChatGPT
# Pipeline design, backbone selection logic, and branching implemented by Ajaz Hussain

import os
import yaml
import numpy as np
import joblib
import json

from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader

FEATURE_DIR = "features"
MODEL_DIR = "models"

# CNN uses v2 (augmented), classical models use v1 features
TRAIN_DIR_CNN = "data/processed_v2/train"

with open("params.yaml") as f:
    params = yaml.safe_load(f)

MODEL_TYPE = params["training"]["model"]
BACKBONE = params["training"]["backbone"]
C = params["training"]["svm_c"]
KERNEL = params["training"]["svm_kernel"]
MLP_HIDDEN = tuple(params["training"]["mlp_hidden"])
MLP_MAX_ITER = params["training"]["mlp_max_iter"]
EPOCHS = params["training"]["epochs"]
LR = params["training"]["lr"]
BATCH_SIZE = params["training"]["batch_size"]
FREEZE = params["training"]["freeze_layers"]
IMAGE_SIZE = params["image_size"]


def train_svm(X, y):
    print("Training SVM...")
    svm = SVC(C=C, kernel=KERNEL, gamma="scale", probability=True)
    svm.fit(X, y)
    joblib.dump(svm, os.path.join(MODEL_DIR, "svm_model.pkl"))
    print("SVM saved.")


def train_mlp(X, y):
    print("Training MLP...")
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    mlp = MLPClassifier(
        hidden_layer_sizes=MLP_HIDDEN,
        max_iter=MLP_MAX_ITER,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42
    )
    mlp.fit(X, y_encoded)

    joblib.dump({"model": mlp, "label_encoder": le},
                os.path.join(MODEL_DIR, "mlp_model.pkl"))
    print("MLP saved.")


def build_model(backbone, num_classes, freeze):
    """Build and return the chosen pretrained model with a custom head."""

    if backbone == "efficientnet_b0":
        print("Backbone: EfficientNet-B0")
        model = models.efficientnet_b0(weights="IMAGENET1K_V1")
        if freeze:
            for param in model.parameters():
                param.requires_grad = False
        # Unfreeze last 4 feature blocks
        for param in model.features[-4:].parameters():
            param.requires_grad = True
        # Replace classifier head
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        # Param groups: head 10x LR, fine-tune layers 1x LR
        optimizer_params = [
            {"params": model.classifier.parameters(), "lr": LR * 10},
            {"params": model.features[-4:].parameters(), "lr": LR},
        ]

    elif backbone == "resnet50":
        print("Backbone: ResNet50")
        model = models.resnet50(weights="IMAGENET1K_V1")
        if freeze:
            for param in model.parameters():
                param.requires_grad = False
        # Unfreeze last residual block (layer4)
        for param in model.layer4.parameters():
            param.requires_grad = True
        for param in model.layer3.parameters():
            param.requires_grad = True
        # Replace FC head
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        optimizer_params = [
            {"params": model.fc.parameters(), "lr": LR * 10},
            {"params": model.layer4.parameters(), "lr": LR},
            {"params": model.layer3.parameters(), "lr": LR * 0.5},
        ]

    elif backbone == "mobilenet_v2":
        print("Backbone: MobileNetV2")
        model = models.mobilenet_v2(weights="IMAGENET1K_V1")
        if freeze:
            for param in model.parameters():
                param.requires_grad = False
        for param in model.features[-5:].parameters():
            param.requires_grad = True
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
        optimizer_params = [
            {"params": model.classifier.parameters(), "lr": LR * 10},
            {"params": model.features[-5:].parameters(), "lr": LR},
        ]

    else:
        raise ValueError(
            f"Unknown backbone: {backbone}. Choose from: efficientnet_b0, resnet50, mobilenet_v2")

    return model, optimizer_params


def train_cnn():
    print(f"Training CNN ({BACKBONE}) on augmented v2 dataset...")

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.1),
        transforms.RandomRotation(20),
        transforms.ColorJitter(
            brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),
        transforms.RandomAffine(
            degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    dataset = datasets.ImageFolder(TRAIN_DIR_CNN, transform=train_transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE,
                        shuffle=True, num_workers=0)

    num_classes = len(dataset.classes)
    print(f"Number of classes: {num_classes}")
    print(f"Training samples: {len(dataset)}")

    # Save class mapping for evaluation
    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}
    with open(os.path.join(MODEL_DIR, "class_mapping.json"), "w") as f:
        json.dump(idx_to_class, f)

    model, optimizer_params = build_model(BACKBONE, num_classes, FREEZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(optimizer_params)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc = 0.0
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        acc = 100. * correct / total
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(),
                       os.path.join(MODEL_DIR, "cnn_model.pth"))

        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {total_loss/len(loader):.4f} "
              f"| Train Acc: {acc:.2f}% | Best: {best_acc:.2f}%")

    print(f"CNN saved (best train acc: {best_acc:.2f}%).")


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    if MODEL_TYPE == "svm":
        X = np.load(os.path.join(FEATURE_DIR, "X_train.npy"))
        y = np.load(os.path.join(FEATURE_DIR, "y_train.npy"))
        train_svm(X, y)

    elif MODEL_TYPE == "mlp":
        X = np.load(os.path.join(FEATURE_DIR, "X_train.npy"))
        y = np.load(os.path.join(FEATURE_DIR, "y_train.npy"))
        train_mlp(X, y)

    elif MODEL_TYPE == "cnn":
        train_cnn()

    else:
        raise ValueError(
            f"Unknown model type: {MODEL_TYPE}. Choose from: svm, mlp, cnn")


if __name__ == "__main__":
    main()
