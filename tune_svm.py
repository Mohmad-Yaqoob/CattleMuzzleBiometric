"""
tune_svm.py — Quick SVM hyperparameter search
Run this once to find the best settings, then update params.yaml
"""
import numpy as np
import json
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score

# load features
features_dir = Path("data/processed/features")
X_train = np.load(features_dir / "X_train.npy")
y_train = np.load(features_dir / "y_train.npy")

with open(features_dir / "classes.json") as f:
    classes = json.load(f)

print(f"X_train: {X_train.shape}, Classes: {len(classes)}")
print("\nSearching best PCA components + C value...\n")

best_score = 0
best_config = {}

# try different PCA sizes and C values
for n_components in [50, 100, 150]:
    for C in [1.0, 10.0, 100.0]:
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("pca",    PCA(n_components=n_components, random_state=42)),
            ("svm",    SVC(
                kernel="rbf",
                C=C,
                gamma="scale",
                class_weight="balanced",
                probability=False,
                random_state=42
            ))
        ])

        # 3-fold stratified cross-validation on training data
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = cross_val_score(
            pipeline, X_train, y_train,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1
        )
        mean_f1 = scores.mean()
        print(f"  PCA={n_components:3d}  C={C:6.1f}  → CV Macro F1: {mean_f1:.4f} (±{scores.std():.4f})")

        if mean_f1 > best_score:
            best_score = mean_f1
            best_config = {"n_components": n_components, "C": C}

print(f"\n{'='*45}")
print(f"  Best config: PCA={best_config['n_components']}  C={best_config['C']}")
print(f"  Best CV Macro F1: {best_score:.4f}")
print(f"{'='*45}")
print(f"\nUpdate params.yaml:")
print(f"  svm:")
print(f"    C: {best_config['C']}")
print(f"\nAnd update train.py PCA n_components to: {best_config['n_components']}")