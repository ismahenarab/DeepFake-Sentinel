
import json
import sys
from pathlib import Path

import mlflow
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    Path(sys.argv[1]).resolve()
    if len(sys.argv) > 1
    else ROOT / "deepfake_sentinel_final.pth"
)

TEST_DIR = ROOT / "data" / "deepfake_face_crops" / "test"
OUTPUT_DIR = ROOT / "models"
OUTPUT_DIR.mkdir(exist_ok=True)

METRICS_PATH = OUTPUT_DIR / "test_metrics.json"

IMAGE_SIZE = 224
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRACKING_URI = "http://localhost:5000"
EXPERIMENT_NAME = "DeepFakeSentinel-MLOps"

print("Device :", DEVICE)
print("Modèle :", MODEL_PATH)
print("Test dataset :", TEST_DIR)


# ============================================================
# DATASET
# ============================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=transform
)

assert test_dataset.classes == ["0", "1"], (
    "Les classes attendues sont 0=REAL et 1=FAKE"
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Images de test :", len(test_dataset))


# ============================================================
# LOAD MODEL
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model = model.to(DEVICE)
model.eval()

threshold = float(checkpoint.get("best_threshold", 0.5))

print("Seuil utilisé :", threshold)


# ============================================================
# PREDICTIONS
# ============================================================

y_true = []
y_prob = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)

        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)[:, 1]

        y_true.extend(labels.numpy().tolist())
        y_prob.extend(probabilities.cpu().numpy().tolist())

y_pred = [
    1 if probability >= threshold else 0
    for probability in y_prob
]


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(y_true, y_pred)
balanced_accuracy = balanced_accuracy_score(y_true, y_pred)

precision_fake = precision_score(
    y_true, y_pred, pos_label=1, zero_division=0
)

recall_fake = recall_score(
    y_true, y_pred, pos_label=1, zero_division=0
)

f1_fake = f1_score(
    y_true, y_pred, pos_label=1, zero_division=0
)

precision_real = precision_score(
    y_true, y_pred, pos_label=0, zero_division=0
)

recall_real = recall_score(
    y_true, y_pred, pos_label=0, zero_division=0
)

f1_real = f1_score(
    y_true, y_pred, pos_label=0, zero_division=0
)

roc_auc = roc_auc_score(y_true, y_prob)

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
).ravel()

metrics = {
    "test_accuracy": float(accuracy),
    "test_balanced_accuracy": float(balanced_accuracy),
    "test_roc_auc": float(roc_auc),
    "test_precision_fake": float(precision_fake),
    "test_recall_fake": float(recall_fake),
    "test_f1_fake": float(f1_fake),
    "test_precision_real": float(precision_real),
    "test_recall_real": float(recall_real),
    "test_f1_real": float(f1_real),
    "test_true_negative": int(tn),
    "test_false_positive": int(fp),
    "test_false_negative": int(fn),
    "test_true_positive": int(tp),
    "test_threshold": float(threshold),
    "test_images": int(len(y_true)),
}


# ============================================================
# SAVE METRICS
# ============================================================

with open(METRICS_PATH, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print("\n=== TEST METRICS ===")
for name, value in metrics.items():
    print(f"{name}: {value}")


# ============================================================
# MLFLOW TRACKING
# ============================================================

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

with mlflow.start_run(run_name="test-evaluation"):
    mlflow.log_param("architecture", "ResNet50")
    mlflow.log_param("dataset", "FaceForensics++ C23")
    mlflow.log_param("image_size", IMAGE_SIZE)
    mlflow.log_param("threshold", threshold)
    mlflow.log_param("model_path", str(MODEL_PATH))

    mlflow.log_metrics({
        key: value
        for key, value in metrics.items()
        if isinstance(value, (int, float))
    })

    mlflow.log_artifact(str(METRICS_PATH))

print("\nÉvaluation terminée.")
print("Métriques sauvegardées :", METRICS_PATH)
