
import os
import yaml
import copy
import json
import torch
import torch.nn as nn

from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from sklearn.metrics import f1_score, accuracy_score


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "deepfake_face_crops"
PARAMS_FILE = ROOT / "params.yaml"
OUTPUT_DIR = ROOT / "models"
OUTPUT_DIR.mkdir(exist_ok=True)

with open(PARAMS_FILE, "r", encoding="utf-8") as f:
    params = yaml.safe_load(f)

BATCH_SIZE = params["training"]["batch_size"]
HEAD_EPOCHS = params["training"]["head_epochs"]
FINETUNE_EPOCHS = params["training"]["finetune_epochs"]
WEIGHT_DECAY = params["training"]["weight_decay"]

HEAD_LR = params["training"]["head_learning_rate"]
LAYER4_LR = params["training"]["layer4_learning_rate"]
FC_LR = params["training"]["fc_learning_rate"]

IMAGE_SIZE = params["model"]["image_size"]
NUM_CLASSES = params["model"]["num_classes"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device :", DEVICE)
print("Dataset :", DATA_DIR)


# ============================================================
# TRANSFORMATIONS
# ============================================================

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

val_test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])


# ============================================================
# DATASETS
# ============================================================

train_dataset = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    DATA_DIR / "validation",
    transform=val_test_transform
)

test_dataset = datasets.ImageFolder(
    DATA_DIR / "test",
    transform=val_test_transform
)

print("Classes :", train_dataset.classes)
print("Train :", len(train_dataset))
print("Validation :", len(val_dataset))
print("Test :", len(test_dataset))

assert train_dataset.classes == ["0", "1"], (
    "Les classes doivent être 0=REAL et 1=FAKE"
)


# ============================================================
# WEIGHTED SAMPLER
# ============================================================

labels = torch.tensor(train_dataset.targets)
class_counts = torch.bincount(labels, minlength=NUM_CLASSES)

class_weights = 1.0 / class_counts.float()
sample_weights = class_weights[labels]

sampler = WeightedRandomSampler(
    weights=sample_weights.double(),
    num_samples=len(sample_weights),
    replacement=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# MODEL
# ============================================================

weights = models.ResNet50_Weights.DEFAULT

model = models.resnet50(weights=weights)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

best_f1 = 0.0
best_threshold = 0.5
best_state = copy.deepcopy(model.state_dict())


# ============================================================
# VALIDATION
# ============================================================

def evaluate(model, loader):
    model.eval()

    all_labels = []
    all_probabilities = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)

            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)[:, 1]

            all_labels.extend(labels.numpy().tolist())
            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

    best_score = 0.0
    threshold_selected = 0.5
    best_predictions = None

    for threshold in [x / 100 for x in range(20, 81)]:
        predictions = [
            1 if p >= threshold else 0
            for p in all_probabilities
        ]

        score = f1_score(
            all_labels,
            predictions,
            pos_label=1,
            zero_division=0
        )

        if score > best_score:
            best_score = score
            threshold_selected = threshold
            best_predictions = predictions

    accuracy = accuracy_score(all_labels, best_predictions)

    return best_score, accuracy, threshold_selected


# ============================================================
# TRAINING FUNCTION
# ============================================================

def train_one_phase(epochs, optimizer, phase_name):
    global best_f1, best_threshold, best_state

    for epoch in range(epochs):
        model.train()

        running_loss = 0.0
        total = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            total += images.size(0)

        train_loss = running_loss / total

        val_f1, val_accuracy, threshold = evaluate(
            model,
            val_loader
        )

        print(
            f"{phase_name} | Epoch {epoch + 1}/{epochs} "
            f"| Loss={train_loss:.4f} "
            f"| Val F1={val_f1:.4f} "
            f"| Val Accuracy={val_accuracy:.4f} "
            f"| Threshold={threshold:.2f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_threshold = threshold
            best_state = copy.deepcopy(model.state_dict())

            checkpoint = {
                "model_state_dict": best_state,
                "best_threshold": float(best_threshold),
                "architecture": "ResNet50",
                "num_classes": NUM_CLASSES,
                "class_mapping": {
                    "REAL": 0,
                    "FAKE": 1
                }
            }

            torch.save(
                checkpoint,
                OUTPUT_DIR / "deepfake_sentinel_final.pth"
            )

            print("Meilleur modèle sauvegardé !")


# ============================================================
# PHASE 1: TRAIN FC
# ============================================================

print("\n=== PHASE 1: TRAIN FC ===")

for param in model.parameters():
    param.requires_grad = False

for param in model.fc.parameters():
    param.requires_grad = True

optimizer = torch.optim.AdamW(
    model.fc.parameters(),
    lr=HEAD_LR,
    weight_decay=WEIGHT_DECAY
)

train_one_phase(
    HEAD_EPOCHS,
    optimizer,
    "FC"
)


# ============================================================
# PHASE 2: FINE-TUNING LAYER4 + FC
# ============================================================

print("\n=== PHASE 2: FINE-TUNING ===")

for param in model.parameters():
    param.requires_grad = False

for param in model.layer4.parameters():
    param.requires_grad = True

for param in model.fc.parameters():
    param.requires_grad = True

optimizer = torch.optim.AdamW(
    [
        {
            "params": model.layer4.parameters(),
            "lr": LAYER4_LR
        },
        {
            "params": model.fc.parameters(),
            "lr": FC_LR
        }
    ],
    weight_decay=WEIGHT_DECAY
)

train_one_phase(
    FINETUNE_EPOCHS,
    optimizer,
    "Fine-tuning"
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.load_state_dict(best_state)

final_checkpoint = {
    "model_state_dict": best_state,
    "best_threshold": float(best_threshold),
    "architecture": "ResNet50",
    "num_classes": NUM_CLASSES,
    "class_mapping": {
        "REAL": 0,
        "FAKE": 1
    }
}

torch.save(
    final_checkpoint,
    OUTPUT_DIR / "deepfake_sentinel_final.pth"
)

metrics = {
    "best_validation_f1": float(best_f1),
    "best_threshold": float(best_threshold),
    "device": str(DEVICE)
}

with open(
    OUTPUT_DIR / "metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=4)

print("\nEntraînement terminé.")
print("Meilleur F1 validation :", best_f1)
print("Seuil :", best_threshold)
print("Modèle :", OUTPUT_DIR / "deepfake_sentinel_final.pth")
