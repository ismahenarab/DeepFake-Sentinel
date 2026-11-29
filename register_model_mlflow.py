
import os
import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch

from torchvision import models
from mlflow.tracking import MlflowClient

# ==========================================
# CONFIGURATION
# ==========================================

CHECKPOINT_PATH = "deepfake_sentinel_final.pth"
MODEL_NAME = "DeepFakeSentinel"
EXPERIMENT_NAME = "DeepFake_Sentinel"

TRACKING_URI = "sqlite:///mlflow.db"

# ==========================================
# VERIFICATION
# ==========================================

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(
        f"Checkpoint introuvable : {CHECKPOINT_PATH}"
    )

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

# ==========================================
# CHARGEMENT DU CHECKPOINT
# ==========================================

device = torch.device("cpu")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

if checkpoint.get("architecture") != "ResNet50":
    raise ValueError("Architecture inattendue.")

if checkpoint.get("class_mapping") != {"REAL": 0, "FAKE": 1}:
    raise ValueError("Mapping des classes incorrect.")

# ==========================================
# RECONSTRUCTION RESNET50
# ==========================================

model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

threshold = float(checkpoint["best_threshold"])

# ==========================================
# ENREGISTREMENT MLFLOW
# ==========================================

with mlflow.start_run(
    run_name="ResNet50_Initial_Registration"
) as run:

    mlflow.log_params({
        "architecture": "ResNet50",
        "num_classes": 2,
        "image_size": 224,
        "threshold": threshold,
        "device": "cpu",
        "class_REAL": 0,
        "class_FAKE": 1
    })

    # Conserver le checkpoint original
    mlflow.log_artifact(
        CHECKPOINT_PATH,
        artifact_path="original_checkpoint"
    )

    # Enregistrer le modèle et créer sa version
    model_info = mlflow.pytorch.log_model(
    pytorch_model=model,
    name="resnet50",
    registered_model_name=MODEL_NAME,
    serialization_format="pickle"
)

    print("\nRun ID :", run.info.run_id)
    print("Model URI :", model_info.model_uri)

# ==========================================
# VERIFICATION DU MODEL REGISTRY
# ==========================================

client = MlflowClient()

registered_model = client.get_registered_model(MODEL_NAME)

print("\n================================")
print("MODEL REGISTRY")
print("================================")
print("Nom :", registered_model.name)

for version in registered_model.latest_versions:
    print("Version :", version.version)
    print("Run ID :", version.run_id)
    print("Status :", version.status)

print("\nSeuil conservé :", threshold)
print("Mapping :", checkpoint["class_mapping"])
print("\nEnregistrement terminé.")
