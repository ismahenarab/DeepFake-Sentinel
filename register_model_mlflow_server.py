
import os
import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch

from torchvision import models
from mlflow.tracking import MlflowClient

# ==========================================
# CONFIGURATION DU SERVEUR MLFLOW
# ==========================================

CHECKPOINT_PATH = "deepfake_sentinel_final.pth"
MODEL_NAME = "DeepFakeSentinel"
EXPERIMENT_NAME = "DeepFake_Sentinel_Docker"

TRACKING_URI = "http://localhost:5000"

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(CHECKPOINT_PATH)

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

# Cette expérience sera créée par le serveur.
experiment = mlflow.set_experiment(EXPERIMENT_NAME)

print("Experiment:", experiment.name)
print("Artifact location:", experiment.artifact_location)

if experiment.artifact_location.startswith("file:"):
    raise RuntimeError(
        "Stockage local détecté. Arrêt pour éviter "
        "un nouvel artefact inaccessible depuis Docker."
    )

# ==========================================
# CHARGEMENT DU CHECKPOINT ORIGINAL
# ==========================================

device = torch.device("cpu")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

if checkpoint.get("architecture") != "ResNet50":
    raise ValueError("Architecture incorrecte.")

if checkpoint.get("class_mapping") != {"REAL": 0, "FAKE": 1}:
    raise ValueError("Mapping des classes incorrect.")

threshold = float(checkpoint["best_threshold"])

# ==========================================
# RECONSTRUCTION DU RESNET50
# ==========================================

model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

# ==========================================
# ENREGISTREMENT SUR LE SERVEUR MLFLOW
# ==========================================

with mlflow.start_run(
    experiment_id=experiment.experiment_id,
    run_name="ResNet50_Docker_Registration"
) as run:

    mlflow.log_params({
        "architecture": "ResNet50",
        "num_classes": 2,
        "image_size": 224,
        "threshold": threshold,
        "device": "cpu",
        "class_REAL": 0,
        "class_FAKE": 1,
        "source": "original_checkpoint"
    })

    mlflow.log_artifact(
        CHECKPOINT_PATH,
        artifact_path="original_checkpoint"
    )

    model_info = mlflow.pytorch.log_model(
        pytorch_model=model,
        name="resnet50",
        registered_model_name=MODEL_NAME,
        serialization_format="pickle"
    )

    print("Run ID:", run.info.run_id)
    print("Model URI:", model_info.model_uri)

# ==========================================
# VERIFICATION
# ==========================================

client = MlflowClient()

versions = client.search_model_versions(
    f"name='{MODEL_NAME}'"
)

for version in sorted(versions, key=lambda v: int(v.version)):
    print(
        "Version:", version.version,
        "| Status:", version.status,
        "| Source:", version.source
    )

print("Threshold preserved:", threshold)
print("Registration completed.")
