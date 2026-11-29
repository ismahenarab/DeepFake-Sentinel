
import mlflow
import torch

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_registry_uri("sqlite:///mlflow.db")

MODEL_URI = "models:/DeepFakeSentinel/1"

print("Chargement du modèle depuis MLflow...")

model = mlflow.pytorch.load_model(MODEL_URI)

model.eval()

# Test technique sur une entrée factice
x = torch.zeros(1, 3, 224, 224)

with torch.no_grad():
    output = model(x)

print("\nModèle chargé avec succès !")
print("Input shape :", tuple(x.shape))
print("Output shape :", tuple(output.shape))
print("Output :", output)
