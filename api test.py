
from fastapi import FastAPI, UploadFile, File, HTTPException
from facenet_pytorch import MTCNN
from torchvision import models, transforms
from PIL import Image
import torch
import torch.nn as nn
import cv2
import numpy as np
import tempfile
import os

app = FastAPI(
    title="DeepFake Sentinel API",
    version="2.0"
)

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.78
NUM_FRAMES = 5

# Chargement du modèle ResNet50
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)

checkpoint = torch.load(
    "/app/deepfake_sentinel_final.pth",
    map_location=device,
    weights_only=False
)

state_dict = checkpoint.get("model_state_dict", checkpoint)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

# Détection des visages avec MTCNN
mtcnn = MTCNN(
    image_size=160,
    keep_all=True,
    post_process=False,
    device=device
)

# Prétraitement identique à l'entraînement
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


@app.get("/")
def home():
    return {
        "message": "DeepFake Sentinel API is running",
        "model": "ResNet50",
        "input": "Video",
        "version": "2.0"
    }


@app.post("/predict-video")
async def predict_video(file: UploadFile = File(...)):

    allowed_extensions = [".mp4", ".avi", ".mov"]

    extension = os.path.splitext(file.filename or "")[1].lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Format vidéo non supporté"
        )

    temp_path = None
    cap = None

    try:
        # Sauvegarder temporairement la vidéo
        video_bytes = await file.read()

        if not video_bytes:
            raise HTTPException(
                status_code=400,
                detail="Fichier vidéo vide"
            )

        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False
        ) as temp:
            temp.write(video_bytes)
            temp_path = temp.name

        # Ouvrir la vidéo
        cap = cv2.VideoCapture(temp_path)

        if not cap.isOpened():
            raise HTTPException(
                status_code=400,
                detail="Impossible de lire cette vidéo"
            )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            raise HTTPException(
                status_code=400,
                detail="Vidéo invalide ou vide"
            )

        # Sélectionner 5 frames uniformément
        frame_indices = np.linspace(
            0,
            total_frames - 1,
            NUM_FRAMES,
            dtype=int
        )

        fake_probabilities = []
        processed_frames = 0
        detected_faces = 0

        # Analyse des frames
        for frame_index in frame_indices:

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            success, frame = cap.read()

            if not success:
                continue

            # BGR vers RGB
            frame_rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Détection et extraction des visages
            faces = mtcnn(frame_rgb)

            if faces is None:
                continue

            if faces.ndim == 3:
                faces = faces.unsqueeze(0)

            processed_frames += 1

            # Prédiction de chaque visage
            for face in faces:

                face_array = (
                    face.permute(1, 2, 0)
                    .cpu()
                    .numpy()
                    .clip(0, 255)
                    .astype(np.uint8)
                )

                face_image = Image.fromarray(face_array)

                input_tensor = transform(
                    face_image
                ).unsqueeze(0).to(device)

                with torch.inference_mode():
                    outputs = model(input_tensor)
                    probabilities = torch.softmax(
                        outputs,
                        dim=1
                    )

                fake_probability = probabilities[0, 1].item()

                fake_probabilities.append(fake_probability)
                detected_faces += 1

        # Vérifier les visages détectés
        if not fake_probabilities:
            raise HTTPException(
                status_code=422,
                detail="Aucun visage détecté dans la vidéo"
            )

        # Mean Pooling
        mean_fake_probability = float(
            np.mean(fake_probabilities)
        )

        prediction = (
            "FAKE"
            if mean_fake_probability >= THRESHOLD
            else "REAL"
        )

        return {
            "filename": file.filename,
            "prediction": prediction,
            "fake_probability": round(
                mean_fake_probability * 100, 2
            ),
            "real_probability": round(
                (1 - mean_fake_probability) * 100, 2
            ),
            "threshold": THRESHOLD,
            "total_frames": total_frames,
            "sampled_frames": NUM_FRAMES,
            "processed_frames": processed_frames,
            "detected_faces": detected_faces,
            "aggregation": "Mean Pooling"
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:
        if cap is not None:
            cap.release()

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
