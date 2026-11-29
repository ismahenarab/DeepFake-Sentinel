
import io
import os
import tempfile
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn

import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient

from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
from facenet_pytorch import MTCNN
from torchvision import models, transforms


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_PATH = "/app/deepfake_sentinel_final.pth"

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://host.docker.internal:5000"
)

MLFLOW_MODEL_URI = os.getenv(
    "MLFLOW_MODEL_URI",
    "models:/DeepFakeSentinel/2"
)

MODEL_NAME = "DeepFakeSentinel"
MODEL_VERSION = "2"

MLFLOW_PREDICTIONS_EXPERIMENT = (
    "DeepFake_Sentinel_Predictions"
)

NUM_FRAMES = 5
IMAGE_SIZE = 224
THRESHOLD_DEFAULT = 0.78

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

EXPECTED_MAPPING = {
    "REAL": 0,
    "FAKE": 1
}

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. INITIALISATION FASTAPI
# ============================================================

app = FastAPI(
    title="DeepFake Sentinel API",
    description=(
        "DeepFake detection API using ResNet50, MTCNN, "
        "Mean Pooling and MLflow Model Registry."
    ),
    version="4.0.0"
)


# ============================================================
# 3. CHARGEMENT DU CHECKPOINT LOCAL
# MODE DE SECOURS
# ============================================================

def load_checkpoint_fallback():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Checkpoint introuvable : {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    if isinstance(checkpoint, dict):

        if checkpoint.get("architecture") != "ResNet50":
            raise ValueError(
                "Architecture du checkpoint incorrecte."
            )

        saved_mapping = checkpoint.get("class_mapping")

        if (
            saved_mapping is not None
            and saved_mapping != EXPECTED_MAPPING
        ):
            raise ValueError(
                f"Mapping incorrect : {saved_mapping}"
            )

        state_dict = checkpoint["model_state_dict"]

        threshold = float(
            checkpoint.get(
                "best_threshold",
                THRESHOLD_DEFAULT
            )
        )

    else:

        state_dict = checkpoint
        threshold = THRESHOLD_DEFAULT

    fallback_model = models.resnet50(
        weights=None
    )

    fallback_model.fc = nn.Linear(
        fallback_model.fc.in_features,
        2
    )

    fallback_model.load_state_dict(
        state_dict
    )

    fallback_model.to(device)
    fallback_model.eval()

    return fallback_model, threshold


# ============================================================
# 4. CHARGEMENT DU MODELE DEPUIS MLFLOW
# ============================================================

def load_model_from_mlflow():

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    mlflow.set_registry_uri(
        MLFLOW_TRACKING_URI
    )

    client = MlflowClient(
        tracking_uri=MLFLOW_TRACKING_URI
    )

    version = client.get_model_version(
        name=MODEL_NAME,
        version=MODEL_VERSION
    )

    if version.status != "READY":
        raise RuntimeError(
            f"Version MLflow non prête : {version.status}"
        )

    run = client.get_run(
        version.run_id
    )

    params = run.data.params

    if params.get("architecture") != "ResNet50":
        raise ValueError(
            "Architecture MLflow incorrecte."
        )

    if (
        params.get("class_REAL") != "0"
        or params.get("class_FAKE") != "1"
    ):
        raise ValueError(
            "Mapping des classes MLflow incorrect."
        )

    loaded_model = mlflow.pytorch.load_model(
        MLFLOW_MODEL_URI,
        map_location=device
    )

    loaded_model.to(device)
    loaded_model.eval()

    threshold = float(
        params.get(
            "threshold",
            THRESHOLD_DEFAULT
        )
    )

    return loaded_model, threshold


# ============================================================
# 5. INITIALISATION DU MODELE
# PRIORITE MLFLOW / SECOURS CHECKPOINT
# ============================================================

MODEL_SOURCE = "unknown"
THRESHOLD = THRESHOLD_DEFAULT

try:

    print("=" * 60)
    print("DEEPFAKE SENTINEL - MLFLOW MODEL LOADING")
    print("=" * 60)

    print("Tracking URI:", MLFLOW_TRACKING_URI)
    print("Model URI:", MLFLOW_MODEL_URI)

    model, THRESHOLD = load_model_from_mlflow()

    MODEL_SOURCE = (
        f"MLflow Model Registry - "
        f"{MODEL_NAME} v{MODEL_VERSION}"
    )

    print("MLflow model loaded successfully.")
    print("Model source:", MODEL_SOURCE)
    print("Threshold:", THRESHOLD)

except Exception as error:

    print("=" * 60)
    print("MLFLOW MODEL LOADING FAILED")
    print("=" * 60)

    print("Error:", str(error))
    print("Loading local checkpoint fallback...")

    model, THRESHOLD = load_checkpoint_fallback()

    MODEL_SOURCE = "Local checkpoint fallback"

    print("Checkpoint loaded successfully.")
    print("Threshold:", THRESHOLD)


# ============================================================
# 6. INITIALISATION MTCNN
# ============================================================

mtcnn = MTCNN(
    keep_all=True,
    device=device,
    post_process=False
)


# ============================================================
# 7. TRANSFORMATIONS RESNET50
# ============================================================

transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])


# ============================================================
# 8. MLFLOW TRACKING DES PREDICTIONS
# ============================================================

def log_video_prediction(
    result: Dict[str, Any],
    filename: str
) -> Optional[str]:

    run_id = None
    client = None

    try:

        mlflow.set_tracking_uri(
            MLFLOW_TRACKING_URI
        )

        client = MlflowClient(
            tracking_uri=MLFLOW_TRACKING_URI
        )

        experiment = client.get_experiment_by_name(
            MLFLOW_PREDICTIONS_EXPERIMENT
        )

        if experiment is None:

            experiment_id = client.create_experiment(
                MLFLOW_PREDICTIONS_EXPERIMENT
            )

        else:

            experiment_id = experiment.experiment_id

        prediction = result.get(
            "prediction",
            "UNKNOWN"
        )

        # Création d'un run par vidéo
        run = client.create_run(
            experiment_id=experiment_id,
            tags={
                "mlflow.runName": (
                    f"Video prediction - "
                    f"{os.path.basename(filename)}"
                ),
                "prediction": str(prediction),
                "model_name": MODEL_NAME,
                "model_version": MODEL_VERSION,
                "model_source": MODEL_SOURCE
            }
        )

        run_id = run.info.run_id

        # ----------------------------------------------------
        # PARAMETRES
        # ----------------------------------------------------

        parameters = {
            "filename": os.path.basename(filename),
            "prediction": prediction,
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "model_source": MODEL_SOURCE,
            "threshold": THRESHOLD,
            "aggregation": result.get(
                "aggregation",
                "Mean Pooling"
            ),
            "total_frames": result.get(
                "total_frames",
                0
            ),
            "sampled_frames": result.get(
                "sampled_frames",
                0
            ),
            "processed_frames": result.get(
                "processed_frames",
                0
            )
        }

        for key, value in parameters.items():

            client.log_param(
                run_id,
                key,
                str(value)
            )

        # ----------------------------------------------------
        # METRIQUES
        # ----------------------------------------------------

        metrics = {
            "processed_frames": float(
                result.get(
                    "processed_frames",
                    0
                )
            )
        }

        if result.get("fake_probability") is not None:

            metrics["fake_probability"] = (
                float(result["fake_probability"]) / 100.0
            )

        if result.get("real_probability") is not None:

            metrics["real_probability"] = (
                float(result["real_probability"]) / 100.0
            )

        for key, value in metrics.items():

            client.log_metric(
                run_id,
                key,
                value
            )

        client.set_terminated(
            run_id,
            status="FINISHED"
        )

        print(
            "MLflow prediction tracking successful."
        )

        print(
            "Run ID:",
            run_id
        )

        return run_id

    except Exception as error:

        print(
            "MLflow prediction tracking error:",
            str(error)
        )

        if run_id is not None and client is not None:

            try:

                client.set_terminated(
                    run_id,
                    status="FAILED"
                )

            except Exception:
                pass

        return None


# ============================================================
# 9. PREPARATION FRAME
# ============================================================

def prepare_frame_like_notebook(
    frame_bgr: np.ndarray
) -> Image.Image:

    frame_rgb = cv2.cvtColor(
        frame_bgr,
        cv2.COLOR_BGR2RGB
    )

    frame_rgb = cv2.resize(
        frame_rgb,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    frame_bgr_resized = cv2.cvtColor(
        frame_rgb,
        cv2.COLOR_RGB2BGR
    )

    success, encoded = cv2.imencode(
        ".jpg",
        frame_bgr_resized
    )

    if not success:
        raise ValueError(
            "Impossible d'encoder la frame en JPEG."
        )

    decoded_bgr = cv2.imdecode(
        encoded,
        cv2.IMREAD_COLOR
    )

    decoded_rgb = cv2.cvtColor(
        decoded_bgr,
        cv2.COLOR_BGR2RGB
    )

    return Image.fromarray(
        decoded_rgb
    ).convert("RGB")


# ============================================================
# 10. RECADRAGE DU PLUS GRAND VISAGE
# ============================================================

def crop_largest_face(
    image: Image.Image,
    box: np.ndarray
) -> Image.Image:

    img_width, img_height = image.size

    x1, y1, x2, y2 = [
        float(value) for value in box
    ]

    face_width = x2 - x1
    face_height = y2 - y1

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    side = int(
        max(face_width, face_height) * 1.5
    )

    side = min(
        side,
        img_width,
        img_height
    )

    left = int(
        center_x - side / 2
    )

    top = int(
        center_y - side / 2
    )

    left = max(
        0,
        min(left, img_width - side)
    )

    top = max(
        0,
        min(top, img_height - side)
    )

    right = left + side
    bottom = top + side

    face = image.crop(
        (left, top, right, bottom)
    )

    face = face.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.LANCZOS
    )

    return face


# ============================================================
# 11. PREDICTION D'UNE FRAME
# ============================================================

def predict_frame(
    frame_bgr: np.ndarray,
    frame_number: int
) -> Optional[Dict[str, Any]]:

    image = prepare_frame_like_notebook(
        frame_bgr
    )

    boxes, probabilities = mtcnn.detect(
        image
    )

    if (
        boxes is None
        or probabilities is None
        or len(boxes) == 0
    ):
        return None

    valid_faces = []

    for index, box in enumerate(boxes):

        if box is None or len(box) != 4:
            continue

        x1, y1, x2, y2 = box

        width = max(
            0.0,
            float(x2 - x1)
        )

        height = max(
            0.0,
            float(y2 - y1)
        )

        area = width * height

        if area > 0:

            valid_faces.append(
                (area, index)
            )

    if not valid_faces:
        return None

    _, best_index = max(
        valid_faces,
        key=lambda item: item[0]
    )

    selected_box = boxes[best_index]

    face_confidence = float(
        probabilities[best_index]
    )

    face_image = crop_largest_face(
        image,
        selected_box
    )

    buffer = io.BytesIO()

    face_image.save(
        buffer,
        format="JPEG",
        quality=95
    )

    buffer.seek(0)

    face_image = Image.open(
        buffer
    ).convert("RGB")

    face_tensor = transform(
        face_image
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(
            face_tensor
        )

        class_probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

    real_probability = float(
        class_probabilities[0].item()
    )

    fake_probability = float(
        class_probabilities[1].item()
    )

    return {
        "frame_number": int(frame_number),
        "fake_probability": fake_probability,
        "real_probability": real_probability,
        "face_confidence": face_confidence,
        "face_box": [
            float(value)
            for value in selected_box
        ]
    }


# ============================================================
# 12. EXTRACTION DES FRAMES VIDEO
# ============================================================

def extract_sampled_frames(video_path: str):

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():

        raise ValueError(
            "Impossible d'ouvrir la vidéo."
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:

        cap.release()

        raise ValueError(
            "La vidéo ne contient aucune frame valide."
        )

    frame_indices = np.linspace(
        0,
        total_frames - 1,
        num=min(
            NUM_FRAMES,
            total_frames
        ),
        dtype=int
    )

    sampled_frames = []

    for frame_index in frame_indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        success, frame = cap.read()

        if success and frame is not None:

            sampled_frames.append({
                "frame_index": int(frame_index),
                "frame": frame
            })

    cap.release()

    if not sampled_frames:

        raise ValueError(
            "Aucune frame n'a pu être extraite."
        )

    return total_frames, sampled_frames


# ============================================================
# 13. ANALYSE VIDEO - MEAN POOLING
# ============================================================

def analyze_video(
    video_path: str
) -> Dict[str, Any]:

    total_frames, sampled_frames = (
        extract_sampled_frames(video_path)
    )

    frame_results = []
    fake_probabilities = []

    for item in sampled_frames:

        frame_index = item["frame_index"]
        frame = item["frame"]

        try:

            result = predict_frame(
                frame_bgr=frame,
                frame_number=frame_index
            )

            if result is None:

                frame_results.append({
                    "frame_number": frame_index,
                    "status": "no_face_detected"
                })

                continue

            fake_probabilities.append(
                result["fake_probability"]
            )

            frame_results.append({
                "frame_number": result["frame_number"],
                "status": "processed",

                "fake_probability": round(
                    result["fake_probability"] * 100,
                    2
                ),

                "real_probability": round(
                    result["real_probability"] * 100,
                    2
                ),

                "face_confidence": round(
                    result["face_confidence"],
                    4
                ),

                "face_box": result["face_box"]
            })

        except Exception as error:

            frame_results.append({
                "frame_number": frame_index,
                "status": "error",
                "message": str(error)
            })

    processed_frames = len(
        fake_probabilities
    )

    if processed_frames == 0:

        return {
            "prediction": "UNKNOWN",
            "fake_probability": None,
            "real_probability": None,
            "threshold": THRESHOLD,
            "total_frames": total_frames,
            "sampled_frames": len(sampled_frames),
            "processed_frames": 0,
            "detected_faces": 0,
            "aggregation": "Mean Pooling",
            "message": (
                "Aucun visage exploitable n'a été détecté "
                "dans les frames échantillonnées."
            ),
            "frame_details": frame_results
        }

    mean_fake_probability = float(
        np.mean(fake_probabilities)
    )

    mean_real_probability = (
        1.0 - mean_fake_probability
    )

    prediction = (
        "FAKE"
        if mean_fake_probability >= THRESHOLD
        else "REAL"
    )

    return {
        "prediction": prediction,

        "fake_probability": round(
            mean_fake_probability * 100,
            2
        ),

        "real_probability": round(
            mean_real_probability * 100,
            2
        ),

        "threshold": THRESHOLD,
        "total_frames": total_frames,
        "sampled_frames": len(sampled_frames),
        "processed_frames": processed_frames,
        "detected_faces": processed_frames,
        "aggregation": "Mean Pooling",
        "frame_details": frame_results
    }


# ============================================================
# 14. ROUTE PRINCIPALE
# ============================================================

@app.get("/")
def home():

    return {
        "message": "DeepFake Sentinel API is running",
        "version": "4.0.0",
        "model": "ResNet50",

        "model_source": MODEL_SOURCE,

        "model_uri": (
            MLFLOW_MODEL_URI
            if MODEL_SOURCE.startswith("MLflow")
            else MODEL_PATH
        ),

        "device": str(device),
        "threshold": THRESHOLD,

        "classes": {
            "REAL": 0,
            "FAKE": 1
        },

        "mlflow_tracking": True,
        "prediction_experiment": (
            MLFLOW_PREDICTIONS_EXPERIMENT
        )
    }


# ============================================================
# 15. HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_source": MODEL_SOURCE,
        "threshold": THRESHOLD,
        "device": str(device),
        "mlflow_tracking_configured": True
    }


# ============================================================
# 16. PREDICTION VIDEO
# AVEC MLFLOW TRACKING
# ============================================================

@app.post("/predict-video")
async def predict_video(
    file: UploadFile = File(...)
):

    allowed_extensions = (
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".mpeg",
        ".mpg",
        ".webm"
    )

    filename = file.filename or "video.mp4"

    extension = os.path.splitext(
        filename
    )[1].lower()

    if extension not in allowed_extensions:

        raise HTTPException(
            status_code=400,
            detail="Format vidéo non pris en charge."
        )

    temp_path = None

    try:

        content = await file.read()

        if not content:

            raise HTTPException(
                status_code=400,
                detail="Le fichier vidéo est vide."
            )

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp_file:

            temp_file.write(content)

            temp_path = temp_file.name

        # Analyse du modèle
        result = analyze_video(
            temp_path
        )

        result["filename"] = filename

        # Tracking MLflow indépendant de la prédiction
        run_id = log_video_prediction(
            result=result,
            filename=filename
        )

        result["mlflow_tracking"] = (
            "success"
            if run_id is not None
            else "unavailable"
        )

        result["mlflow_run_id"] = run_id

        return result

    except HTTPException:
        raise

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=(
                f"Erreur pendant l'analyse : {str(error)}"
            )
        )

    finally:

        if (
            temp_path is not None
            and os.path.exists(temp_path)
        ):

            os.remove(temp_path)

        await file.close()


# ============================================================
# 17. PREDICTION IMAGE
# ============================================================

@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...)
):

    try:

        content = await file.read()

        if not content:

            raise HTTPException(
                status_code=400,
                detail="Le fichier image est vide."
            )

        image = Image.open(
            io.BytesIO(content)
        ).convert("RGB")

        image_array = np.array(
            image
        )

        frame_bgr = cv2.cvtColor(
            image_array,
            cv2.COLOR_RGB2BGR
        )

        result = predict_frame(
            frame_bgr=frame_bgr,
            frame_number=0
        )

        if result is None:

            return {
                "prediction": "UNKNOWN",
                "fake_probability": None,
                "real_probability": None,
                "message": "Aucun visage détecté."
            }

        fake_probability = result[
            "fake_probability"
        ]

        real_probability = result[
            "real_probability"
        ]

        prediction = (
            "FAKE"
            if fake_probability >= THRESHOLD
            else "REAL"
        )

        return {
            "prediction": prediction,

            "fake_probability": round(
                fake_probability * 100,
                2
            ),

            "real_probability": round(
                real_probability * 100,
                2
            ),

            "threshold": THRESHOLD,

            "face_confidence": round(
                result["face_confidence"],
                4
            ),

            "model_source": MODEL_SOURCE
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=(
                "Erreur pendant l'analyse de l'image : "
                f"{str(error)}"
            )
        )

    finally:

        await file.close()
