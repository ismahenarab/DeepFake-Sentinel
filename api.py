
import io
import json
import os
import tempfile
import sqlite3
import hashlib
import secrets
import hmac
import re
import time
from contextlib import contextmanager
from typing import Any, Dict, Optional
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.nn as nn

import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Header
from pydantic import BaseModel
from PIL import Image
from facenet_pytorch import MTCNN
from torchvision import models, transforms

from dotenv import load_dotenv
from google import genai
from google.genai import types


# Load the private Gemini key from /app/.env when present.
load_dotenv("/app/.env", override=False)

# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_PATH = "/app/deepfake_sentinel_final.pth"
AUTH_DB_PATH = os.getenv("CASE_DB_PATH", "/app/data/cases.db")
SESSION_TTL_SECONDS = 60 * 60 * 12

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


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
    version="4.1.0"
)


# ============================================================
# 2B. AUTHENTICATION / USERS / SESSIONS
# ============================================================

class SignupPayload(BaseModel):
    full_name: str
    email: str
    password: str


class LoginPayload(BaseModel):
    email: str
    password: str


@contextmanager
def auth_db():
    os.makedirs(os.path.dirname(AUTH_DB_PATH) or ".", exist_ok=True)
    connection = sqlite3.connect(AUTH_DB_PATH, timeout=20)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
    finally:
        connection.close()


def init_auth_db():
    with auth_db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS auth_sessions (
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            expires_at INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )""")
        # Keep the existing cases table and add ownership only if needed.
        try:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(investigations)").fetchall()}
            if columns and "user_id" not in columns:
                conn.execute("ALTER TABLE investigations ADD COLUMN user_id INTEGER")
        except sqlite3.Error:
            pass
        conn.commit()


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 310000)
    return f"pbkdf2_sha256$310000${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, iterations, salt_hex, digest_hex = stored.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
        ).hex()
        return hmac.compare_digest(candidate, digest_hex)
    except (ValueError, TypeError):
        return False


def public_user(row):
    return {"id": int(row["id"]), "full_name": row["full_name"],
            "email": row["email"], "role": row["role"],
            "created_at": row["created_at"]}


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(48)
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    now = int(time.time())
    with auth_db() as conn:
        conn.execute("DELETE FROM auth_sessions WHERE expires_at < ?", (now,))
        conn.execute("INSERT INTO auth_sessions(token_hash,user_id,expires_at,created_at) VALUES(?,?,?,?)",
                     (token_hash, user_id, now + SESSION_TTL_SECONDS, datetime.utcnow().isoformat()))
        conn.commit()
    return token


def get_current_user(authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Authentification requise.")
    token = authorization.split(" ", 1)[1].strip()
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    now = int(time.time())
    with auth_db() as conn:
        row = conn.execute("""SELECT u.* FROM auth_sessions s JOIN users u ON u.id=s.user_id
                             WHERE s.token_hash=? AND s.expires_at>? AND u.is_active=1""",
                           (token_hash, now)).fetchone()
    if row is None:
        raise HTTPException(status_code=401, detail="Session invalide ou expirÃ©e.")
    return public_user(row)


init_auth_db()


@app.post("/auth/signup", status_code=201)
def signup(payload: SignupPayload):
    full_name = payload.full_name.strip()
    email = payload.email.strip().lower()
    password = payload.password
    if len(full_name) < 2 or len(full_name) > 100:
        raise HTTPException(status_code=400, detail="Nom complet invalide.")
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(status_code=400, detail="Adresse email invalide.")
    if len(password) < 10 or len(password) > 128:
        raise HTTPException(status_code=400, detail="Le mot de passe doit contenir 10 Ã  128 caractÃ¨res.")
    try:
        with auth_db() as conn:
            count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            # First account becomes admin to bootstrap a local demo; later accounts are regular users.
            role = "admin" if count == 0 else "user"
            cursor = conn.execute("""INSERT INTO users(full_name,email,password_hash,role,is_active,created_at)
                                  VALUES(?,?,?,?,1,?)""",
                                 (full_name, email, hash_password(password), role, datetime.utcnow().isoformat()))
            user_id = cursor.lastrowid
            conn.commit()
            row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Cette adresse email est dÃ©jÃ  utilisÃ©e.")
    token = create_session(user_id)
    return {"access_token": token, "token_type": "bearer", "user": public_user(row)}


@app.post("/auth/login")
def login(payload: LoginPayload):
    email = payload.email.strip().lower()
    with auth_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
    if row is None or not row["is_active"] or not verify_password(payload.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Email ou mot de passe incorrect.")
    token = create_session(int(row["id"]))
    return {"access_token": token, "token_type": "bearer", "user": public_user(row)}


@app.get("/auth/me")
def auth_me(user=Depends(get_current_user)):
    return user


@app.post("/auth/logout")
def logout(authorization: Optional[str] = Header(default=None)):
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        with auth_db() as conn:
            conn.execute("DELETE FROM auth_sessions WHERE token_hash=?", (token_hash,))
            conn.commit()
    return {"status": "logged_out"}


@app.get("/auth/users")
def list_users(user=Depends(get_current_user)):
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="AccÃ¨s administrateur requis.")
    with auth_db() as conn:
        rows = conn.execute("SELECT * FROM users ORDER BY created_at DESC").fetchall()
    return [public_user(row) | {"is_active": bool(row["is_active"])} for row in rows]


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
            f"Version MLflow non prÃªte : {version.status}"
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
    filename: str,
    user: Dict[str, Any]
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

        # CrÃ©ation d'un run par vidÃ©o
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
                "model_source": MODEL_SOURCE,
                "user_id": str(user["id"]),
                "user_email": str(user["email"])
            }
        )

        run_id = run.info.run_id

        # ----------------------------------------------------
        # PARAMETRES
        # ----------------------------------------------------

        parameters = {
            "filename": os.path.basename(filename),
            "user_id": user["id"],
            "user_email": user["email"],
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
            "Impossible d'ouvrir la vidÃ©o."
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames <= 0:

        cap.release()

        raise ValueError(
            "La vidÃ©o ne contient aucune frame valide."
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
            "Aucune frame n'a pu Ãªtre extraite."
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
                "Aucun visage exploitable n'a Ã©tÃ© dÃ©tectÃ© "
                "dans les frames Ã©chantillonnÃ©es."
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
# 14. CHATBOT GEMINI - DEEPFAKE ASSISTANT
# ============================================================

class ChatPayload(BaseModel):
    question: str
    context: Optional[Dict[str, Any]] = None


CHAT_CONTEXT_FIELDS = {
    "prediction",
    "fake_probability",
    "real_probability",
    "threshold",
    "sampled_frames",
    "processed_frames",
    "filename",
    "model_source",
    "mlflow_run_id",
    "aggregation",
    "message",
}


@app.post("/chat")
def chat_with_gemini(
    payload: ChatPayload,
    user=Depends(get_current_user)
):
    question = (payload.question or "").strip()

    if not question:
        raise HTTPException(status_code=400, detail="La question est vide.")

    if len(question) > 2000:
        raise HTTPException(
            status_code=400,
            detail="La question ne doit pas dÃ©passer 2000 caractÃ¨res."
        )

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Le chatbot n'est pas configurÃ© : clÃ© Gemini absente."
        )

    safe_context = {}
    if isinstance(payload.context, dict):
        for key in CHAT_CONTEXT_FIELDS:
            value = payload.context.get(key)
            if value is not None and isinstance(value, (str, int, float, bool)):
                safe_context[key] = str(value)[:500]

    context_text = (
        json.dumps(safe_context, ensure_ascii=False, indent=2)
        if safe_context
        else "Aucun rÃ©sultat d'analyse vidÃ©o n'a Ã©tÃ© fourni."
    )

    system_instruction = (
        "Tu es DeepFake Assistant, le chatbot d'aide de l'application "
        "DeepFake Sentinel. RÃ©ponds en franÃ§ais, de faÃ§on claire, concise "
        "et pÃ©dagogique. Tu peux expliquer la dÃ©tection vidÃ©o, ResNet50, "
        "MTCNN, le mean pooling, les probabilitÃ©s, le seuil de dÃ©cision, "
        "les mÃ©triques ML et les fonctionnalitÃ©s de l'application. "
        "Utilise le contexte d'analyse fourni uniquement comme information "
        "sur le rÃ©sultat affichÃ©. N'affirme jamais avoir visionnÃ© la vidÃ©o "
        "ou inspectÃ© ses frames. Une probabilitÃ© FAKE est un score du modÃ¨le, "
        "pas une preuve certaine de manipulation ni une garantie de vÃ©ritÃ©. "
        "Si le contexte ne permet pas de rÃ©pondre, indique-le clairement. "
        "Ne demande jamais de mot de passe, de clÃ© API ou de token."
    )

    prompt = (
        f"Contexte de la derniÃ¨re analyse (donnÃ©es autorisÃ©es) :\n"
        f"{context_text}\n\n"
        f"Question de l'utilisateur :\n{question}"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.35,
                max_output_tokens=700,
            ),
        )
        answer = (response.text or "").strip()

        if not answer:
            raise HTTPException(
                status_code=502,
                detail="Gemini n'a pas retournÃ© de rÃ©ponse."
            )

        return {
            "answer": answer,
            "model": GEMINI_MODEL,
            "context_used": bool(safe_context),
        }

    except HTTPException:
        raise
    except Exception as error:
        print("Gemini chatbot request failed:", type(error).__name__)
        raise HTTPException(
            status_code=502,
            detail=(
                "Impossible d'obtenir une rÃ©ponse de Gemini. "
                "VÃ©rifie la connexion Internet, la clÃ© API et les quotas."
            )
        )


# ============================================================
# 15. ROUTE PRINCIPALE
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
    file: UploadFile = File(...),
    user=Depends(get_current_user)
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
            detail="Format vidÃ©o non pris en charge."
        )

    temp_path = None

    try:

        content = await file.read()

        if not content:

            raise HTTPException(
                status_code=400,
                detail="Le fichier vidÃ©o est vide."
            )

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp_file:

            temp_file.write(content)

            temp_path = temp_file.name

        # Analyse du modÃ¨le
        result = analyze_video(
            temp_path
        )

        result["filename"] = filename

        # Tracking MLflow indÃ©pendant de la prÃ©diction
        run_id = log_video_prediction(
            result=result,
            filename=filename,
            user=user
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
    file: UploadFile = File(...),
    user=Depends(get_current_user)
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
                "message": "Aucun visage dÃ©tectÃ©."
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


