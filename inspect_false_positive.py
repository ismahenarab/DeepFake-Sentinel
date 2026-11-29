
import os
import cv2
import requests
import numpy as np
from PIL import Image, ImageDraw

API_URL = "http://localhost:8000/predict-video"

VIDEOS = [
    "test_videos/original_000.mp4",
    "test_videos/original_001.mp4"
]

OUTPUT_DIR = "forensic_inspection"
os.makedirs(OUTPUT_DIR, exist_ok=True)

all_crops = []

for video_path in VIDEOS:

    print(f"\nAnalyse : {video_path}")

    with open(video_path, "rb") as f:
        response = requests.post(
            API_URL,
            files={
                "file": (
                    os.path.basename(video_path),
                    f,
                    "video/mp4"
                )
            },
            timeout=300
        )

    response.raise_for_status()
    result = response.json()

    cap = cv2.VideoCapture(video_path)
    video_name = os.path.splitext(
        os.path.basename(video_path)
    )[0]

    for detail in result["frame_details"]:

        frame_number = detail["frame_number"]

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = cap.read()

        if not success:
            print(f"Frame {frame_number} impossible à lire")
            continue

        # Même redimensionnement que le pipeline du modèle
        frame = cv2.resize(
            frame,
            (224, 224),
            interpolation=cv2.INTER_AREA
        )

        # Coordonnées du visage retournées par l'API
        x1, y1, x2, y2 = detail["face_box"]

        face_w = x2 - x1
        face_h = y2 - y1

        # Crop carré avec marge de 50 %
        side = max(face_w, face_h) * 1.5
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        left = max(0, int(center_x - side / 2))
        top = max(0, int(center_y - side / 2))
        right = min(224, int(center_x + side / 2))
        bottom = min(224, int(center_y + side / 2))

        face_crop = frame[top:bottom, left:right]

        if face_crop.size == 0:
            continue

        face_crop = cv2.resize(
            face_crop,
            (224, 224),
            interpolation=cv2.INTER_AREA
        )

        # Sauvegarder le visage
        output_name = (
            f"{video_name}_frame_{frame_number}.jpg"
        )

        output_path = os.path.join(
            OUTPUT_DIR,
            output_name
        )

        cv2.imwrite(
            output_path,
            face_crop,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        )

        # Préparer la comparaison
        rgb = cv2.cvtColor(
            face_crop,
            cv2.COLOR_BGR2RGB
        )

        all_crops.append((
            f"{video_name} | Frame {frame_number}",
            Image.fromarray(rgb)
        ))

        print(
            f"Frame {frame_number} : "
            f"FAKE probability = "
            f"{detail['fake_probability']}%"
        )

    cap.release()

# ==========================================
# Création d'une planche comparative
# ==========================================

thumb_size = 224
label_height = 35
columns = 5
rows = len(all_crops)

sheet = Image.new(
    "RGB",
    (
        columns * thumb_size,
        rows * (thumb_size + label_height)
    ),
    "white"
)

draw = ImageDraw.Draw(sheet)

for index, (label, img) in enumerate(all_crops):

    x = (index % columns) * thumb_size
    y = (index // columns) * (thumb_size + label_height)

    sheet.paste(img, (x, y))
    draw.text(
        (x + 5, y + thumb_size + 5),
        label,
        fill="black"
    )

sheet.save(
    os.path.join(OUTPUT_DIR, "comparison.jpg")
)

print("\nInspection terminée.")
print("Dossier :", OUTPUT_DIR)
print("Planche comparative : comparison.jpg")
