
import cv2
import os
import requests
import pandas as pd

VIDEO = "test_videos/original_001.mp4"
OUTPUT = "test_videos/original_001_low_resolution.mp4"

API_URL = "http://localhost:8000/predict-video"

# ==========================================
# 1. Créer une version basse résolution
# ==========================================

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    raise FileNotFoundError(VIDEO)

fps = cap.get(cv2.CAP_PROP_FPS)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    OUTPUT,
    fourcc,
    fps,
    (640, 480)
)

while True:
    success, frame = cap.read()

    if not success:
        break

    resized = cv2.resize(
        frame,
        (640, 480),
        interpolation=cv2.INTER_AREA
    )

    writer.write(resized)

cap.release()
writer.release()

print("Version basse résolution créée :", OUTPUT)

# ==========================================
# 2. Tester les deux vidéos avec FastAPI
# ==========================================

VIDEOS = [
    VIDEO,
    OUTPUT
]

results = []

for path in VIDEOS:

    print("\nAnalyse :", path)

    with open(path, "rb") as f:

        response = requests.post(
            API_URL,
            files={
                "file": (
                    os.path.basename(path),
                    f,
                    "video/mp4"
                )
            },
            timeout=300
        )

    response.raise_for_status()

    data = response.json()

    print("Prediction :", data["prediction"])
    print("Fake probability :", data["fake_probability"], "%")

    results.append({
        "video": os.path.basename(path),
        "prediction": data["prediction"],
        "fake_probability": data["fake_probability"],
        "real_probability": data["real_probability"],
        "resolution": "640x480" if path == OUTPUT else "1280x720"
    })

# ==========================================
# 3. Comparaison
# ==========================================

df = pd.DataFrame(results)

print("\n======================================")
print("RESOLUTION IMPACT EXPERIMENT")
print("======================================")

print(df.to_string(index=False))

df.to_csv(
    "resolution_impact_results.csv",
    index=False
)

print("\nRésultats sauvegardés :")
print("resolution_impact_results.csv")
