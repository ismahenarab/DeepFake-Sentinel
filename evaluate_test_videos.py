
import os
import csv
import requests

from collections import Counter

# ==========================================
# CONFIGURATION
# ==========================================

API_URL = "http://localhost:8000/predict-video"

VIDEO_DIR = "test_videos"

LABELS_FILE = os.path.join(
    VIDEO_DIR,
    "test_labels.csv"
)

OUTPUT_FILE = "video_test_results.csv"

# ==========================================
# CHARGER LES LABELS
# ==========================================

with open(LABELS_FILE, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    videos = list(reader)

results = []

# ==========================================
# TESTER LES VIDEOS
# ==========================================

for video in videos:

    filename = video["filename"]
    true_label = video["label"].upper()

    video_path = os.path.join(
        VIDEO_DIR,
        filename
    )

    if not os.path.exists(video_path):
        print("VIDEO INTROUVABLE :", filename)
        continue

    print("\nAnalyse :", filename)

    try:
        with open(video_path, "rb") as f:

            response = requests.post(
                API_URL,
                files={
                    "file": (
                        filename,
                        f,
                        "video/mp4"
                    )
                },
                timeout=600
            )

        response.raise_for_status()
        data = response.json()

        prediction = data["prediction"].upper()
        fake_probability = data["fake_probability"]

        correct = prediction == true_label

        results.append({
            "video": filename,
            "true_label": true_label,
            "prediction": prediction,
            "fake_probability": fake_probability,
            "correct": correct
        })

        print("Vrai label :", true_label)
        print("Prédiction :", prediction)
        print("Fake probability :", fake_probability, "%")
        print("Résultat :", "CORRECT" if correct else "INCORRECT")

    except Exception as e:
        print("Erreur :", str(e))

# ==========================================
# SAUVEGARDER LES RESULTATS
# ==========================================

if not results:
    raise RuntimeError("Aucune vidéo n'a pu être analysée.")

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

# ==========================================
# CALCULER LES METRIQUES
# ==========================================

tp = sum(
    r["true_label"] == "FAKE" and r["prediction"] == "FAKE"
    for r in results
)

tn = sum(
    r["true_label"] == "REAL" and r["prediction"] == "REAL"
    for r in results
)

fp = sum(
    r["true_label"] == "REAL" and r["prediction"] == "FAKE"
    for r in results
)

fn = sum(
    r["true_label"] == "FAKE" and r["prediction"] == "REAL"
    for r in results
)

total = len(results)

accuracy = (tp + tn) / total

precision = tp / (tp + fp) if tp + fp else 0
recall = tp / (tp + fn) if tp + fn else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

print("\n" + "=" * 50)
print("FINAL VIDEO EVALUATION")
print("=" * 50)

print("Total videos :", total)
print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision :", round(precision * 100, 2), "%")
print("Recall :", round(recall * 100, 2), "%")
print("F1-score :", round(f1 * 100, 2), "%")

print("\nConfusion Matrix")
print("                 Predicted REAL | Predicted FAKE")
print("Actual REAL      ", tn, "             ", fp)
print("Actual FAKE      ", fn, "             ", tp)

print("\nRésultats sauvegardés :", OUTPUT_FILE)
