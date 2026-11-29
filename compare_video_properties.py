
import cv2
import os
import pandas as pd

VIDEOS = [
    "test_videos/original_000.mp4",
    "test_videos/original_001.mp4"
]

results = []

for path in VIDEOS:

    cap = cv2.VideoCapture(path)

    if not cap.isOpened():
        print("Impossible d'ouvrir :", path)
        continue

    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    duration = frames / fps if fps > 0 else 0
    file_size = os.path.getsize(path) / (1024 * 1024)

    bitrate = (
        file_size * 8 / duration
        if duration > 0 else 0
    )

    results.append({
        "video": os.path.basename(path),
        "width": int(width),
        "height": int(height),
        "fps": round(fps, 2),
        "frames": int(frames),
        "duration_seconds": round(duration, 2),
        "file_size_MB": round(file_size, 2),
        "approx_bitrate_Mbps": round(bitrate, 3)
    })

    cap.release()

df = pd.DataFrame(results)

print("\n======================================")
print("VIDEO TECHNICAL COMPARISON")
print("======================================")

print(df.to_string(index=False))

df.to_csv(
    "video_properties_comparison.csv",
    index=False
)

print("\nRésultats sauvegardés :")
print("video_properties_comparison.csv")
