
import requests
import json

API_URL = "http://localhost:8000/predict-video"

VIDEOS = [
    "test_videos/original_000.mp4",
    "test_videos/original_001.mp4"
]

for video_path in VIDEOS:

    print("\n" + "=" * 60)
    print("ANALYSE :", video_path)
    print("=" * 60)

    try:
        with open(video_path, "rb") as video:
            response = requests.post(
                API_URL,
                files={
                    "file": (
                        video_path.split("/")[-1],
                        video,
                        "video/mp4"
                    )
                },
                timeout=300
            )

        print("HTTP Status :", response.status_code)

        if response.status_code == 200:
            result = response.json()

            print(json.dumps(result, indent=4))

        else:
            print("Erreur API :", response.text)

    except Exception as e:
        print("Erreur :", str(e))
