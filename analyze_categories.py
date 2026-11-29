
import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. Chargement des résultats
# ==========================================

FILE_PATH = "video_test_results.csv"

if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(f"Fichier introuvable : {FILE_PATH}")

df = pd.read_csv(FILE_PATH)

print("\nColonnes disponibles :")
print(df.columns.tolist())

print("\nAperçu des résultats :")
print(df.to_string(index=False))

# ==========================================
# 2. Identifier la catégorie
# ==========================================

def get_category(filename):
    filename = str(filename).lower()

    categories = [
        "original",
        "deepfakes",
        "face2face",
        "faceswap",
        "neuraltextures"
    ]

    for category in categories:
        if category in filename:
            return category

    return "unknown"


# Adapter les noms aux colonnes réelles
filename_col = next(
    (c for c in df.columns if c.lower() in ["filename", "video", "video_name"]),
    None
)

if filename_col is None:
    raise ValueError("Colonne contenant le nom de la vidéo introuvable.")

df["category"] = df[filename_col].apply(get_category)

# ==========================================
# 3. Identifier les colonnes nécessaires
# ==========================================

label_col = next(
    (c for c in df.columns if c.lower() in ["true_label", "label", "actual_label", "true"]),
    None
)

prediction_col = next(
    (c for c in df.columns if c.lower() in ["prediction", "predicted_label", "predicted"]),
    None
)

if label_col is None or prediction_col is None:
    raise ValueError(
        "Colonnes des labels ou prédictions introuvables. "
        "Vérifie les colonnes affichées précédemment."
    )

# ==========================================
# 4. Calcul des performances
# ==========================================

df["correct"] = (
    df[label_col].astype(str).str.upper()
    == df[prediction_col].astype(str).str.upper()
)

summary = (
    df.groupby("category")
    .agg(
        total_videos=(filename_col, "count"),
        correct_predictions=("correct", "sum")
    )
    .reset_index()
)

summary["accuracy_percent"] = (
    summary["correct_predictions"] / summary["total_videos"] * 100
)

print("\n==========================================")
print("PERFORMANCE PAR CATEGORIE")
print("==========================================")
print(summary.to_string(index=False))

# ==========================================
# 5. Sauvegarder les résultats
# ==========================================

summary.to_csv("category_performance.csv", index=False)

# ==========================================
# 6. Graphique
# ==========================================

plt.figure(figsize=(10, 6))

plt.bar(
    summary["category"],
    summary["accuracy_percent"]
)

plt.title("DeepFake Sentinel - Accuracy by Category")
plt.xlabel("Manipulation Category")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 105)

plt.xticks(rotation=20)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("category_performance.png", dpi=300)

plt.show()

print("\nFichiers générés :")
print("- category_performance.csv")
print("- category_performance.png")
