from pathlib import Path
from zipfile import ZipFile, ZIP_STORED

root = Path("data/deepfake_face_crops")
output = Path("deepfake_face_crops_kaggle.zip")

with ZipFile(output, "w", compression=ZIP_STORED) as archive:
    for file in root.rglob("*"):
        if file.is_file():
            relative_path = file.relative_to(root).as_posix()
            archive.write(file, relative_path)

print("Archive créée :", output)
print("Nombre de fichiers :", len(archive.namelist()))
