
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path):
    with open(ROOT / path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def test_model_parameters():
    params = load_yaml("params.yaml")

    assert params["model"]["architecture"] == "resnet50"
    assert params["model"]["num_classes"] == 2
    assert params["model"]["image_size"] == 224


def test_training_parameters():
    params = load_yaml("params.yaml")

    assert params["training"]["batch_size"] == 32
    assert params["training"]["head_epochs"] == 3
    assert params["training"]["finetune_epochs"] == 3
    assert params["training"]["optimizer"] == "AdamW"


def test_dvc_pipeline_stages():
    pipeline = load_yaml("dvc.yaml")

    assert "train" in pipeline["stages"]
    assert "evaluate" in pipeline["stages"]


def test_pipeline_scripts_exist():
    assert (ROOT / "train.py").is_file()
    assert (ROOT / "evaluate.py").is_file()
    assert (ROOT / "prefect_flow.py").is_file()
