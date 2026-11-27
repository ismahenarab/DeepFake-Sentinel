import subprocess
from pathlib import Path

from prefect import flow, task


ROOT = Path(__file__).resolve().parent


@task(name="Run DVC Pipeline")
def run_dvc_pipeline():
    """Execute le pipeline DVC : train puis evaluate."""

    print("Demarrage du pipeline DVC...")

    result = subprocess.run(
        [
            str(ROOT / ".venv-dvc" / "Scripts" / "dvc.exe"),
            "repro"
        ],
        cwd=ROOT,
        check=True,
        capture_output=False
    )

    print("Pipeline DVC termine avec succes.")
    return result.returncode


@flow(name="DeepFake Sentinel MLOps")
def deepfake_sentinel_flow():
    """Orchestration du pipeline DeepFake Sentinel."""

    run_dvc_pipeline()


if __name__ == "__main__":
    deepfake_sentinel_flow()