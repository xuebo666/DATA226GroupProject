import json
import shutil
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient




PROJECT_ROOT = Path(__file__).resolve().parents[1]

MLFLOW_DB = PROJECT_ROOT / "mlflow.db"

DEPLOY_DIR = (
    PROJECT_ROOT
    / "models"
    / "deploy"
)

EXPERIMENT_NAME = "amazon-review-rating-formal"

TRACKING_URI = (
    f"sqlite:///{MLFLOW_DB.as_posix()}"
)

REGISTERED_MODELS = {
    "logistic_regression": (
        "amazon-review-logistic-regression"
    ),
    "linear_svm": (
        "amazon-review-linear-svm"
    ),
    "bert": (
        "amazon-review-bert"
    ),
}



mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_registry_uri(TRACKING_URI)

client = MlflowClient()

experiment = client.get_experiment_by_name(
    EXPERIMENT_NAME
)

if experiment is None:
    raise RuntimeError(
        f"MLflow experiment not found: {EXPERIMENT_NAME}"
    )

experiment_id = experiment.experiment_id

DEPLOY_DIR.mkdir(
    parents=True,
    exist_ok=True,
)



def find_best_run(model_type):
    filter_string = (
        f"params.model_type = '{model_type}' "
        "and attributes.status = 'FINISHED'"
    )

    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=filter_string,
        order_by=[
            "metrics.macro_f1 DESC",
            "metrics.accuracy DESC",
        ],
        max_results=100,
    )

    if not runs:
        raise RuntimeError(
            f"No completed runs found for {model_type}"
        )

    return runs[0]



def find_model_version(
    registered_model_name,
    run_id,
):
    versions = client.search_model_versions(
        f"name='{registered_model_name}'"
    )

    matching_versions = [
        version
        for version in versions
        if version.run_id == run_id
    ]

    if not matching_versions:
        raise RuntimeError(
            "No registered model version found for "
            f"run {run_id}"
        )

    return matching_versions[0]




def export_champion(model_type):
    registered_model_name = (
        REGISTERED_MODELS[model_type]
    )

    best_run = find_best_run(model_type)

    run_id = best_run.info.run_id

    macro_f1 = best_run.data.metrics.get(
        "macro_f1"
    )

    accuracy = best_run.data.metrics.get(
        "accuracy"
    )

    split_type = best_run.data.params.get(
        "split_type",
        "unknown",
    )

    train_rows = best_run.data.params.get(
        "train_rows",
        "unknown",
    )

    test_rows = best_run.data.params.get(
        "test_rows",
        "unknown",
    )

    print("\n" + "=" * 60)
    print(f"Model: {model_type}")
    print(f"Split: {split_type}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Run ID: {run_id}")

    model_version = find_model_version(
        registered_model_name=registered_model_name,
        run_id=run_id,
    )

    version_number = model_version.version

    # Set champion alias
    client.set_registered_model_alias(
        name=registered_model_name,
        alias="champion",
        version=version_number,
    )

    # Add metadata to the registered version
    client.set_model_version_tag(
        name=registered_model_name,
        version=version_number,
        key="split_type",
        value=str(split_type),
    )

    client.set_model_version_tag(
        name=registered_model_name,
        version=version_number,
        key="macro_f1",
        value=str(macro_f1),
    )

    client.set_model_version_tag(
        name=registered_model_name,
        version=version_number,
        key="accuracy",
        value=str(accuracy),
    )

    print(
        f"Champion version: {version_number}"
    )

    deploy_path = DEPLOY_DIR / model_type

    with tempfile.TemporaryDirectory() as temp_dir:
        downloaded_path = (
            mlflow.artifacts.download_artifacts(
                run_id=run_id,
                artifact_path="model",
                dst_path=temp_dir,
            )
        )

        downloaded_path = Path(downloaded_path)

        if deploy_path.exists():
            shutil.rmtree(deploy_path)

        shutil.copytree(
            downloaded_path,
            deploy_path,
        )

    metadata = {
        "model_type": model_type,
        "registered_model_name": (
            registered_model_name
        ),
        "model_version": version_number,
        "alias": "champion",
        "run_id": run_id,
        "split_type": split_type,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "macro_f1": macro_f1,
        "accuracy": accuracy,
    }

    metadata_path = (
        deploy_path
        / "champion_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=2,
        )

    print(
        f"Exported full model to: {deploy_path}"
    )

    return metadata



if __name__ == "__main__":
    all_metadata = {}

    for model_type in REGISTERED_MODELS:
        all_metadata[model_type] = (
            export_champion(model_type)
        )

    summary_path = (
        DEPLOY_DIR
        / "champions_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            all_metadata,
            file,
            indent=2,
        )

    print("\n" + "=" * 60)
    print("All champion models exported successfully.")
    print(f"Deployment directory: {DEPLOY_DIR}")