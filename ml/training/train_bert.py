import argparse
import platform
from numbers import Number
from pathlib import Path

import mlflow
import numpy as np
import torch
import transformers

from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)



PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "formal"
    / "ml_dataset.parquet"
)

MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
EXPERIMENT_NAME = "amazon-review-rating-formal"
REGISTERED_MODEL_NAME = "amazon-review-bert"
TASK = "text-classification"



BERT_CONFIG = {
    "model_name": "bert-base-uncased",
    "num_labels": 5,
    "max_length": 128,
    "per_device_train_batch_size": 32,
    "per_device_eval_batch_size": 32,
    "num_train_epochs": 3,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "warmup_steps": 5000,
    "gradient_checkpointing": True,
    "logging_steps": 100,
    "save_total_limit": 1,
    "seed": 42,
    "use_fp16": torch.cuda.is_available(),
}


SPLIT_CONFIG = {
    "in_category": {
        "column": "IN_CATEGORY_SPLIT",
        "train_value": "train",
        "test_value": "test",
    },
    "temporal": {
        "column": "TEMPORAL_SPLIT",
        "train_value": "train",
        "test_value": "test",
    },
}



tracking_uri = f"sqlite:///{MLFLOW_DB.as_posix()}"

mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment(EXPERIMENT_NAME)



def load_full_dataset():
    print("Loading full Parquet dataset...")

    dataset = load_dataset(
        "parquet",
        data_files=str(DATA_PATH),
        split="train",
    )

    print("Total rows:", len(dataset))
    print("Columns:", dataset.column_names)

    return dataset


def prepare_split_datasets(dataset, split_name):
    if split_name not in SPLIT_CONFIG:
        raise ValueError(
            f"Unsupported split: {split_name}. "
            f"Choose from: {list(SPLIT_CONFIG.keys())}"
        )

    split_config = SPLIT_CONFIG[split_name]

    split_column = split_config["column"]
    train_value = split_config["train_value"]
    test_value = split_config["test_value"]

    train_dataset = dataset.filter(
        lambda row: row[split_column] == train_value,
        desc=f"Filtering {split_name} training data",
    )

    test_dataset = dataset.filter(
        lambda row: row[split_column] == test_value,
        desc=f"Filtering {split_name} test data",
    )

    print(f"\n{split_name} dataset:")
    print("Train rows:", len(train_dataset))
    print("Test rows:", len(test_dataset))

    return train_dataset, test_dataset


def tokenize_dataset(raw_dataset, tokenizer):
    columns_to_remove = raw_dataset.column_names

    def tokenize_function(batch):
        texts = [
            text if text is not None else ""
            for text in batch["REVIEW_TEXT"]
        ]

        labels = [
            int(rating) - 1
            for rating in batch["STAR_RATING"]
        ]

        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=BERT_CONFIG["max_length"],
            padding=False,
        )

        tokenized["labels"] = labels

        return tokenized

    return raw_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=columns_to_remove,
        desc="Tokenizing dataset",
    )



def compute_metrics(eval_pred):
    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(
            labels,
            predictions,
        ),
        "macro_f1": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        ),
    }



def train_bert(dataset, split_name):
    split_config = SPLIT_CONFIG[split_name]

    raw_train_dataset, raw_test_dataset = (
        prepare_split_datasets(
            dataset,
            split_name,
        )
    )

    tokenizer = AutoTokenizer.from_pretrained(
        BERT_CONFIG["model_name"]
    )

    tokenized_train_dataset = tokenize_dataset(
        raw_train_dataset,
        tokenizer,
    )

    tokenized_test_dataset = tokenize_dataset(
        raw_test_dataset,
        tokenizer,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        BERT_CONFIG["model_name"],
        num_labels=BERT_CONFIG["num_labels"],
    )

    model.config.use_cache = False

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
    )

    output_dir = (
        PROJECT_ROOT
        / "models"
        / "bert_checkpoints"
        / split_name
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),

        num_train_epochs=BERT_CONFIG["num_train_epochs"],

        per_device_train_batch_size=(
            BERT_CONFIG["per_device_train_batch_size"]
        ),

        per_device_eval_batch_size=(
            BERT_CONFIG["per_device_eval_batch_size"]
        ),

        learning_rate=BERT_CONFIG["learning_rate"],
        weight_decay=BERT_CONFIG["weight_decay"],
        warmup_steps=BERT_CONFIG["warmup_steps"],

        eval_strategy="epoch",
        save_strategy="epoch",

        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,

        save_total_limit=BERT_CONFIG["save_total_limit"],

        fp16=BERT_CONFIG["use_fp16"],
        gradient_checkpointing=(
            BERT_CONFIG["gradient_checkpointing"]
        ),

        logging_steps=BERT_CONFIG["logging_steps"],
        seed=BERT_CONFIG["seed"],
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_dataset,
        eval_dataset=tokenized_test_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    params = {
        "model_type": "bert",
        "model_name": BERT_CONFIG["model_name"],
        "split_type": split_name,
        "split_column": split_config["column"],
        "split_train_value": split_config["train_value"],
        "split_test_value": split_config["test_value"],
        "train_rows": len(tokenized_train_dataset),
        "test_rows": len(tokenized_test_dataset),
        "num_labels": BERT_CONFIG["num_labels"],
        "max_length": BERT_CONFIG["max_length"],
        "per_device_train_batch_size": (
            BERT_CONFIG["per_device_train_batch_size"]
        ),
        "per_device_eval_batch_size": (
            BERT_CONFIG["per_device_eval_batch_size"]
        ),
        "num_train_epochs": BERT_CONFIG["num_train_epochs"],
        "learning_rate": BERT_CONFIG["learning_rate"],
        "weight_decay": BERT_CONFIG["weight_decay"],
        "warmup_steps": BERT_CONFIG["warmup_steps"],
        "gradient_checkpointing": (
            BERT_CONFIG["gradient_checkpointing"]
        ),
        "fp16": BERT_CONFIG["use_fp16"],
        "seed": BERT_CONFIG["seed"],
        "data_source": str(DATA_PATH),
    }

    run_name = "bert"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)

        mlflow.log_dict(
            params,
            "config/training_config.json",
        )

        mlflow.set_tags({
            "training_status": "formal",
            "model_family": "BERT",
            "data_source": "Snowflake ML_DATASET",
            "data_format": "Parquet",
            "split_type": split_name,
            "python_version": platform.python_version(),
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "mlflow_version": mlflow.__version__,
        })

        print(f"\nStarting BERT training: {split_name}")

        train_result = trainer.train()

        for key, value in train_result.metrics.items():
            if isinstance(value, Number):
                mlflow.log_metric(
                    key,
                    float(value),
                )

        eval_metrics = trainer.evaluate()

        mlflow.log_metrics({
            "accuracy": eval_metrics["eval_accuracy"],
            "macro_f1": eval_metrics["eval_macro_f1"],
            "eval_loss": eval_metrics["eval_loss"],
        })

        trainer.model.cpu()

        mlflow.transformers.log_model(
            transformers_model={
                "model": trainer.model,
                "tokenizer": tokenizer,
            },
            name="model",
            task=TASK,
            registered_model_name=REGISTERED_MODEL_NAME,
            pip_requirements=[
                "mlflow",
                "torch",
                "transformers",
                "accelerate",
                "safetensors",
            ],
        )

        print(f"\nCompleted: BERT + {split_name}")
        print("Accuracy:", eval_metrics["eval_accuracy"])
        print("Macro-F1:", eval_metrics["eval_macro_f1"])
        print("Run ID:", run.info.run_id)

        return {
            "run_id": run.info.run_id,
            "split_name": split_name,
            "accuracy": eval_metrics["eval_accuracy"],
            "macro_f1": eval_metrics["eval_macro_f1"],
        }



if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["in_category", "temporal"],
        default="in_category",
    )

    args = parser.parse_args()

    full_dataset = load_full_dataset()

    train_bert(
        dataset=full_dataset,
        split_name=args.split,
    )