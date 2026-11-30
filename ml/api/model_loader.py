import os
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn.functional as F

from dotenv import load_dotenv
from pyspark.sql import SparkSession
from transformers import AutoModelForSequenceClassification

load_dotenv()

mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI")
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

spark = (
    SparkSession.builder
    .appName("AmazonReviewAPI")
    .master("local[*]")
    .getOrCreate()
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT_ROOT / "models" / "deploy"


lr_model = mlflow.spark.load_model(
    str(MODEL_ROOT / "logistic_regression")
)

svm_model = mlflow.spark.load_model(
    str(MODEL_ROOT / "linear_svm")
)


bert_components = mlflow.transformers.load_model(
    str(MODEL_ROOT / "bert"),
    return_type="components"
)

bert_model = (
    bert_components["model"]
    .to(device)
)

bert_tokenizer = bert_components["tokenizer"]
bert_model.eval()


def predict_spark_model(model, review_text, model_name):
    input_df = spark.createDataFrame(
        [(review_text,)],
        ["REVIEW_TEXT"]
    )

    output_df = model.transform(input_df)
    row = output_df.first()

    predicted_index = int(row["prediction"])

    label_indexer_model = model.stages[-2]
    labels = label_indexer_model.labels

    predicted_rating = int(
        float(labels[predicted_index])
    )

    result = {
        "model": model_name,
        "predicted_rating": predicted_rating
    }

    if "probability" in output_df.columns:
        confidence = float(
            row["probability"][predicted_index]
        )
        result["confidence"] = confidence

    elif "rawPrediction" in output_df.columns:
        scores = np.array(
            row["rawPrediction"].toArray()
        )

        probabilities = np.exp(
            scores - np.max(scores)
        )
        probabilities = probabilities / probabilities.sum()

        result["confidence"] = float(
            probabilities[predicted_index]
        )
        result["confidence_note"] = (
            "SVM confidence is an approximate score, "
            "not a calibrated probability."
        )

    else:
        result["confidence"] = None

    return result


def predict_bert(review_text):
    inputs = bert_tokenizer(
        review_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = bert_model(**inputs)

    probabilities = F.softmax(
        outputs.logits,
        dim=-1
    )

    predicted_label = torch.argmax(
        probabilities,
        dim=-1
    ).item()

    confidence = probabilities[
        0, predicted_label
    ].item()

    return {
        "model": "bert",
        "predicted_rating": predicted_label + 1,
        "confidence": confidence
    }


def predict(review_text, model_name):
    if model_name == "logistic_regression":
        return predict_spark_model(
            lr_model,
            review_text,
            "logistic_regression"
        )

    if model_name == "linear_svm":
        return predict_spark_model(
            svm_model,
            review_text,
            "linear_svm"
        )

    if model_name == "bert":
        return predict_bert(review_text)

    raise ValueError(
        f"Unsupported model: {model_name}"
    )