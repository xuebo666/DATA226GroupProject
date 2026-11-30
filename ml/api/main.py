from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from api.model_loader import (
    device,
    predict
)


app = FastAPI(
    title="Amazon Review Rating API"
)


class ReviewRequest(BaseModel):
    review: str
    model: Literal[
        "logistic_regression",
        "linear_svm",
        "bert"
    ] = "bert"


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "device": str(device),
        "available_models": [
            "logistic_regression",
            "linear_svm",
            "bert"
        ]
    }


@app.post("/predict")
def predict_review(request: ReviewRequest):
    if not request.review.strip():
        raise HTTPException(
            status_code=400,
            detail="Review cannot be empty."
        )

    try:
        return predict(
            request.review,
            request.model
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )