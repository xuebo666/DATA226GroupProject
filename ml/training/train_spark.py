from pathlib import Path
import platform

import mlflow
import pyspark

from pyspark.sql import SparkSession
from pyspark.sql.functions import col

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    LogisticRegression,
    LinearSVC,
    OneVsRest,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import (
    RegexTokenizer,
    StopWordsRemover,
    HashingTF,
    IDF,
    StringIndexer,
)



PROJECT_ROOT = Path(__file__).resolve().parents[1]
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
DATA_PATH = PROJECT_ROOT / "data" / "formal" / "ml_dataset.parquet"

tracking_uri = f"sqlite:///{MLFLOW_DB.as_posix()}"

mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("amazon-review-rating-formal")



COMMON_PARAMS = {
    "tokenizer_pattern": r"\W+",
    "tokenizer_min_token_length": 2,
    "tokenizer_to_lowercase": True,
    "stopwords_case_sensitive": False,
    "hashing_tf_num_features": 50000,
    "hashing_tf_binary": False,
    "idf_min_doc_freq": 0,
    "label_handle_invalid": "keep",
    "label_string_order_type": "frequencyDesc",
    "num_classes": 5,
}

LR_PARAMS = {
    "lr_max_iter": 50,
    "lr_reg_param": 0.1,
    "lr_elastic_net_param": 0.0,
    "lr_fit_intercept": True,
    "lr_standardization": True,
    "lr_family": "auto",
    "lr_threshold": 0.5,
    "lr_tol": 1e-6,
}

SVM_PARAMS = {
    "svm_max_iter": 30,
    "svm_reg_param": 0.1,
    "svm_fit_intercept": True,
    "svm_standardization": True,
    "svm_threshold": 0.0,
    "svm_tol": 1e-6,
    "svm_classifier_wrapper": "OneVsRest",
    "svm_num_binary_classifiers": 5,
    "svm_parallelism": 1,
}



spark = (
    SparkSession.builder
    .appName("AmazonReviewFormalTraining")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("Project root:", PROJECT_ROOT)
print("MLflow URI:", mlflow.get_tracking_uri())
print("Spark version:", spark.version)



df = spark.read.parquet(str(DATA_PATH))

print("\nData schema:")
df.printSchema()

print("Total rows:", df.count())

print("\nIn-category split:")
df.groupBy("IN_CATEGORY_SPLIT") \
  .count() \
  .orderBy("IN_CATEGORY_SPLIT") \
  .show()

print("\nTemporal split:")
df.groupBy("TEMPORAL_SPLIT") \
  .count() \
  .orderBy("TEMPORAL_SPLIT") \
  .show()

print("\nRating distribution:")
df.groupBy("STAR_RATING") \
  .count() \
  .orderBy("STAR_RATING") \
  .show()

print("\nCategory distribution:")
df.groupBy("CATEGORY") \
  .count() \
  .orderBy("CATEGORY") \
  .show()



in_category_train_df = df.filter(
    col("IN_CATEGORY_SPLIT") == "train"
)

in_category_test_df = df.filter(
    col("IN_CATEGORY_SPLIT") == "test"
)

temporal_train_df = df.filter(
    col("TEMPORAL_SPLIT") == "train"
)

temporal_test_df = df.filter(
    col("TEMPORAL_SPLIT") == "test"
)

print("\nPrepared splits:")
print("In-category train:", in_category_train_df.count())
print("In-category test:", in_category_test_df.count())
print("Temporal train:", temporal_train_df.count())
print("Temporal test:", temporal_test_df.count())



def build_logistic_pipeline():
    tokenizer = RegexTokenizer(
        inputCol="REVIEW_TEXT",
        outputCol="words",
        pattern=COMMON_PARAMS["tokenizer_pattern"],
        minTokenLength=COMMON_PARAMS["tokenizer_min_token_length"],
        toLowercase=COMMON_PARAMS["tokenizer_to_lowercase"],
    )

    remover = StopWordsRemover(
        inputCol="words",
        outputCol="filtered_words",
        caseSensitive=COMMON_PARAMS["stopwords_case_sensitive"],
    )

    hashing_tf = HashingTF(
    inputCol="filtered_words",
    outputCol="tf",
    numFeatures=COMMON_PARAMS["hashing_tf_num_features"],
    binary=COMMON_PARAMS["hashing_tf_binary"],
    )

    idf = IDF(
        inputCol="tf",
        outputCol="features",
        minDocFreq=COMMON_PARAMS["idf_min_doc_freq"],
    )

    label_indexer = StringIndexer(
        inputCol="STAR_RATING",
        outputCol="label",
        handleInvalid=COMMON_PARAMS["label_handle_invalid"],
        stringOrderType=COMMON_PARAMS["label_string_order_type"],
    )

    classifier = LogisticRegression(
        featuresCol="features",
        labelCol="label",
        maxIter=LR_PARAMS["lr_max_iter"],
        regParam=LR_PARAMS["lr_reg_param"],
        elasticNetParam=LR_PARAMS["lr_elastic_net_param"],
        fitIntercept=LR_PARAMS["lr_fit_intercept"],
        standardization=LR_PARAMS["lr_standardization"],
        family=LR_PARAMS["lr_family"],
        threshold=LR_PARAMS["lr_threshold"],
        tol=LR_PARAMS["lr_tol"],
    )

    return Pipeline(
        stages=[
            tokenizer,
            remover,
            hashing_tf,
            idf,
            label_indexer,
            classifier,
        ]
    )


def build_svm_pipeline():
    tokenizer = RegexTokenizer(
        inputCol="REVIEW_TEXT",
        outputCol="words",
        pattern=COMMON_PARAMS["tokenizer_pattern"],
        minTokenLength=COMMON_PARAMS["tokenizer_min_token_length"],
        toLowercase=COMMON_PARAMS["tokenizer_to_lowercase"],
    )

    remover = StopWordsRemover(
        inputCol="words",
        outputCol="filtered_words",
        caseSensitive=COMMON_PARAMS["stopwords_case_sensitive"],
    )

    hashing_tf = HashingTF(
        inputCol="filtered_words",
        outputCol="tf",
        numFeatures=COMMON_PARAMS["hashing_tf_num_features"],
        binary=COMMON_PARAMS["hashing_tf_binary"],
        )

    idf = IDF(
        inputCol="tf",
        outputCol="features",
        minDocFreq=COMMON_PARAMS["idf_min_doc_freq"],
    )

    label_indexer = StringIndexer(
        inputCol="STAR_RATING",
        outputCol="label",
        handleInvalid=COMMON_PARAMS["label_handle_invalid"],
        stringOrderType=COMMON_PARAMS["label_string_order_type"],
    )

    binary_svm = LinearSVC(
        featuresCol="features",
        labelCol="label",
        maxIter=SVM_PARAMS["svm_max_iter"],
        regParam=SVM_PARAMS["svm_reg_param"],
        fitIntercept=SVM_PARAMS["svm_fit_intercept"],
        standardization=SVM_PARAMS["svm_standardization"],
        threshold=SVM_PARAMS["svm_threshold"],
        tol=SVM_PARAMS["svm_tol"],
    )

    classifier = OneVsRest(
        classifier=binary_svm,
        featuresCol="features",
        labelCol="label",
        predictionCol="prediction",
        parallelism=SVM_PARAMS["svm_parallelism"],
    )

    return Pipeline(
        stages=[
            tokenizer,
            remover,
            hashing_tf,
            idf,
            label_indexer,
            classifier,
        ]
    )



REGISTERED_MODEL_NAMES = {
    "logistic_regression": "amazon-review-logistic-regression",
    "linear_svm": "amazon-review-linear-svm",
}

def run_spark_model(
    model_name,
    pipeline,
    train_df,
    test_df,
    split_name,
):
    accuracy_evaluator = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="accuracy",
    )

    f1_evaluator = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="f1",
    )

    run_name = f"{model_name}"

    with mlflow.start_run(run_name=run_name) as run:
        train_rows = train_df.count()
        test_rows = test_df.count()

        params = {
            "model_type": model_name,
            "split_type": split_name,
            "train_rows": train_rows,
            "test_rows": test_rows,
            **COMMON_PARAMS,
        }

        if model_name == "logistic_regression":
            params.update(LR_PARAMS)

        elif model_name == "linear_svm":
            params.update(SVM_PARAMS)

        mlflow.log_params(params)

        mlflow.log_dict(
            params,
            "config/training_config.json",
        )

        mlflow.set_tags({
            "training_status": "formal",
            "data_source": "Snowflake ML_DATASET",
            "data_format": "Parquet",
            "split_type": split_name,
            "model_type": model_name,
            "python_version": platform.python_version(),
            "pyspark_version": pyspark.__version__,
            "mlflow_version": mlflow.__version__,
        })

        print(f"\nTraining: {run_name}_{split_name}")

        model = pipeline.fit(train_df)
        predictions = model.transform(test_df)

        accuracy = accuracy_evaluator.evaluate(predictions)
        macro_f1 = f1_evaluator.evaluate(predictions)

        mlflow.log_metrics({
            "accuracy": accuracy,
            "macro_f1": macro_f1,
        })
        

        mlflow.spark.log_model(
            model,
            "model",
            registered_model_name=REGISTERED_MODEL_NAMES[model_name],
        )

        print(f"\nCompleted: {run_name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro-F1: {macro_f1:.4f}")
        print(f"Run ID: {run.info.run_id}")

        del predictions
        del model
        spark.catalog.clearCache()
        
        return {
            "run_id": run.info.run_id,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
        }


logistic_in_category_result = run_spark_model(
    model_name="logistic_regression",
    pipeline=build_logistic_pipeline(),
    train_df=in_category_train_df,
    test_df=in_category_test_df,
    split_name="in_category",
)


# svm_in_category_result = run_spark_model(
#     model_name="linear_svm",
#     pipeline=build_svm_pipeline(),
#     train_df=in_category_train_df,
#     test_df=in_category_test_df,
#     split_name="in_category",
# )


logistic_temporal_result = run_spark_model(
    model_name="logistic_regression",
    pipeline=build_logistic_pipeline(),
    train_df=temporal_train_df,
    test_df=temporal_test_df,
    split_name="temporal",
)


# svm_temporal_result = run_spark_model(
#     model_name="linear_svm",
#     pipeline=build_svm_pipeline(),
#     train_df=temporal_train_df,
#     test_df=temporal_test_df,
#     split_name="temporal",
# )