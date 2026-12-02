# Amazon Review Rating Prediction

**DATA 226 Group Project · San José State University · Fall 2026**

An end-to-end data and machine learning pipeline that predicts a review's star rating (1–5) from its text. It uses **18 million Amazon reviews** from four product categories.

**Stack:** Spark · Snowflake · dbt · MLflow · Spark ML · BERT · FastAPI · Streamlit · Docker

## 1. Team

Ching-tu Huang

Xuebo Zhou

## 2. Problem statement

Star ratings are easy to compare, but the reasons behind them are in the review text. Customers may also describe different products in different ways.

**Main question:** Can review text alone predict a 1–5 star rating, and what in the data makes that prediction hard to trust?

| Part | Question | Approach | Status |
|---|---|---|---|
| 1. Prediction | How well do LR, SVM and BERT predict the rating from text? | Train on review text, evaluate on held-out reviews | Balanced demo run on all categories together (BERT 59.0% accuracy). Per-category results are still to do. |
| 2. Data risks | What could make a model's score misleading? | EDA on all 18M reviews | Done: ratings are mostly 5 stars, categories cover different years, and some reviews state the rating in the text. |
| 3. Change over time | Does a model trained on older reviews work on newer ones? | Train on 2000–2012, test on 2013–2015 | Splits and training scripts built; no results are saved in this repository. |

## 3. Dataset

**Source:** [Amazon US Customer Reviews](https://www.kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset) on Kaggle. We use four of its tab-separated (TSV) files.

| Category | Raw rows | Clean rows | Years | Average rating | 5-star reviews |
|---|---:|---:|---|---:|---:|
| Books | 3,105,520 | 3,105,433 | 1995–2005 | 4.18 | 60.1% |
| Music | 4,751,577 | 4,748,339 | 1995–2015 | 4.44 | 69.2% |
| Video/DVD | 5,069,140 | 5,063,668 | 1996–2015 | 4.30 | 65.7% |
| Digital Ebooks | 5,101,693 | 5,101,681 | 1999–2013 | 4.24 | 57.9% |
| **Total** | **18,027,930** | **18,019,121** | **1995–2015** | **4.30** | **63.4%** |

Cleaning removed 8,809 rows (0.05%). The years describe the files we used, not every Amazon review in each category.

- **Target:** `star_rating` (1–5)
- **Model input:** `review_text` (headline + body)
- **Other fields used in the analysis:** category, date, word count, helpful votes and verified purchase

## 4. Architecture

```mermaid
flowchart LR
    K[Kaggle<br/>4 TSV files] --> S[Spark<br/>clean and combine]
    S --> P[Parquet<br/>partitioned by category]
    P --> R[(Snowflake RAW)]
    R --> D[dbt<br/>STAGING and MARTS]
    D --> E[EDA notebooks<br/>charts and tables]
    D --> X[Parquet export<br/>ML_DATASET]
    X --> T[Model training<br/>LR, SVM, BERT]
    T --> M[MLflow<br/>runs and models]
    M --> A[FastAPI]
    A <--> U[Streamlit app]
```

| Layer | Tools | Purpose |
|---|---|---|
| Ingestion | KaggleHub | Download and check the source files |
| Processing | Spark, Parquet | Clean and combine 18M reviews |
| Warehouse | Snowflake | Store and query the data |
| Transformation | dbt | Build and test tables and data splits |
| Analysis | SQL, pandas, scikit-learn, Matplotlib | Explore ratings, trends and language |
| Machine learning | Spark ML, PyTorch, Transformers, MLflow | Train models and track runs |
| Serving | FastAPI, Streamlit, Docker | Return and display predictions |

## 5. Database schema

**Database:** `DATA226GROUPPROJECT`. These are the production schemas.

| Schema | Object | Type | Rows | Purpose |
|---|---|---|---:|---|
| `RAW` | `REVIEWS` | Table | 18,019,121 | Cleaned reviews loaded from Spark |
| `STAGING` | `STG_REVIEWS` | View | 18,019,121 | Set data types, trim text and remove null text |
| `MARTS` | `FCT_REVIEWS` | Table | 18,019,121 | Reviews plus fields for analysis |
| `MARTS` | `SPLIT_IN_CATEGORY` | Table | 18,019,121 | Train/test labels for Experiment 1 |
| `MARTS` | `SPLIT_TEMPORAL` | Table | 18,019,121 | Train/test/excluded labels for Experiment 3 |
| `MARTS` | `CROSS_CATEGORY_PAIRS` | Table | 12 | Category pairs for Experiment 2 |
| `MARTS` | `ML_DATASET` | Table | 900,417 | Repeatable sample of about 5% for modeling |

```mermaid
flowchart LR
    RAW[RAW.REVIEWS] --> STG[STAGING.STG_REVIEWS]
    STG --> FCT[MARTS.FCT_REVIEWS]
    STG --> INC[MARTS.SPLIT_IN_CATEGORY]
    STG --> TMP[MARTS.SPLIT_TEMPORAL]
    STG --> PAIRS[MARTS.CROSS_CATEGORY_PAIRS]
    FCT --> ML[MARTS.ML_DATASET]
    INC --> ML
    TMP --> ML
```

`review_id` identifies each review and joins the review tables. dbt tests check that it is unique and not null; these are not enforced database keys.

<details>
<summary><b>Main columns</b></summary>

**`RAW.REVIEWS`** (`STG_REVIEWS` has the same 12 fields, with data types set by dbt)

| Column | Raw type | Description |
|---|---|---|
| `review_id` | STRING | Review ID |
| `product_id` | STRING | Product ID |
| `customer_id` | NUMBER | Customer ID |
| `category` | STRING | Product category |
| `star_rating` | NUMBER(1,0) | Rating from 1 to 5 (target) |
| `helpful_votes`, `total_votes` | NUMBER | Vote counts |
| `verified_purchase` | BOOLEAN | Whether the purchase was verified |
| `review_date` | DATE | Review date |
| `review_year` | NUMBER(4,0) | Review year |
| `review_text` | STRING | Cleaned headline + body |
| `word_count` | NUMBER | Words in the cleaned text |

**`FCT_REVIEWS`** adds:

- `rating_class`: negative (1–2 stars), neutral (3) or positive (4–5)
- `char_count`
- `helpful_ratio`: helpful votes ÷ total votes; null if there are no votes

**`ML_DATASET`** includes the review text, rating, rating class, category, dates and other review fields, plus `in_category_split` and `temporal_split`. It leaves out the product and customer IDs.

</details>

## 6. Implementation: ETL and ELT

The pipeline uses **ETL before the warehouse** and **ELT inside it**.

### ETL: Kaggle → Spark → Snowflake

1. **Extract:** download the four files, then check their headers, sizes and row counts.
2. **Transform with Spark:**
   - Read the files with a fixed schema and drop rows missing required fields or with invalid ratings.
   - Remove duplicate `review_id`s within each category file.
   - Combine the headline and body, remove HTML, tidy spaces and convert the text to lowercase.
   - Drop reviews with fewer than three words.
   - Parse dates, add the review year and word count, and convert the verified-purchase field to true/false.
   - Save the results as Parquet, partitioned by category.
3. **Load:** upload **7.68 GB** of Parquet to a Snowflake stage with `PUT`, then use `COPY INTO` to load `RAW.REVIEWS`. Each category's row count matches Spark.

### ELT: transform in Snowflake with dbt

1. `STG_REVIEWS` sets data types, trims the text and removes rows with null text.
2. `FCT_REVIEWS` adds fields for analysis.
3. The split models assign repeatable train/test labels. Random splits use a hash of `review_id`, not a new random draw each time.
4. `ML_DATASET` joins the reviews and split labels, then keeps about 5% of reviews using another hash.

| Temporal split | Years | Reviews | Share |
|---|---|---:|---:|
| Excluded | Before 2000 | 579,582 | 3.2% |
| Train | 2000–2012 | 10,146,467 | 56.3% |
| Test | 2013–2015 | 7,293,072 | 40.5% |

**Data quality:** the saved production dbt run built **all 6 models and passed all 28 tests**. The tests check required fields, unique IDs, allowed values, the 80/20 split ratio and that the training and test years don't overlap. They don't check for target leakage or model quality.

The split settings and sample size are in [`dbt/dbt_project.yml`](dbt/dbt_project.yml).

## 7. Visualization: EDA

The ratings analysis uses all 18M reviews. The word analysis uses up to 150,000 reviews per category from `ML_DATASET`, excluding 3-star reviews. All outputs are in [`notebooks/reports`](notebooks/reports).

### Most reviews are positive

![Rating distribution by category](notebooks/reports/figures/rating_distribution.png)

Overall, **63.4% of reviews have 5 stars** and only 9.9% have 1–2 stars. A model that always guessed 5 stars would be about 63% accurate on the full data, so accuracy alone isn't enough.

### Reviews changed over time

![Review trends over time](notebooks/reports/figures/trends_over_time.png)

By 2015, Music and Video/DVD reviews were shorter and more often verified than in the mid-2000s. Average ratings in both categories were also higher.

### The categories cover different years

![Review coverage by category and year](notebooks/reports/figures/category_year_heatmap.png)

Books ends in 2005, while almost all Digital Ebooks reviews are from 2008–2013. Differences between these categories could therefore come from the product type, the time period or both. Books also has **no reviews in the temporal test period**.

### Negative language is more widely shared

![Top terms by category](notebooks/reports/figures/top_terms_by_category.png)

We used log-odds z-scores to find the terms most associated with high (4–5 star) and low (1–2 star) ratings, then compared each category's top 100. On average, two categories share **57.3 low-rating terms** but only **41.7 high-rating terms**. This suggests that negative language is more widely shared, but it doesn't prove that models transfer between categories.

### Some reviews include the rating in their text

In a separate 10% sample (1,802,532 reviews), we checked how many reviews start with a phrase from "one star" to "five stars". **6.16%** do, and the number matches the actual rating **99.79%** of the time. This is **target leakage**: the model can read the answer instead of learning from the review.

| Category | Reviews starting with a star phrase |
|---|---:|
| Video/DVD | 13.68% |
| Music | 8.66% |
| Books | 0.06% |
| Digital Ebooks | 0.06% |

In the same sample, these phrases start **0.10%** of reviews in the temporal training years, but **15.08%** in the test years. We haven't removed them or measured how they affect model scores. This one-time check isn't in the notebooks, so it needs to be added before final training.

<details>
<summary><b>More EDA charts</b></summary>

**Review length by rating**

![Review length by rating](notebooks/reports/figures/length_by_rating.png)

**Helpful votes by rating**

![Helpful votes by rating](notebooks/reports/figures/helpful_by_rating.png)

**Average rating by verified purchase**

![Average rating by verified purchase](notebooks/reports/figures/verified_avg_rating.png)

</details>

## 8. Implementation: machine learning

We compare three ways to predict one of five star ratings. This table describes the **full training scripts**:

| | Logistic Regression | Linear SVM | BERT |
|---|---|---|---|
| **Text input** | TF-IDF | TF-IDF | BERT tokens, up to 128 |
| **Method** | Spark ML Logistic Regression | One-vs-rest `LinearSVC` | Fine-tuned `bert-base-uncased` |
| **Training data** | Full training split | About 5,000 reviews per rating | Full training split |
| **Main settings** | 50 iterations, regularization 0.1 | 50 iterations, regularization 0.1 | 3 epochs, batch size 32, learning rate 2e-5 |

For LR and SVM, the steps are `RegexTokenizer` → `StopWordsRemover` → `HashingTF` (50,000 features) → `IDF` → classifier. MLflow tracks settings, metrics and models. `select_champions.py` chooses a run for each model type and exports it for deployment.

### Demo results

The saved results are from a **class-balanced demo** with 25,000 training reviews and 25,000 test reviews (5,000 per rating in each). All four categories are combined. The notebook uses `CountVectorizer` instead of `HashingTF` for LR and SVM, and trains BERT for one epoch.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| **BERT** | **59.0%** | **0.587** |
| Logistic Regression | 46.0% | 0.456 |
| Linear SVM | 44.7% | 0.439 |

Guessing at random would be about 20% accurate on this balanced test set. **These are demo results, not final results**, and don't show how the models would perform on the real rating mix. They are from the runs logged to MLflow. The star phrases were still in the text.

### Evaluation limits

- **F1 scores:** Spark's `"f1"` is weighted F1, although the LR and SVM scripts save it as `macro_f1`. BERT uses true macro F1. Weighted and macro F1 are equal on the balanced demo test set, but not generally on imbalanced data.
- **Model selection:** BERT picks its best epoch using the test set. The champion script also uses test scores and can compare runs from different splits. We need a separate validation set.
- **Different training data:** the SVM script uses much less data than LR and BERT, and its sample is balanced. Its in-category run is also turned off.
- **Negation:** Spark's default stop words remove "not" and "no" for LR and SVM. EDA found that both words are linked to low ratings.
- **Long reviews:** BERT reads up to 128 tokens. In the 10% sample, 41.9% of Books reviews have more than 128 words, compared with 16.7% of Digital Ebooks reviews.

## 9. Model deployment and inference

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit (port 8501)
    participant API as FastAPI (port 8000)
    participant Model as LR, SVM or BERT
    User->>UI: Enter a review and choose a model
    UI->>API: POST /predict
    API->>Model: Run the selected model
    Model-->>API: Rating and confidence
    API-->>UI: JSON response
    UI-->>User: Show the prediction
```

The API loads all three models when it starts. Streamlit lets users choose a model, enter a review, and see the predicted rating and confidence.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Show the API status, device and available models |
| `POST` | `/predict` | Predict a review's rating |

**Example request**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review": "This product is excellent and very useful.", "model": "bert"}'
```

The `model` value can be `logistic_regression`, `linear_svm` or `bert` (default).

**Example response**

```json
{
  "model": "bert",
  "predicted_rating": 5,
  "confidence": 0.836
}
```

The rating and confidence come from the demo notebook (confidence rounded); the response uses the API's format. The Docker image's models may give different results. SVM confidence is an approximate score, **not a calibrated probability**.

## 10. Conclusion

### Summary

- We built a pipeline from raw data to a prediction app, using **18,019,121 cleaned reviews**.
- The row counts in Snowflake match Spark, and the saved production dbt run passed all 28 tests.
- In the balanced demo, BERT scored highest, with **59.0% accuracy**.
- EDA suggests that negative language is more widely shared across categories. We still need the cross-category experiment to test whether models transfer.

### Lessons learned

1. **Passing data tests doesn't guarantee fair model evaluation.** Our dbt tests passed, but the review text still contained some ratings.
2. **Category differences can also be time differences.** Books and Digital Ebooks mostly cover different years.
3. **Accuracy needs context.** Most reviews have 5 stars, so we also need macro F1, per-class results and a simple baseline.
4. **Fair comparisons need the same data and metrics.** Otherwise, differences between models can be misleading.

### Future work

1. Remove star phrases, add a dbt leakage test and measure the effect on scores.
2. Add a validation set and calculate true macro F1 and per-class metrics for every model.
3. Run all 12 cross-category pairs, controlling for time where possible. The current Books and Digital Ebooks files barely overlap, so that comparison needs more data.
4. Report results by category and use matching training data for each model.
5. Keep negation words, test word pairs and try a longer BERT input.
6. Record which model versions are deployed, pin package versions and explain predictions.

## 11. How to run

### Option A: run the app

You need Docker and an internet connection. The app uses prebuilt images, so you don't need the dataset or a Snowflake account.

```bash
git clone https://github.com/xuebo666/DATA226GroupProject.git
cd DATA226GroupProject/ml
docker compose up
```

- **App:** <http://localhost:8501>
- **API docs:** <http://localhost:8000/docs>

The first start can take a while because the API loads Spark and BERT. Wait until it is ready before making a prediction. Press `Ctrl+C` to stop.

**Apple Silicon:** if Docker can't find an ARM64 image, run:

```bash
DOCKER_DEFAULT_PLATFORM=linux/amd64 docker compose up
```

### Option B: run the full pipeline

You need Python, Java 17, about **25 GB** of free disk space and access to the project's Snowflake role, warehouse and database. A GPU is strongly recommended for BERT. Only the dbt package versions are pinned. Run each step from the repository root unless noted.

**1. Install the packages** (using separate environments for dbt and ML can help avoid version conflicts)

```bash
pip install jupyter kagglehub pyspark pandas pyarrow matplotlib scikit-learn \
  python-dotenv "snowflake-connector-python[pandas]" \
  mlflow torch transformers datasets accelerate safetensors
pip install -r dbt/requirements-dbt.txt
```

**2. Create a `.env` file in the repository root.** Git ignores this file. **Never commit credentials.**

```dotenv
SNOWFLAKE_ACCOUNT=<account>
SNOWFLAKE_USER=<user>
SNOWFLAKE_PASSWORD=<password>
SNOWFLAKE_ROLE=PROJECT_ROLE
SNOWFLAKE_WAREHOUSE=COMPUTE_WH
SNOWFLAKE_DATABASE=DATA226GROUPPROJECT
SNOWFLAKE_SCHEMA=MARTS
```

**3. Prepare and load the data.** Start Jupyter from `notebooks/`, because the notebooks use relative paths:

```bash
cd notebooks
jupyter notebook
```

Run `01_Data Ingestion.ipynb`, then `02_spark_cleaning.ipynb`. Only one person should run `03_load_snowflake.ipynb`, using their own connection settings.

> **Warning:** notebook 03 replaces the shared `RAW.REVIEWS` table. Skip it if the data is already loaded.

**4. Build and test the dbt models.** dbt doesn't read `.env` automatically, so set these variables in your terminal first:

```bash
cd dbt
export SNOWFLAKE_ACCOUNT="<account>"
export SNOWFLAKE_USER="<user>"
read -rs SNOWFLAKE_PASSWORD && export SNOWFLAKE_PASSWORD   # type the password, then press Enter
dbt build --profiles-dir .                  # your own development schema
```

Only run this when the team is ready to update the shared production tables:

```bash
dbt build --profiles-dir . --target prod
```

**5. Run the EDA.** In Jupyter, use your own connection settings to run `04a_eda_ratings.ipynb` and `04b_eda_words.ipynb`. They read the production tables.

**6. Export the data and train the models.** The export also reads the production table.

```bash
python ml/data/export_snowflake.py
python ml/training/train_lr.py                        # in-category and temporal
python ml/training/train_svm.py                       # in-category and temporal
python ml/training/train_bert.py --split in_category
python ml/training/train_bert.py --split temporal
```

Fix the [evaluation limits](#evaluation-limits) and [star phrases](#some-reviews-include-the-rating-in-their-text) before using the results as final. `train_spark.py` overlaps with the separate training scripts, so this workflow doesn't use it.

**7. Export the models**

```bash
python ml/training/select_champions.py
```

This needs a finished, registered run for each model type and replaces the matching models in `ml/models/deploy/`. Git ignores that folder. To use the new models in Docker, build a new API image and update the image name in `ml/compose.yaml`; `docker compose up` alone still uses the prebuilt image.

## 12. Repository structure

```text
DATA226GroupProject/
├── dbt/
│   ├── macros/               # Schema naming
│   ├── models/
│   │   ├── staging/          # Source definition and STG_REVIEWS
│   │   └── marts/            # Reviews, splits and ML_DATASET
│   ├── tests/                # Custom split tests
│   ├── dbt_project.yml       # Split and sample settings
│   └── profiles.yml          # Connection settings from environment variables
├── ml/
│   ├── api/                  # FastAPI and model loading
│   ├── data/                 # Snowflake export
│   ├── notebook/             # Model demo
│   ├── streamlit/            # Web app
│   ├── training/             # Training and model selection
│   ├── Dockerfile.api
│   ├── Dockerfile.streamlit
│   └── compose.yaml          # Runs the prebuilt app images
├── notebooks/
│   ├── 01_Data Ingestion.ipynb
│   ├── 02_spark_cleaning.ipynb
│   ├── 03_load_snowflake.ipynb
│   ├── 04a_eda_ratings.ipynb
│   ├── 04b_eda_words.ipynb
│   └── reports/              # EDA charts and tables
├── LICENSE
└── README.md
```

The data, MLflow files and trained models aren't stored in Git.

## License

The code is available under the [MIT License](LICENSE). The dataset has its own terms; check its Kaggle page before using or sharing it.
