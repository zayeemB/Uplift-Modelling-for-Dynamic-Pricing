# Uplift Modeling and CATE Prediction API

This repository contains an end-to-end machine learning pipeline for Uplift Modeling, tracking data ingestion, preprocessing, model training, evaluation, and a FastAPI serving layer[cite: 1, 2, 4, 5].

## 📊 Project Overview

The goal of this project is to measure the Conditional Average Treatment Effect (CATE) of marketing campaigns (specifically, a Women's E-Mail campaign) using the Hillstrom dataset[cite: 2, 4]. By predicting the uplift, we can target only the customers who are positively influenced by the campaign, optimizing marketing ROI.

The project employs a **T-Learner (Two-Model) approach**:
* **Model 0 (Control Model)**: Trained exclusively on customers who received no email[cite: 6].
* **Model 1 (Treatment Model)**: Trained exclusively on customers who received the Women's E-Mail[cite: 6].

## 🗄️ Data Pipeline

### Ingestion
The pipeline automatically downloads the Hillstrom dataset using the `sklift` library's `fetch_hillstrom` function if the raw CSV is not found locally[cite: 2]. The target variable for this problem is whether the customer made a `visit`[cite: 2]. The raw dataset is then saved locally to `./data/raw/hillstrom.csv`[cite: 2].

### Preprocessing
To strictly isolate the causal effect of the Women's E-Mail campaign, the preprocessing step drops the "Mens E-Mail" cohort entirely[cite: 4].
* **Treatment Assignment**: Customers in the 'Womens E-Mail' segment are assigned `treatment = 1`, while the control group receives `treatment = 0`[cite: 4].
* **Features Used**: Data points mapped as features include `recency`, `history`, `mens`, `womens`, `zip_code`, `newbie`, and `channel`[cite: 4].
* **Encoding**: Categorical features are converted into multiple binary columns via one-hot encoding, dropping the first column to avoid multicollinearity[cite: 4]. All feature matrices and labels are saved in an `.npz` file[cite: 4].

## 🧠 Model Training & Evaluation

The system supports evaluating multiple base classifiers: Logistic Regression (balanced), RBF Kernel SVM (calibrated to output probabilities), and Histogram Gradient Boosting[cite: 3]. The dataset is split using an 85% train and 15% test ratio for evaluation[cite: 5, 6].

### Standard Classification Metrics
Standard ROC curves are generated to compare the general predictive power of the underlying algorithms[cite: 3]. The resulting graph is saved locally.

![ROC Curve Comparison](./metrics/roc_curve_comparison.png)

### Uplift Evaluation
For the core pipeline, the framework trains the T-Learner (Baseline vs. Treatment) and measures its uplift capability using the **Qini Area Under the Uplift Curve (AUQC)** metric from `sklift`[cite: 6]. The baseline and treatment models are then successfully exported as `model_0.joblib` and `model_1.joblib` respectively for inference use[cite: 6].

![Qini Curve](./metrics/qini_curve_perfet.png)

## 🚀 FastAPI Inference

The service exposes a FastAPI application titled "Uplift CATE API" with a `/predict_uplift` POST endpoint[cite: 1]. To optimize performance, the server loads both trained models into memory just once upon startup[cite: 1].

### Endpoint: `POST /predict_uplift`

**Request Payload Example**:
```json
{
  "recency": 10,
  "history": 142.50,
  "channel": "Web",
  "zip_code": "Urban",
  "mens": true,
  "womens": false,
  "newbie": true
}
```

**Logic**:
1. Converts the incoming payload and reindexes it to match the exact training columns, automatically filling any missing categorical columns with zeros[cite: 1].
2. Computes the probability of a visit under control conditions (`prob_0`) and under treatment conditions (`prob_1`)[cite: 1].
3. Calculates the CATE score by subtracting the control probability from the treatment probability (`prob_1 - prob_0`)[cite: 1].
4. Generates a business recommendation, returning "target" if the CATE score is greater than 0.05, otherwise returning "do_not_target"[cite: 1].

**Response Example**:
```json
{
  "control_probability": 0.1245,
  "treatment_probability": 0.1983,
  "cate_score": 0.0738,
  "recommendation": "target"
}
```