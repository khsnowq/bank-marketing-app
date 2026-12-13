# BankInsight — Term Deposit Predictor

BankInsight is an interactive machine learning web application that predicts whether a bank client is likely to subscribe to a term deposit based on customer information, financial characteristics, and marketing campaign history.

## Live Application

Access the deployed BankInsight application:

[Launch BankInsight](https://bankinsight-group61.streamlit.app/)

No installation or authentication is required.

## Project Information

- Course: Introduction to Machine Learning
- Group: 61
- Year: 2026
- Dataset: UCI Bank Marketing
- Dataset size: 45,211 records

## Machine Learning Model

The application uses a pre-trained Balanced Decision Tree classifier with a maximum depth of 6 and balanced class weights.

The model was selected based on its F1-score among the evaluated models.

## Model Performance

| Metric | Value |
|---|---:|
| Accuracy | 82.26% |
| Precision | 33.90% |
| Recall | 54.35% |
| F1-score | 0.4176 |

## Application Features

- Interactive customer assessment
- Term deposit subscription prediction
- Predefined demonstration profiles
- Automatic data preprocessing
- Model performance dashboard
- Confusion matrix visualization
- Class distribution visualization
- Feature importance analysis
- Responsive user interface

## Deployment Validation

The application was tested on 9,043 held-out records. All predictions matched the original notebook predictions, achieving 100% prediction consistency.

Prediction consistency does not represent model accuracy.

## Technologies

Python, Streamlit, Scikit-learn, Pandas, NumPy, Joblib, Altair.

## Run Locally

1. Install the required dependencies:

   `pip install -r requirements.txt`

2. Launch the application:

   `python -m streamlit run app.py`

3. Open `http://localhost:8501` in your browser.

## Disclaimer

This application was developed for educational purposes and is not intended for real-world banking decisions.