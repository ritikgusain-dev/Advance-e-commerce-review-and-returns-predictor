# Advanced E-Commerce Review & Returns Predictor

## Project Workflow
1. Load e-commerce review data.
2. Clean review text and generate features.
3. Train return prediction and review analysis models.
4. Build a Flask web app for inference.
5. Display business insights and risk score.

## Folder Structure
project/
├── app.py
├── models/
│   ├── train_models.py
│   ├── return_model_lr.pkl
│   ├── return_model_rf.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── sentiment_model_nb.pkl
│   ├── sentiment_model_lr.pkl
│   └── fake_model_rf.pkl
├── utils/
│   ├── data_utils.py
│   └── text_utils.py
├── datasets/
│   └── sample_ecommerce_reviews.csv
├── templates/
│   └── index.html
├── static/
│   ├── style.css
│   └── app.js
└── requirements.txt

## Dataset Explanation
- `category`: product category label.
- `price`: product price.
- `discount`: discount rate in percent.
- `rating`: user rating out of 5.
- `delivery_time`: shipping days.
- `review_text`: customer review content.
- `returned`: return label for supervised training.
- `fake_review`: suspicious review label.
- `sentiment`: positive or negative sentiment label.

## Model Explanation
- Return prediction: Logistic Regression and Random Forest.
- Sentiment analysis: Naive Bayes and Logistic Regression.
- Fake review detection: Random Forest.
- Text processing: TF-IDF vectorization.

## Training Pipeline
1. Load data from `datasets/sample_ecommerce_reviews.csv`.
2. Clean text using basic NLP preprocessing.
3. Create features: review length, sentiment counts, rating deviation.
4. Train classifiers and save models with `joblib`.

## Evaluation Metrics
- Accuracy: measured for each model.
- Classification report: used for return prediction.
- Compare models on the same dataset.

## Feature Engineering Explanation
- `review_length`: number of words after cleaning.
- `positive_word_count`: count of positive words.
- `negative_word_count`: count of negative words.
- `rating_deviation`: difference from category base rating.
- `discount`: percent discount.
- `sentiment_score`: simple score from positive/negative words.

## Step-by-Step Implementation Roadmap
1. Install dependencies: `pip install -r requirements.txt`.
2. Put dataset in `datasets/` or use sample CSV.
3. Train models: `python models/train_models.py`.
4. Run the app: `python app.py`.
5. Open `http://127.0.0.1:5000/` in a browser.

## Notes
- This project is designed for 2nd-year BTech CSE students.
- The UI is intentionally simple.
- The focus is on ML concepts, not production systems.
