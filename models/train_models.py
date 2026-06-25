import os
import sys
import joblib
import numpy as np

# Add parent directory to path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from utils.data_utils import load_dataset, prepare_text_data, build_return_dataset, split_data

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "datasets", "ecommerce_reviews.csv")
MODEL_DIR = BASE_DIR


def train_models():
    df = load_dataset(DATA_PATH)
    X_return, y_return = build_return_dataset(df)
    X_train_return, X_test_return, y_train_return, y_test_return = split_data(X_return, y_return)

    lr_return = LogisticRegression(max_iter=500)
    rf_return = RandomForestClassifier(n_estimators=100, random_state=42)
    lr_return.fit(X_train_return, y_train_return)
    rf_return.fit(X_train_return, y_train_return)

    print("Return prediction accuracy:")
    for name, model in [("Logistic Regression", lr_return), ("Random Forest", rf_return)]:
        y_pred = model.predict(X_test_return)
        print(name, accuracy_score(y_test_return, y_pred))
        print(classification_report(y_test_return, y_pred))

    X_text, tfidf = prepare_text_data(df)
    y_sentiment = df["sentiment"]
    y_fake = df["fake_review"]

    nb_sentiment = MultinomialNB()
    lr_sentiment = LogisticRegression(max_iter=500)
    nb_sentiment.fit(X_text, y_sentiment)
    lr_sentiment.fit(X_text, y_sentiment)

    print("Sentiment model accuracy:")
    for name, model in [("Naive Bayes", nb_sentiment), ("Logistic Regression", lr_sentiment)]:
        y_pred = model.predict(X_text)
        print(name, accuracy_score(y_sentiment, y_pred))

    rf_fake = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_fake.fit(X_text, y_fake)

    print("Fake review detection accuracy:")
    y_pred_fake = rf_fake.predict(X_text)
    print("Random Forest", accuracy_score(y_fake, y_pred_fake))

    joblib.dump(lr_return, os.path.join(MODEL_DIR, "return_model_lr.pkl"))
    joblib.dump(rf_return, os.path.join(MODEL_DIR, "return_model_rf.pkl"))
    joblib.dump(tfidf, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    joblib.dump(nb_sentiment, os.path.join(MODEL_DIR, "sentiment_model_nb.pkl"))
    joblib.dump(lr_sentiment, os.path.join(MODEL_DIR, "sentiment_model_lr.pkl"))
    joblib.dump(rf_fake, os.path.join(MODEL_DIR, "fake_model_rf.pkl"))

    print("Models saved to", MODEL_DIR)


if __name__ == "__main__":
    train_models()
