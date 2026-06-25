import os
import sys
import pandas as pd
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from utils.text_utils import clean_review, tokenize_and_lemmatize, count_sentiment_words

CATEGORY_MAP = {
    "electronics": 0,
    "clothing": 1,
    "beauty": 2,
    "home": 3,
    "sports": 4,
}

POSITIVE_BASE = {"electronics": 4.0, "clothing": 3.8, "beauty": 4.2, "home": 4.1, "sports": 3.9}


def category_to_int(category):
    return CATEGORY_MAP.get(category.lower(), 0)


def clean_review_text(text):
    cleaned = clean_review(text)
    tokens = tokenize_and_lemmatize(cleaned)
    return " ".join(tokens)


def create_text_features(df):
    df["clean_review"] = df["review_text"].fillna("").apply(clean_review_text)
    df["review_length"] = df["clean_review"].apply(lambda x: len(x.split()))
    df[["positive_word_count", "negative_word_count"]] = df["clean_review"].apply(
        lambda text: pd.Series(count_sentiment_words(text.split()))
    )
    df["rating_deviation"] = df.apply(
        lambda row: abs(row["rating"] - POSITIVE_BASE.get(row["category"], 4.0)),
        axis=1,
    )
    return df


def compute_return_features(category, price, discount, rating, delivery_time, review_text):
    text = clean_review_text(review_text)
    tokens = text.split()
    positive, negative = count_sentiment_words(tokens)
    review_length = len(tokens)
    category_idx = category_to_int(category)
    rating_deviation = abs(rating - POSITIVE_BASE.get(category.lower(), 4.0))
    sentiment_score = 0.5 + (positive - negative) * 0.05
    sentiment_score = max(0.0, min(sentiment_score, 1.0))
    return [
        category_idx,
        price,
        discount,
        rating,
        delivery_time,
        sentiment_score,
        review_length,
        positive,
        negative,
        rating_deviation,
    ]


def prepare_text_data(df, vectorizer=None):
    reviews = df["clean_review"].fillna("")
    if vectorizer is None:
        vectorizer = TfidfVectorizer(max_features=500)
        X_text = vectorizer.fit_transform(reviews)
        return X_text, vectorizer
    else:
        X_text = vectorizer.transform(reviews)
        return X_text, vectorizer


def load_dataset(path):
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        df = generate_sample_dataset()
    df = create_text_features(df)
    return df


def generate_sample_dataset():
    data = [
        ["electronics", 250.0, 10.0, 4.5, 3.0, "Great product, fast delivery and very useful", 0, 0, 1],
        ["clothing", 45.0, 20.0, 2.0, 7.0, "Poor quality fabric and wrong size shipped", 1, 1, 0],
        ["home", 120.0, 5.0, 4.0, 4.0, "Good material but packaging was damaged", 1, 0, 1],
        ["beauty", 25.0, 15.0, 4.8, 2.0, "I love this, it is the best moisturizer", 0, 0, 1],
        ["electronics", 399.0, 25.0, 3.0, 10.0, "Slow delivery and product does not match description", 1, 1, 0],
        ["sports", 80.0, 0.0, 4.2, 5.0, "Good equipment and works as expected", 0, 0, 1],
        ["clothing", 60.0, 30.0, 1.8, 8.0, "Terrible fit, I want to return it", 1, 1, 0],
        ["home", 75.0, 12.0, 3.5, 6.0, "Average product, not the best but usable", 0, 0, 1],
        ["beauty", 35.0, 18.0, 2.5, 7.0, "Disappointed by the scent and performance", 1, 0, 0],
        ["electronics", 150.0, 20.0, 5.0, 1.0, "Excellent value and works perfectly", 0, 0, 1],
    ]
    columns = [
        "category",
        "price",
        "discount",
        "rating",
        "delivery_time",
        "review_text",
        "returned",
        "fake_review",
        "sentiment",
    ]
    return pd.DataFrame(data, columns=columns)


def build_return_dataset(df):
    feature_columns = [
        "category_idx",
        "price",
        "discount",
        "rating",
        "delivery_time",
        "sentiment_score",
        "review_length",
        "positive_word_count",
        "negative_word_count",
        "rating_deviation",
    ]
    df["category_idx"] = df["category"].apply(category_to_int)
    df["sentiment_score"] = df.apply(
        lambda row: 0.5 + (row["positive_word_count"] - row["negative_word_count"]) * 0.05,
        axis=1,
    )
    df["sentiment_score"] = df["sentiment_score"].clip(0.0, 1.0)
    return df[feature_columns], df["returned"]


def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def get_business_suggestions(return_prob, sentiment_label, rating, discount, delivery_time):
    suggestions = []
    if return_prob >= 0.7:
        suggestions.append("Inspect product listings for accuracy.")
        suggestions.append("Improve packaging and delivery speed.")
    elif return_prob >= 0.4:
        suggestions.append("Highlight positive features in the product description.")
        suggestions.append("Offer better sizing guides or support.")
    else:
        suggestions.append("Maintain current quality and delivery service.")

    if sentiment_label == "Negative":
        suggestions.append("Collect customer feedback and improve review response.")
    if rating < 3.5:
        suggestions.append("Investigate ratings and revise product details.")
    if discount >= 20:
        suggestions.append("Monitor discount impact on returns.")
    if delivery_time > 5:
        suggestions.append("Try faster shipping to reduce return risk.")
    return suggestions
