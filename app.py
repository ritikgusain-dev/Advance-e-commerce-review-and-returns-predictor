from flask import Flask, render_template, request, jsonify
import os
import sys
import joblib

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.data_utils import clean_review_text, compute_return_features, category_to_int, get_business_suggestions

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load trained models and vectorizer
return_model = joblib.load(os.path.join(MODEL_DIR, "return_model_lr.pkl"))
tfidf_vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
sentiment_model = joblib.load(os.path.join(MODEL_DIR, "sentiment_model_nb.pkl"))
fake_model = joblib.load(os.path.join(MODEL_DIR, "fake_model_rf.pkl"))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    category = data.get("category", "electronics")
    price = float(data.get("price", 0))
    discount = float(data.get("discount", 0))
    rating = float(data.get("rating", 3))
    delivery_time = float(data.get("delivery_time", 5))
    review_text = data.get("review_text", "")

    clean_text = clean_review_text(review_text)
    input_features = compute_return_features(
        category=category,
        price=price,
        discount=discount,
        rating=rating,
        delivery_time=delivery_time,
        review_text=clean_text,
    )

    return_prob = return_model.predict_proba([input_features])[0][1]
    return_label = "Likely to be returned" if return_prob >= 0.5 else "Unlikely to be returned"
    risk_score = int(return_prob * 100)

    review_vector = tfidf_vectorizer.transform([clean_text])
    sentiment_pred = sentiment_model.predict(review_vector)[0]
    fake_pred = fake_model.predict(review_vector)[0]
    fake_prob = fake_model.predict_proba(review_vector)[0][1]

    sentiment_label = "Positive" if sentiment_pred == 1 else "Negative"
    fake_label = "Suspicious" if fake_pred == 1 else "Genuine"
    fake_score = int(fake_prob * 100)

    suggestions = get_business_suggestions(
        return_prob=return_prob,
        sentiment_label=sentiment_label,
        rating=rating,
        discount=discount,
        delivery_time=delivery_time,
    )

    result = {
        "return_prediction": return_label,
        "return_probability": round(return_prob, 3),
        "risk_score": risk_score,
        "sentiment_result": sentiment_label,
        "fake_review_score": fake_score,
        "fake_review_label": fake_label,
        "suggestions": suggestions,
    }
    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True)
