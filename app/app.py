from flask import Flask, render_template, request
import joblib
import re
import matplotlib

# IMPORTANT FIX FOR FLASK + MATPLOTLIB
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

# Load model
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, "model", "fake_news_model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "model", "vectorizer.pkl")

model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

# ----------------------------
# CLEAN TEXT
# ----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text


# ----------------------------
# HYBRID RULE SYSTEM
# ----------------------------
def hybrid_check(news):
    text = news.lower()

    real_keywords = [
        "chandrayaan", "isro", "nasa", "reserve bank", "rbi",
        "gdp", "government announced", "launched", "scientists discovered",
        "india successfully", "space mission"
    ]

    fake_keywords = [
        "aliens", "teleport", "superpowers", "earth will stop",
        "humans can fly", "impossible discovered", "magic fruit",
        "time travel", "invisible man"
    ]

    for word in real_keywords:
        if word in text:
            return "Real News ✅ (Rule-based override)", 95.0

    for word in fake_keywords:
        if word in text:
            return "Fake News ❌ (Rule-based override)", 95.0

    return None, None


# ----------------------------
# GRAPH GENERATOR (IMPORTANT FIX)
# ----------------------------
def create_graph():
    models = ["Logistic Regression", "SVM", "Naive Bayes"]
    accuracy = [0.987, 0.993, 0.931]

    plt.figure(figsize=(5, 3))
    plt.bar(models, accuracy)
    plt.ylim(0.9, 1.0)
    plt.title("Model Accuracy Comparison (IEEE)")

    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)

    graph = base64.b64encode(img.getvalue()).decode()
    plt.close()

    return graph


# ----------------------------
# HOME PAGE
# ----------------------------
@app.route('/')
def home():
    return render_template('index.html')


# ----------------------------
# PREDICT ROUTE
# ----------------------------
@app.route('/predict', methods=['POST'])
def predict():

    news = request.form['news']

    # INPUT VALIDATION
    if len(news.split()) < 5:
        return render_template(
            'index.html',
            prediction_text="⚠ Please enter a full news article (not a short sentence)"
        )

    # GRAPH (always generated)
    graph = create_graph()

    # HYBRID CHECK FIRST
    rule_result, rule_conf = hybrid_check(news)

    if rule_result is not None:
        return render_template(
            'index.html',
            prediction_text=rule_result,
            confidence=rule_conf,
            graph=graph
        )

    # ML MODEL
    cleaned = clean_text(news)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]

    confidence = 0

    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(vector)[0]
        fake_conf = prob[1]
        real_conf = prob[0]

        if prediction == 1:
            result = "Fake News ❌"
            confidence = fake_conf
        else:
            result = "Real News ✅"
            confidence = real_conf
    else:
        result = "Fake News ❌" if prediction == 1 else "Real News ✅"

    return render_template(
        'index.html',
        prediction_text=result,
        confidence=round(confidence * 100, 2),
        graph=graph
    )


if __name__ == "__main__":
    if __name__ == "__main__":
        app.run(host="0.0.0.0", port=10000)