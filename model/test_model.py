import joblib
import re

# Load model and vectorizer
model = joblib.load(r"D:\Fake News Detection\model\fake_news_model.pkl")
vectorizer = joblib.load(r"D:\Fake News Detection\model\vectorizer.pkl")

# ----------------------------
# TEXT CLEANING
# ----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text


# ----------------------------
# HYBRID RULE SYSTEM (STEP 2.1 + 2.2)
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
            return "Real News ✅ (Rule-based)", 95.0

    for word in fake_keywords:
        if word in text:
            return "Fake News ❌ (Rule-based)", 95.0

    return None, None


# ----------------------------
# ML PREDICTION
# ----------------------------
def predict_news(news):

    # STEP 1: RULE CHECK FIRST
    rule_result, rule_conf = hybrid_check(news)
    if rule_result is not None:
        return rule_result, rule_conf

    # STEP 2: ML MODEL
    cleaned = clean_text(news)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]

    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(vector)[0]
        fake_conf = prob[1]
        real_conf = prob[0]

        if prediction == 1:
            return "Fake News ❌", round(fake_conf * 100, 2)
        else:
            return "Real News ✅", round(real_conf * 100, 2)

    return "Fake News ❌" if prediction == 1 else "Real News ✅", 0


# ----------------------------
# TEST LOOP
# ----------------------------
print("🧠 Hybrid Fake News Detection System\nType 'exit' to stop\n")

while True:
    news = input("\nEnter news: ")

    if news.lower() == "exit":
        break

    result, confidence = predict_news(news)

    print("\nResult:", result)
    print("Confidence:", confidence, "%")