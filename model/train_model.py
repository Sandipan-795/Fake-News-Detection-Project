import pandas as pd
import re
import nltk

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

nltk.download('stopwords')
from nltk.corpus import stopwords

# Load dataset
df = pd.read_csv(r"D:\Fake News Detection\dataset\final_fake_news.csv")

print("Dataset Loaded:", df.shape)

# Load stopwords ONCE (IMPORTANT FIX)
stop_words = set(stopwords.words('english'))

# Faster cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

print("Cleaning text...")

df['text'] = df['text'].apply(clean_text)

print("Text cleaning done.")

# Split data
X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Vectorizing text...")

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Training model...")

# Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

print("Predicting...")

y_pred = model.predict(X_test_vec)

# Results
accuracy = accuracy_score(y_test, y_pred)

print("\n================ RESULTS ================")
print("Accuracy:", accuracy)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

import joblib

joblib.dump(model, r"D:\Fake News Detection\model\fake_news_model.pkl")
joblib.dump(vectorizer, r"D:\Fake News Detection\model\vectorizer.pkl")

print("Model saved successfully!")