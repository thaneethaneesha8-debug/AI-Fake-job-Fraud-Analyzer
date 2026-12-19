 
import joblib
import os
import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Download stopwords
nltk.download("stopwords")

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_jobs.csv")

# Combine important text columns
df["text"] = (
    df["title"].fillna("") + " " +
    df["company_profile"].fillna("") + " " +
    df["description"].fillna("") + " " +
    df["requirements"].fillna("")
)

# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["text"] = df["text"].apply(clean_text)

# Remove records without target labels
df = df.dropna(subset=["fraudulent"])

# Input and output
X = df["text"]
y = df["fraudulent"]

# Convert text into numerical features
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\nMODEL ACCURACY:")
print(accuracy_score(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

print("\nAI FRAUD DETECTION MODEL TRAINED!")
model.fit(X_train, y_train)
# Create models folder
os.makedirs("models", exist_ok=True)

# Save trained model and vectorizer
joblib.dump(model, "models/fraud_model.pkl")

joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("MODEL AND VECTORIZER SAVED SUCCESSFULLY!")