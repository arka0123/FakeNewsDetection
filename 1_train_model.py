import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print(" Loading dataset...")
fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")


fake["label"] = 0  # 0 = Fake
real["label"] = 1  # 1 = Real


df = pd.concat([fake, real], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)


df["content"] = df["title"] + " " + df["text"]
df["content"] = df["content"].fillna("")

print(f" Dataset loaded: {len(df)} articles")
print(f"   Fake: {len(fake)} | Real: {len(real)}")


X = df["content"]
y = df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n Training TF-IDF Vectorizer...")
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Training Logistic Regression model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n Model Accuracy: {accuracy * 100:.2f}%")
print("\n Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

os.makedirs("models", exist_ok=True)

with open("models/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\n Model saved at: models/model.pkl")
print(" Vectorizer saved at: models/vectorizer.pkl")
print("\n Training complete! Now run: python app.py")
