import pandas as pd
import numpy as np
import pickle
import os
import sys

# Fix encoding (Windows)
sys.stdout.reconfigure(encoding='utf-8')

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

import matplotlib.pyplot as plt

# LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ===============================
# STEP 1: Load Dataset
# ===============================
print("Loading dataset...")

fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")

fake["label"] = 0
real["label"] = 1

df = pd.concat([fake, real], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df["content"] = df["title"] + " " + df["text"]
df["content"] = df["content"].fillna("")

print(f"Dataset size: {len(df)}")

# ===============================
# STEP 2: Split
# ===============================
X = df["content"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# STEP 3: TF-IDF
# ===============================
print("Vectorizing text...")

vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ===============================
# STEP 4: ML MODELS
# ===============================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "SVM": LinearSVC()
}

results = {}
all_predictions = {}

for name, model in models.items():
    print(f"\nTraining {name}...")

    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    all_predictions[name] = y_pred

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    results[name] = {
        "Accuracy": acc,
        "Precision": report["weighted avg"]["precision"],
        "Recall": report["weighted avg"]["recall"],
        "F1-score": report["weighted avg"]["f1-score"]
    }

# ===============================
# STEP 5: LSTM MODEL (FAST VERSION)
# ===============================
print("\nTraining LSTM model...")

max_words = 10000
max_len = 200

tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=max_len)
X_test_pad = pad_sequences(X_test_seq, maxlen=max_len)

lstm_model = Sequential()
lstm_model.add(Embedding(max_words, 128, input_length=max_len))
lstm_model.add(LSTM(64))
lstm_model.add(Dropout(0.5))
lstm_model.add(Dense(1, activation='sigmoid'))

lstm_model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# 🔥 FAST TRAINING (no infinite feeling)
lstm_model.fit(
    X_train_pad,
    y_train,
    epochs=1,          # keep small for speed
    batch_size=128,
    validation_split=0.1,
    verbose=1
)

y_pred_lstm = (lstm_model.predict(X_test_pad) > 0.5).astype("int32")
all_predictions["LSTM"] = y_pred_lstm

acc = accuracy_score(y_test, y_pred_lstm)
report = classification_report(y_test, y_pred_lstm, output_dict=True)

results["LSTM"] = {
    "Accuracy": acc,
    "Precision": report["weighted avg"]["precision"],
    "Recall": report["weighted avg"]["recall"],
    "F1-score": report["weighted avg"]["f1-score"]
}

# ===============================
# STEP 6: PRINT RESULTS
# ===============================
print("\nMODEL PERFORMANCE:\n")

for model_name, metrics in results.items():
    print(f"{model_name}")
    print(f" Accuracy : {metrics['Accuracy']:.4f}")
    print(f" Precision: {metrics['Precision']:.4f}")
    print(f" Recall   : {metrics['Recall']:.4f}")
    print(f" F1 Score : {metrics['F1-score']:.4f}")
    print("-" * 40)

# ===============================
# STEP 7: CONFUSION MATRICES
# ===============================
for name, y_pred in all_predictions.items():
    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fake", "Real"])
    disp.plot()
    plt.title(f"Confusion Matrix - {name}")
    plt.show()

# ===============================
# STEP 8: METRICS COMPARISON CHART
# ===============================
model_names = list(results.keys())

accuracy = [results[m]["Accuracy"] for m in model_names]
precision = [results[m]["Precision"] for m in model_names]
recall = [results[m]["Recall"] for m in model_names]
f1 = [results[m]["F1-score"] for m in model_names]

x = np.arange(len(model_names))
width = 0.2

plt.figure(figsize=(10, 5))

plt.bar(x - width, accuracy, width, label="Accuracy")
plt.bar(x, precision, width, label="Precision")
plt.bar(x + width, recall, width, label="Recall")
plt.bar(x + 2*width, f1, width, label="F1 Score")

plt.xticks(x, model_names, rotation=20)
plt.legend()
plt.title("Model Comparison")

plt.tight_layout()
plt.show()

# ===============================
# STEP 9: SAVE BEST MODEL
# ===============================
best_model_name = max(results, key=lambda x: results[x]["F1-score"])
print(f"\nBest Model: {best_model_name}")

os.makedirs("models", exist_ok=True)

with open("models/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

if best_model_name != "LSTM":
    best_model = models[best_model_name]
    with open("models/model.pkl", "wb") as f:
        pickle.dump(best_model, f)
else:
    lstm_model.save("models/lstm_model.h5")

print("Models saved successfully!")