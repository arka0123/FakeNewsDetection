from flask import Flask, request, jsonify, render_template
import pickle

app = Flask(__name__)

# Load model and vectorizer
with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    news_text = data.get("text", "")

    if not news_text.strip():
        return jsonify({"error": "No text provided"}), 400

    # Vectorize and predict
    vec = vectorizer.transform([news_text])
    prediction = model.predict(vec)[0]
    probability = model.predict_proba(vec)[0]

    result = {
        "prediction": "REAL " if prediction == 1 else "FAKE ❌",
        "label": int(prediction),
        "confidence": f"{max(probability) * 100:.2f}%",
        "fake_prob": f"{probability[0] * 100:.2f}%",
        "real_prob": f"{probability[1] * 100:.2f}%"
    }
    return jsonify(result)

if __name__ == "__main__":
    print("Starting Fake News Detection App...")
    print("Open: http://127.0.0.1:5000")
    app.run(debug=True)
