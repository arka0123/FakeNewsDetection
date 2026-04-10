# Fake News Detection

## Project Overview

This project is a Fake News Detection web application built using Natural Language Processing (NLP) and machine learning. It is designed as a final year CSE project to classify news articles as real or fake using textual features extracted from the article title and body.

## Objective

- Detect misleading or fake news articles automatically.
- Build and train a text classification model using TF-IDF and Logistic Regression.
- Deploy a Flask web interface for users to analyze article text in real time.

## Dataset

The project uses the following datasets:

- `Fake.csv` — contains fake news articles.
- `True.csv` — contains real news articles.

Each dataset includes fields like `title`, `text`, and other metadata. The training script combines title and text into a single `content` field.

## Model Training

The training pipeline in `1_train_model.py` performs the following steps:

1. Load and label the datasets (`Fake` = 0, `Real` = 1).
2. Combine `title` and `text` into a single `content` column.
3. Shuffle the dataset and split it into training and test sets.
4. Vectorize text using `TfidfVectorizer` with English stop words.
5. Train a `LogisticRegression` classifier.
6. Evaluate the model on the test set.
7. Save the trained model and vectorizer as:
   - `models/model.pkl`
   - `models/vectorizer.pkl`

## Application Architecture

- `app.py` — Flask application that loads the saved model and vectorizer.
- `templates/index.html` — frontend UI for submitting news text and displaying predictions.
- `models/` — serialized model and vectorizer.
- `Fake.csv`, `True.csv` — training data.

## Installation

1. Create or activate a Python virtual environment.

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

## Running the Project

1. Train the model:

```bash
python 1_train_model.py
```

2. Start the Flask app:

```bash
python app.py
```

3. Open the browser at:

```
http://127.0.0.1:5000
```

4. Paste a news article in the web form and click `Analyze Article`.

## Result Output

The web app returns:

- Predicted label: `REAL` or `FAKE`
- Confidence score
- Fake probability
- Real probability

## Project Files

- `app.py` — Flask server and prediction endpoint.
- `1_train_model.py` — training script for the NLP model.
- `templates/index.html` — frontend UI.
- `models/model.pkl` — saved classifier.
- `models/vectorizer.pkl` — saved TF-IDF vectorizer.
- `Fake.csv`, `True.csv` — dataset files.
- `requirements.txt` — Python dependencies.

## Future Work

Possible improvements:

- Replace Logistic Regression with more advanced models like BERT or transformers.
- Add text preprocessing and feature engineering.
- Improve UI/UX for mobile responsiveness.
- Add user authentication and logging.

## Author

Final Year CSE Project

---

**Note:** Git push was not performed from this environment because the local workspace does not currently have Git available.