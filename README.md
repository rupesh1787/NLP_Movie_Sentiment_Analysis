# NLP Movie Sentiment Analysis

A Streamlit web app for movie review sentiment prediction using a TF-IDF + machine learning pipeline.

## Overview

This project provides a simple UI where you can:
- Enter a movie review.
- Predict sentiment (`Positive` or `Negative`).
- View model confidence and sentiment score split.
- Track recent predictions in the current session.

The app first tries to load:
- `model.pkl`
- `vectorizer.pkl`

If either artifact is missing, invalid, or not fitted, the app automatically uses a small built-in fallback pipeline so the demo remains functional.

## Features

- Streamlit-based interactive UI
- Sample review shortcuts (positive, negative, neutral)
- Word and character counters
- Confidence display (`predict_proba` when available)
- Sentiment score bars
- Recent prediction history
- Safe fallback model path for reliability

## Project Structure

```text
.
|-- app.py
|-- model.pkl
|-- vectorizer.pkl
|-- requirements.txt
|-- README.md
|-- .gitignore
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/rupesh1787/NLP_Movie_Sentiment_Analysis.git
cd NLP_Movie_Sentiment_Analysis
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\\Scripts\\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run The App

```bash
streamlit run app.py
```

Then open the local URL shown in terminal (usually `http://localhost:8501`).

## How Prediction Works

1. Text is vectorized with TF-IDF.
2. Vectorized text is passed to the classifier.
3. Predicted class is mapped to:
   - `1` -> Positive
   - `0` -> Negative
4. Confidence is shown when probability output is available.

## Known Notes

- If your pickled model/vectorizer were trained with a different `scikit-learn` version, you may see compatibility warnings.
- For best results, keep training and runtime `scikit-learn` versions aligned.

## Future Improvements

- Train on a larger labeled dataset for better accuracy.
- Export prediction history to CSV.
- Add model/version metadata to the UI.

## License

This project is for educational/demo use. Add a license file if you plan to distribute it publicly.
