# Fake News Detection API with Explainable AI (XAI)

A machine learning pipeline that detects fake news articles and exposes predictions through a REST API with an explainability layer — so you can see *why* the model flags an article as real or fake.

---

## Overview

This project trains a **Passive Aggressive Classifier** on TF-IDF features extracted from news article text, then serves the model via a **FastAPI** application exposed over the internet using an **ngrok** tunnel. An explainability module highlights the most influential words driving each prediction.

---

## Features

- **Binary classification** — real vs. fake news
- **TF-IDF vectorization** with n-gram support
- **Passive Aggressive Classifier** — lightweight, online-learning model well-suited for text
- **FastAPI** REST endpoint for real-time inference
- **ngrok** tunnel — no server required; share a public URL instantly from a notebook
- **Explainability layer** — top contributing terms returned alongside each prediction
- Confusion matrix and distribution visualizations included

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3 |
| ML | scikit-learn (PAC, TF-IDF) |
| API | FastAPI + Uvicorn |
| Tunnel | pyngrok |
| Data | pandas, NumPy |
| Notebook | Jupyter / Google Colab |

---

## Project Structure

```
.
├── Fake_News_522.ipynb                        # Main notebook (training + API)
├── Confusion Matrix.png                       # Model evaluation plot
├── Distribution of Articles by Subject.png   # EDA visualization
├── Subject Distribution in Real-Fake News.png # EDA visualization
├── Fake news - example results.jpg           # Sample API output
├── Implementation of fake news.jpg           # Architecture diagram
└── README.md
```

---

## How to Run

### 1. Open the notebook

Open `Fake_News_522.ipynb` in Jupyter or upload it to **Google Colab**.

### 2. Install dependencies

```bash
pip install fastapi uvicorn pyngrok scikit-learn pandas nest-asyncio
```

### 3. Add your dataset

Place `True.csv` and `Fake.csv` in the same directory as the notebook (or mount your Google Drive on Colab). The files are excluded from this repo via `.gitignore` due to size.

### 4. Run all cells

Execute the notebook top-to-bottom. The final cells will:
1. Train and evaluate the classifier
2. Start a FastAPI server
3. Print a public ngrok URL you can use to send POST requests

### 5. Send a prediction request

```bash
curl -X POST "<your-ngrok-url>/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "Paste your article text here"}'
```

**Response example:**
```json
{
  "prediction": "FAKE",
  "confidence": 0.91,
  "top_features": ["breaking", "exclusive", "shocking", "claims", "insider"]
}
```

---

## Model Performance

The Passive Aggressive Classifier achieves high accuracy on the held-out test set. See `Confusion Matrix.png` for the full breakdown.

---

## Author

**Khalid Alshuraim**
[LinkedIn](https://www.linkedin.com/in/khalid-alshuraim)

---

## License

This project is released for educational and research purposes.
