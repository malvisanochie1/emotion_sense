# EmotionSense — AI Emotion Analyzer

> A modern NLP-powered web app that reads a piece of text and tells you how it _feels_.

<p align="center">
  <img src="./images/index.png" alt="EmotionSense preview" width="85%"/>
</p>

---

## Overview

**EmotionSense** is an AI-driven emotion analyzer that uses **Natural Language Processing** and **Machine Learning** to detect the emotion behind any piece of text — a tweet, a customer review, a quick message — and return a clear prediction alongside a confidence score.

The goal is simple: turn raw, messy, human language into a single, readable signal. Whether you're exploring public sentiment on social media, digging through feedback forms, or just curious about what a paragraph actually conveys, EmotionSense gives you an instant, explainable answer.

Built as a student + portfolio project, it focuses on three things — a solid ML pipeline, a clean user experience, and real-world applicability.

---

## Features

- 🎯 **Real-time emotion detection** — results appear the moment you hit _Analyze_.
- 📊 **Confidence score** — every prediction includes a probability bar so you know how sure the model is.
- 🌓 **Clean, modern UI** — fully responsive, with automatic light / dark mode.
- 📈 **Analytics dashboard** — the built-in Monitor page tracks page visits, prediction volume, and the distribution of detected emotions.
- 🎭 **8 emotion classes** — anger, disgust, fear, joy, neutral, sadness, shame, and surprise.
- ⚡ **Lightweight pipeline** — serialized with Joblib for fast inference with no heavyweight dependencies.

---

## Demo

> Screenshots go here — drop your images into the `images/` folder and update the links below.

**Home — enter text and get an instant prediction**

<p align="center">
  <img src="./images/index.png" alt="Home page" width="80%"/>
</p>

**Prediction result with confidence breakdown**

<p align="center">
  <img src="./images/Emotion-Classifier-Metrics.png" alt="Prediction result" width="80%"/>
</p>

**Monitor dashboard — usage and emotion analytics**

<p align="center">
  <img src="./images/Page-Metrics-1.png" alt="Monitor dashboard" width="80%"/>
</p>

---

## Tech Stack

| Layer         | Tools                                  |
| ------------- | -------------------------------------- |
| Language      | **Python 3**                           |
| UI / App      | **Streamlit**                          |
| ML            | **scikit-learn** (Logistic Regression) |
| Data          | **Pandas**, **NumPy**                  |
| Visualization | **Altair**, **Plotly**                 |
| Model I/O     | **Joblib**                             |
| Storage       | **SQLite** (visit + prediction logs)   |

---

## How It Works

The pipeline is intentionally small and transparent:

1. **Text input** — the user types or pastes any sentence into the app.
2. **Preprocessing** — the text is cleaned (lowercasing, stopword and handle removal, punctuation stripping) and transformed into numerical features.
3. **Model prediction** — a trained Logistic Regression classifier scores the text against all 8 emotion classes.
4. **Output** — the top emotion is returned alongside its probability, a confidence bar, and a full distribution chart so you can see how close the other classes came.

Every prediction and page visit is logged into a local SQLite database, which powers the Monitor dashboard.

---

## Installation

Get it running locally in four steps.

```bash
# 1. Clone the repository
git clone https://github.com/malvisanochie1/emotion_sense.git

# 2. Move into the project
cd emotion_sense

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
streamlit run app.py
```

Streamlit will open the app in your default browser at `http://localhost:8501`.

---

## Project Structure

```
emotion_sense/
├── app.py                  # Main Streamlit app (UI + routing)
├── track_utils.py          # SQLite helpers for page visits and predictions
├── models/                 # Serialized ML model (.pkl)
├── data/                   # Training data + runtime SQLite DB
├── images/                 # Screenshots, favicon, and branding assets
├── notebooks/              # Exploratory notebooks and model training
├── requirements.txt        # Python dependencies
└── README.md
```

---

## Use Cases

- 💬 **Social media sentiment analysis** — gauge how users feel about a topic, brand, or event.
- 🛍️ **Customer feedback analysis** — quickly triage reviews, survey responses, and support messages.
- 🎓 **Research & NLP learning** — a compact, end-to-end example of a supervised text-classification workflow.
- 📣 **Brand & reputation monitoring** — flag shifts in tone across campaigns or product launches.

---

## About the Model

- **Algorithm:** Logistic Regression (via scikit-learn pipeline)
- **Training data:** 34,000+ labeled text samples
- **Classes:** 8 emotions — _anger, disgust, fear, joy, neutral, sadness, shame, surprise_
- **Serialization:** Exported with Joblib for fast, dependency-light loading at runtime

Logistic Regression was chosen for its balance of speed, interpretability, and solid baseline performance on short-form text — a deliberate choice for a learning-focused project.

---

## Future Improvements

- 🤖 Upgrade the classifier to a **transformer-based model** (e.g. DistilBERT) for higher accuracy
- 🌍 Add **multi-language support**
- 🔌 Expose the model behind a **REST API** for programmatic access
- ✨ Richer **UI interactions** — history, batch analysis, CSV upload
- 📱 Mobile-first layout improvements

---

## Author

**Your Name**

- 🐙 GitHub: [@malvisanochie1](https://github.com/malvisanochie1)
- ✉️ Email: malvisanochie97@gmail.com
- 🔗 LinkedIn: www.linkedin.com/in/malvis-nwakonobi-67b644277(www.linkedin.com/in/malvis-nwakonobi-67b644277)

---

> If this project helped you, a ⭐ on GitHub is always appreciated.
