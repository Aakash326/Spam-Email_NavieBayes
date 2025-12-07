# 🛡️ AI Spam Email Detection System

## Overview
This is a machine learning system that detects spam emails and SMS messages using TF-IDF vectorization and Multinomial Naive Bayes classification.

## Model Performance
- **Accuracy:** 96.41%
- **Precision (Spam):** 99.1%
- **Recall (Spam):** 73.8%
- **F1-Score (Spam):** 84.6%

## Files Structure
```
spam email/
├── spam_email.ipynb          # Main Jupyter notebook with training
├── spam.csv                  # Training dataset
├── spam_detector.py          # Standalone deployment script
├── models/                   # Trained models directory
│   ├── tfidf_vectorizer.pkl
│   ├── naive_bayes_classifier.pkl
│   └── text_preprocessor.py
└── README.md                 # This file
```

## Usage

### 1. Web Interface (Recommended)
```bash
python spam_detector.py --web
```
Then open http://127.0.0.1:5000 in your browser.

### 2. Command Line - Single Message
```bash
python spam_detector.py "Your message here"
```

### 3. Interactive Mode
```bash
python spam_detector.py --interactive
```

### 4. Batch Processing
```bash
python spam_detector.py --batch messages.txt
```

## Installation Requirements
```bash
pip install scikit-learn pandas numpy joblib flask
```

## Example Usage
```python
from spam_detector import SpamDetector

# Initialize detector
detector = SpamDetector()

# Predict a message
result = detector.predict("CONGRATULATIONS! You won $1000!")
print(result)
```

## Model Details
- **Algorithm:** Multinomial Naive Bayes
- **Vectorization:** TF-IDF with 5,000 features
- **Features:** Unigrams and bigrams
- **Preprocessing:** Lowercase, remove URLs/emails/phones, remove punctuation
- **Training Data:** 5,572 SMS messages (86.6% Ham, 13.4% Spam)

## Top Spam Indicators
- claim, prize, won, guaranteed, urgent, txt, awarded, ringtone, award, pobox

## Top Ham Indicators  
- ill, ok, later, come, sorry, home, da, lor, im, ur

## License
Educational use only. Original dataset from UCI Machine Learning Repository.
