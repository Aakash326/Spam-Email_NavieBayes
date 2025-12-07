#!/usr/bin/env python3
"""
Spam Email Detection System
Standalone deployment script with trained model

Usage:
    python spam_detector.py "Your message here"
    python spam_detector.py --interactive
    python spam_detector.py --web
"""

import joblib
import re
import sys
import argparse
from pathlib import Path

# Text preprocessing function
def preprocess_text(text):
    """Clean and preprocess text data"""
    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)

    # Remove phone numbers (basic pattern)
    text = re.sub(r'\d{5,}', '', text)

    # Remove punctuation and special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Remove extra whitespace
    text = ' '.join(text.split())

    return text

class SpamDetector:
    def __init__(self, model_dir="models"):
        """Initialize the spam detector with trained models"""
        self.model_dir = Path(model_dir)
        self.load_models()

    def load_models(self):
        """Load the trained TF-IDF vectorizer and Naive Bayes classifier"""
        try:
            self.vectorizer = joblib.load(self.model_dir / "tfidf_vectorizer.pkl")
            self.classifier = joblib.load(self.model_dir / "naive_bayes_classifier.pkl")
            print("✅ Models loaded successfully!")
        except FileNotFoundError:
            print("❌ Model files not found! Please ensure the models are in the 'models' directory.")
            sys.exit(1)

    def predict(self, message):
        """Predict if a message is spam or ham"""
        # Preprocess the message
        clean_msg = preprocess_text(message)

        # Transform using TF-IDF
        msg_tfidf = self.vectorizer.transform([clean_msg])

        # Make prediction
        prediction = self.classifier.predict(msg_tfidf)[0]
        confidence_scores = self.classifier.predict_proba(msg_tfidf)[0]

        # Get confidence for the predicted class
        confidence = max(confidence_scores)

        # Get class probabilities
        ham_prob = confidence_scores[0] * 100  # Index 0 is ham
        spam_prob = confidence_scores[1] * 100  # Index 1 is spam

        return {
            'prediction': prediction,
            'confidence': confidence * 100,
            'ham_probability': ham_prob,
            'spam_probability': spam_prob,
            'preprocessed_message': clean_msg
        }

    def predict_batch(self, messages):
        """Predict multiple messages at once"""
        results = []
        for msg in messages:
            results.append(self.predict(msg))
        return results

def interactive_mode(detector):
    """Interactive command-line interface"""
    print("\n🛡️  Interactive Spam Detection Mode")
    print("Type 'quit' to exit\n")

    while True:
        message = input("Enter message to check: ")

        if message.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if not message.strip():
            print("Please enter a message.\n")
            continue

        result = detector.predict(message)

        # Display result
        if result['prediction'] == 'spam':
            print(f"🚨 SPAM (Confidence: {result['confidence']:.1f}%)")
        else:
            print(f"✅ HAM/LEGITIMATE (Confidence: {result['confidence']:.1f}%)")

        print(f"   Ham: {result['ham_probability']:.1f}% | Spam: {result['spam_probability']:.1f}%\n")

def web_interface(detector):
    """Launch web interface"""
    try:
        from flask import Flask, render_template_string, request, jsonify
        import webbrowser
        import threading

        app = Flask(__name__)

        # Same HTML template as before
        html_template = open("web_template.html", "r").read() if Path("web_template.html").exists() else "Basic web interface"

        @app.route('/')
        def home():
            return render_template_string(html_template)

        @app.route('/predict', methods=['POST'])
        def predict():
            data = request.get_json()
            message = data['message']
            result = detector.predict(message)
            return jsonify(result)

        print("🚀 Starting web interface at http://127.0.0.1:5000")
        app.run(host='127.0.0.1', port=5000, debug=False)

    except ImportError:
        print("Flask not installed. Please install it with: pip install flask")

def main():
    parser = argparse.ArgumentParser(description="Spam Email Detection System")
    parser.add_argument("message", nargs="?", help="Message to classify")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--web", "-w", action="store_true", help="Launch web interface")
    parser.add_argument("--batch", "-b", help="File with messages to classify (one per line)")

    args = parser.parse_args()

    # Initialize detector
    detector = SpamDetector()

    if args.web:
        web_interface(detector)
    elif args.interactive:
        interactive_mode(detector)
    elif args.batch:
        # Batch processing
        try:
            with open(args.batch, 'r') as f:
                messages = [line.strip() for line in f if line.strip()]

            results = detector.predict_batch(messages)

            print(f"\n📊 Batch Results ({len(results)} messages):")
            print("-" * 60)

            for i, (msg, result) in enumerate(zip(messages, results), 1):
                status = "🚨 SPAM" if result['prediction'] == 'spam' else "✅ HAM"
                print(f"{i:2d}. {status} ({result['confidence']:.1f}%) - {msg[:50]}...")

        except FileNotFoundError:
            print(f"File '{args.batch}' not found!")
    elif args.message:
        # Single message prediction
        result = detector.predict(args.message)

        if result['prediction'] == 'spam':
            print(f"🚨 SPAM EMAIL")
            print(f"   Confidence: {result['confidence']:.1f}%")
        else:
            print(f"✅ LEGITIMATE EMAIL (HAM)")
            print(f"   Confidence: {result['confidence']:.1f}%")

        print(f"\n📊 Detailed Probabilities:")
        print(f"   Ham: {result['ham_probability']:.1f}%")
        print(f"   Spam: {result['spam_probability']:.1f}%")

    else:
        # Show help
        parser.print_help()
        print("\nExamples:")
        print('  python spam_detector.py "Free money! Click here!"')
        print("  python spam_detector.py --interactive")
        print("  python spam_detector.py --web")

if __name__ == "__main__":
    main()
