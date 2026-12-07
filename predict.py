import argparse
import re
import sys
import joblib

# Category mapping (based on the LabelEncoder index)
CATEGORIES = ['business', 'entertainment', 'politics', 'sport', 'tech']


def load_artifacts(vectorizer_path="tfidf_vectorizer.joblib", model_path="ensemble_model.joblib"):
    """Load the serialized TF-IDF vectorizer and trained ensemble model."""
    try:
        vectorizer = joblib.load(vectorizer_path)
        model = joblib.load(model_path)
        return vectorizer, model
    except FileNotFoundError:
        print("Error: Serialized model files not found. Please run 'python train.py' first.")
        sys.exit(1)


def clean_text(text):
    """Normalize raw text to lowercase alphabetic characters and spaces."""
    text = str(text).lower()
    text = re.sub(r'[^a-z ]', '', text)
    return text


def predict_article(raw_text, vectorizer=None, model=None):
    """Predict the category and print confidence breakdown for a raw article."""
    if vectorizer is None or model is None:
        vectorizer, model = load_artifacts()

    cleaned_text = clean_text(raw_text)
    vectorized_text = vectorizer.transform([cleaned_text])

    prediction = model.predict(vectorized_text)[0]
    probabilities = model.predict_proba(vectorized_text)[0]

    predicted_category = CATEGORIES[prediction]
    confidence = probabilities[prediction] * 100

    print(f"\nPredicted Category: {predicted_category.upper()} (Confidence: {confidence:.2f}%)")
    print("--- Confidence Breakdown ---")
    for cat, prob in zip(CATEGORIES, probabilities):
        print(f"  {cat.capitalize()}: {prob*100:.2f}%")


def main():
    parser = argparse.ArgumentParser(description="Classify news text using the trained ensemble model.")
    parser.add_argument("--text", type=str, help="Single text string to classify without entering interactive mode.")
    args = parser.parse_args()

    vectorizer, model = load_artifacts()

    if args.text:
        predict_article(args.text, vectorizer=vectorizer, model=model)
        return

    sample_article = """
    Microsoft has announced a new series of artificial intelligence features for its 
    Windows operating system, promising to integrate neural processing units directly 
    into standard laptops. Industry analysts say this could spark a major hardware 
    upgrade cycle across corporate enterprises.
    """

    print("Classifying sample article...")
    predict_article(sample_article, vectorizer=vectorizer, model=model)

    print("\n" + "=" * 50)
    print(" Interactive Prediction Console")
    print(" Enter news text to classify (type 'exit' to quit)")
    print("=" * 50)

    while True:
        try:
            text = input("\nEnter text: ")
            if text.strip().lower() == 'exit':
                print("Exiting console.")
                break
            if text.strip():
                predict_article(text, vectorizer=vectorizer, model=model)
        except (KeyboardInterrupt, EOFError):
            print("\nExiting console.")
            break


if __name__ == "__main__":
    main()
