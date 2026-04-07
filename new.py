
import pandas as pd
import joblib
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

def load_data(C:\Users\sanna\OneDrive\Documents\politicsmajor\politicalthreat.csv\politics.csv):
    # Read data from CSV file
    data = pd.read_csv(C:\Users\sanna\OneDrive\Documents\politicsmajor\politicalthreat.csv\politics.csv)
    
    # Clean and preprocess data
    data = data.dropna(subset=['Sentiment'])  # Remove rows with missing sentiment
    data['Opinion'] = data['Opinion'].apply(
        lambda x: re.sub(r'[^a-zA-Z0-9\s]', '', str(x).lower())
    )
    return data

def train_and_save_models():
    # Load data from CSV - UPDATE THIS PATH TO YOUR ACTUAL FILE
    data = load_data(C:\Users\sanna\OneDrive\Documents\politicsmajor\politicalthreat.csv\politics.csv)  # Replace with your CSV path
    
    X = data['Opinion']
    y = data['Sentiment']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2)
        )),
        ('clf', MultinomialNB(alpha=0.1))
    ])
    
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    # Save models
    joblib.dump(pipeline, 'political_sentiment_pipeline.pkl')
    joblib.dump(pipeline.named_steps['tfidf'], 'tfidf_vectorizer.pkl')
    joblib.dump(pipeline.named_steps['clf'], 'naive_bayes_model.pkl')

if __name__ == '__main__':
    train_and_save_models()