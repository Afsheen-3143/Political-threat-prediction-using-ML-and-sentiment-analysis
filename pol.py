import pandas as pd
import re
import nltk
import joblib
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline as make_imb_pipeline

# Download required NLTK resources
nltk.download(['stopwords', 'wordnet', 'vader_lexicon'])

file_path = r"C:\Users\sanna\Downloads\political_threats_dataset.csv"
df = pd.read_csv(file_path)


# Clean and preprocess text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    lemmatizer = WordNetLemmatizer()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    stop_words = set(stopwords.words('english'))
    custom_stopwords = {'government', 'policy', 'new', 'would'}
    filtered_tokens = [word for word in tokens if word not in stop_words and word not in custom_stopwords]
    return ' '.join(filtered_tokens)

# Feature engineering
df['Cleaned_Opinion'] = df['Opinion'].apply(clean_text)
sid = SentimentIntensityAnalyzer()
df['sentiment_score'] = df['Opinion'].apply(lambda x: sid.polarity_scores(x)['compound'])
df = df.dropna(subset=['Sentiment', 'Cleaned_Opinion'])

# Split data
X = df[['Cleaned_Opinion', 'sentiment_score']]
y = df['Sentiment']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from imblearn.pipeline import make_pipeline as make_imb_pipeline
from imblearn.over_sampling import SMOTE

# ========== Corrected ColumnTransformer ==========
preprocessor = ColumnTransformer(
    transformers=[
        ('text', TfidfVectorizer(
            max_features=2000,
            ngram_range=(1, 2),
            stop_words='english'
        ), 'Cleaned_Opinion'),  # Fixed transformer tuple
        ('num', 'passthrough', ['sentiment_score'])  # Second transformer
    ]
)

# ========== Full Pipeline with Feature Integration ==========
full_pipeline = Pipeline([
    ('features', FeatureGenerator()),  # Custom feature generator
    ('preprocessor', preprocessor),
    ('model', LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        solver='saga'
    ))
])

# ========== Imbalanced Learning Pipeline ==========
pipeline = make_imb_pipeline(
    preprocessor,
    SMOTE(random_state=42),
    LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        solver='saga'
    )
)


# Hyperparameter tuning
param_grid = {
    'logisticregression__C': [0.1, 0.5, 1],
    'logisticregression__penalty': ['l1', 'l2']
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring='f1_weighted',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

# Best model evaluation
best_model = grid_search.best_estimator_
print("Best Parameters:", grid_search.best_params_)
y_pred = best_model.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))

# Save entire pipeline (including feature engineering)
joblib.dump(best_model, 'full_pipeline_model.pkl')
loaded_model = joblib.load('full_pipeline_model.pkl')
new_text = "The government's new security measures are controversial"
new_df = pd.DataFrame({
    'Cleaned_Opinion': [new_text],
    'sentiment_score': [sid.polarity_scores(new_text)['compound']]
})
prediction = loaded_model.predict(new_df)
print(f"Prediction: {prediction[0]}")
