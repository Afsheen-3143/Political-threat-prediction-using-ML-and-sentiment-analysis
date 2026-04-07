from flask import Flask, render_template, request, redirect, url_for
from flask_login import LoginManager, UserMixin, login_user, login_required
from werkzeug.security import generate_password_hash, check_password_hash
import smtplib
import sqlite3
import random
import joblib
import re
import os
import numpy as np
import pandas as pd
from email.message import EmailMessage
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Check for model file
if not os.path.exists('political_sentiment_pipeline.pkl'):
    raise FileNotFoundError("Model file missing! Run train_model.py first")

# Load the full pipeline model
try:
    model = joblib.load('political_sentiment_pipeline.pkl')
except Exception as e:
    print(f"Error loading model: {str(e)}")
    exit()

# Initialize NLTK components
nltk.download(['stopwords', 'wordnet', 'vader_lexicon'])
sid = SentimentIntensityAnalyzer()
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
custom_stopwords = {'government', 'policy', 'new', 'would'}

def clean_text(text):
    """Match the exact preprocessing used during training"""
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    filtered_tokens = [word for word in tokens if word not in stop_words and word not in custom_stopwords]
    return ' '.join(filtered_tokens)


def initialize_db():
    # Remove existing database to ensure clean start
    if os.path.exists("signup.db"):
        os.remove("signup.db")
    
    conn = sqlite3.connect('signup.db')
    cursor = conn.cursor()
    
    # Create tables with proper schema
    cursor.execute('''
        CREATE TABLE info (
            user TEXT PRIMARY KEY,
            name TEXT,
            email TEXT UNIQUE,
            mobile TEXT,
            password TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE otps (
            email TEXT PRIMARY KEY,
            otp INTEGER,
            user TEXT,
            name TEXT,
            mobile TEXT,
            password TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Verify schema creation
    cursor.execute("PRAGMA table_info(info)")
    columns = cursor.fetchall()
    print("Columns in 'info' table:", [col[1] for col in columns])
    
    conn.commit()
    conn.close()
initialize_db()
    # ... [keep your existing database initialization code] ...

# Routes (keep your existing routes)
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/logon')
def logon():
    return render_template('signup.html')

@app.route('/login')
def login():
    return render_template('signin.html')


@app.route("/form")
def form():
    return render_template("form.html")

# Login manager setup (keep existing)
login_manager = LoginManager(app)
login_manager.login_view = 'signin'

class User(UserMixin):
    def __init__(self, user_id):
        self.id = user_id

@login_manager.user_loader
def load_user(user_id):
    return User(user_id)
@app.route("/signup", methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('user')
        name = request.form.get('name')
        email = request.form.get('email')
        number = request.form.get('mobile')
        password = request.form.get('password')
        otp = random.randint(1000, 9999)

        # Store data temporarily in otps table
        conn = sqlite3.connect('signup.db')
        cursor = conn.cursor()
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO otps 
                (email, otp, user, name, mobile, password)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (email, otp, username, name, number, password))
            conn.commit()
        finally:
            conn.close()

        # Send OTP email
        msg = EmailMessage()
        msg.set_content(f"Your OTP: {otp}")
        msg['Subject'] = 'OTP Verification'
        msg['From'] = "sannabalarenuka@gmail.com"
        msg['To'] = email

        try:
            with smtplib.SMTP_SSL('smtp.gmail.com', 465) as s:
                s.login("sannabalarenuka@gmail.com", "zcna yiyh tyfh sfoj")
                s.send_message(msg)
            return render_template("val.html", email=email)
        except Exception as e:
            return f"Error: {e}"
    
    return render_template("signup.html")

@app.route("/signin", methods=['GET', 'POST'])
def signin():
    if request.method == 'POST':
        # Handle login logic
        return redirect(url_for('form'))
    return render_template("signin.html")
@app.route('/verify_otp', methods=['POST'])
def verify_otp():
    entered_otp = request.form.get('otp')
    email = request.form.get('email')
    
    conn = sqlite3.connect('signup.db')
    cursor = conn.cursor()
    
    try:
        cursor.execute('''
            SELECT otp, user, name, mobile, password 
            FROM otps WHERE email = ?
        ''', (email,))
        data = cursor.fetchone()

        if data and int(entered_otp) == data[0]:
            # Fixed column order to match INSERT statement
            cursor.execute('''
                INSERT INTO info (user, name, email, mobile, password)
                VALUES (?, ?, ?, ?, ?)
            ''', (data[1], data[2], email, data[3], data[4]))
            
            cursor.execute('DELETE FROM otps WHERE email = ?', (email,))
            conn.commit()
            return redirect(url_for('form'))
        else:
            return "Invalid OTP!"
    
    except sqlite3.IntegrityError as e:
        return f"Database error: {str(e)}"
    
    finally:
        conn.close()

from sklearn.pipeline import Pipeline
import pandas as pd
@app.route('/predict', methods=['POST'])
def predict():
    raw_text = request.form.get('text_input', '').strip()
    
    if not raw_text:
        return redirect(url_for('form'))
    
    try:
        # Clean input text (MUST match training preprocessing)
        cleaned_text = re.sub(r'[^a-zA-Z0-9\s]', '', raw_text.lower())
        
        # Get prediction
        prediction = model.predict([cleaned_text])[0]
        probabilities = model.predict_proba([cleaned_text])[0]
        
        # Map to threat levels (adjust based on your labels)
        threat_map = {
            'Neutral': 'Neutral Political Threat',
            'Threat': 'High Political Threat',
            'Safe': 'Low Political Threat'
            
        }
        threat_level = threat_map.get(prediction, 'Unknown Threat')
        
        # For confidence display (example: highest probability)
       
        
        return render_template('result.html',
                            threat_level=threat_level,
                            original_text=raw_text)
    except Exception as e:
        return f"Analysis error: {str(e)}"



if __name__ == '__main__':
    initialize_db()  # Ensure clean database at startup
    app.run(debug=True)
