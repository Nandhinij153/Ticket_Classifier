from flask import Flask, request, jsonify
import joblib
import nltk
from sklearn.base import BaseEstimator, TransformerMixin
import string
import numpy as np
from nltk.tokenize import TreebankWordTokenizer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources (only needed once per environment)
nltk.download('stopwords')
nltk.download('wordnet')



class CustomTextPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.tokenizer = TreebankWordTokenizer()
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [' '.join([
            self.lemmatizer.lemmatize(word)
            for word in self.tokenizer.tokenize(text.lower().translate(str.maketrans('', '', string.punctuation)))
            if word not in self.stop_words
        ]) for text in X]

class KeywordFlagger(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.keywords = ['login', 'password', 'reset', 'leave', 'access']

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([
            [int(keyword in text.lower()) for keyword in self.keywords]
            for text in X
        ])
        
# Load your trained pipeline
model = joblib.load('ticket_classifier.pkl')

# Initialize Flask app
app = Flask(__name__)

# Define prediction endpoint
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json.get('ticket')
        print("Received ticket:", data)
        if not data:
           return jsonify({'error': 'No ticket text provided'}), 400
        prediction = model.predict([data])
        print("Prediction:", prediction)
        return jsonify({'category': prediction[0]})
    except Exception as e:
        print("Error:", e)
        return jsonify({'error': str(e)})


#Run the app
if __name__ == '__main__':
    app.run(debug=True)