from typing import Tuple, List, Dict

import pickle

import pandas as pd

from sklearn.metrics import accuracy_score
from sklearn.linear_model import SGDClassifier
from sklearn.feature_extraction.text import HashingVectorizer


class SpamDetector:
    def __init__(self):
        self.model = SGDClassifier(loss='log_loss', random_state=42)
        self.vectorizer = HashingVectorizer(
            n_features=2**21,
            alternate_sign=False,
            ngram_range=(1, 4)
        )
    
    def prepare_data(self) -> Tuple[List[str], List[int]]:
        data = pd.read_csv("dataset.csv")
        return data["text"].to_numpy(), data["label"].to_numpy()
    
    def train(self) -> Dict[str, float]:
        texts, labels = self.prepare_data()
        features = self.vectorizer.transform(texts)
        self.model.partial_fit(features, labels, classes=[0, 1])
        predictions = self.model.predict(features)
        accuracy = accuracy_score(labels, predictions)
        return {'accuracy': accuracy}
    
    def update(self, texts: List[str], labels: List[int]):
        vectors = self.vectorizer.transform(texts)
        if not hasattr(self.model, 'classes_'):
            self.model.partial_fit(vectors, labels, classes=[0, 1])
        else:
            self.model.partial_fit(vectors, labels)
    
    def predict(self, text: str) -> Dict:
        features = self.vectorizer.transform([text])
        probabilities = self.model.predict_proba(features)[0]
        spam_chance = probabilities[1]
        prediction = self.model.predict(features)[0]
        
        return {
            'is_spam': bool(prediction),
            'spam_chance': spam_chance * 100
        }
    
    def save_model(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({
                'model': self.model,
                'vectorizer': self.vectorizer,
            }, f)
    
    def load_model(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
            self.model = data['model']
            self.vectorizer = data['vectorizer']