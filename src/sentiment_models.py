import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

class SentimentClassifier:
    def __init__(self, model_type='logistic', vectorizer_type='tfidf'):
        self.model_type = model_type
        self.vectorizer_type = vectorizer_type

        self._init_vectorizer()
        self._init_model()

    def _init_vectorizer(self):
        if self.vectorizer_type == 'tfidf':
            self.vectorizer = TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.8
            )
        else:
            self.vectorizer = CountVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.8
            )

    def _init_model(self):
        if self.model_type == 'naive_bayes':
            self.model = MultinomialNB(alpha=1.0)
        elif self.model_type == 'logistic':
            self.model = LogisticRegression(
                max_iter=1000,
                random_state=42,
                C=1.0
            )
        elif self.model_type == 'svm':
            self.model = LinearSVC(
                random_state=42,
                max_iter=1000,
                C=1.0
            )
        elif self.model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                max_depth=20
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(self, X_train, y_train):
        X_train_vec = self.vectorizer.fit_transform(X_train)

        self.model.fit(X_train_vec, y_train)

        return self

    def predict(self, X):
        X_vec = self.vectorizer.transform(X)
        return self.model.predict(X_vec)

    def predict_proba(self, X):
        X_vec = self.vectorizer.transform(X)

        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_vec)
        else:
            predictions = self.model.predict(X_vec)
            n_classes = len(np.unique(predictions))
            proba = np.zeros((len(predictions), n_classes))
            for i, pred in enumerate(predictions):
                class_idx = np.where(self.model.classes_ == pred)[0][0]
                proba[i, class_idx] = 1.0
            return proba

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)

        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0),
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }

        return metrics

    def get_top_features(self, sentiment_class, top_n=20):
        if not hasattr(self.model, 'coef_'):
            return None

        feature_names = self.vectorizer.get_feature_names_out()

        if len(self.model.classes_) == 2:
            if sentiment_class == self.model.classes_[1]:
                coef = self.model.coef_[0]
            else:
                coef = -self.model.coef_[0]
        else:
            class_idx = np.where(self.model.classes_ == sentiment_class)[0]
            if len(class_idx) == 0:
                return None
            coef = self.model.coef_[class_idx[0]]

        top_indices = np.argsort(coef)[-top_n:][::-1]
        top_features = [(feature_names[i], coef[i]) for i in top_indices]

        return top_features

class RuleBasedSentiment:
    def __init__(self, method='vader'):
        self.method = method

        if method == 'vader':
            self.vader = SentimentIntensityAnalyzer()

    def analyze_textblob(self, text):
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity

        if polarity > 0.1:
            return 'positive', polarity
        elif polarity < -0.1:
            return 'negative', polarity
        else:
            return 'neutral', polarity

    def analyze_vader(self, text):
        scores = self.vader.polarity_scores(text)
        compound = scores['compound']

        if compound >= 0.05:
            return 'positive', compound
        elif compound <= -0.05:
            return 'negative', compound
        else:
            return 'neutral', compound

    def analyze(self, text):
        if self.method == 'vader':
            return self.analyze_vader(text)
        else:
            return self.analyze_textblob(text)

    def analyze_batch(self, texts):
        results = []
        for text in texts:
            sentiment, score = self.analyze(text)
            results.append((sentiment, score))
        return results
