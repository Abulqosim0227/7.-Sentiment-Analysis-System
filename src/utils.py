import pickle
import json
from pathlib import Path
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt

def save_model(model, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'wb') as f:
        pickle.dump(model, f)

    print(f"Model saved to: {filepath}")

def load_model(filepath):
    with open(filepath, 'rb') as f:
        model = pickle.load(f)

    print(f"Model loaded from: {filepath}")
    return model

def save_metrics(metrics, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    metrics_serializable = {}
    for key, value in metrics.items():
        if isinstance(value, (list, dict, str, int, float, bool)):
            metrics_serializable[key] = value
        else:
            metrics_serializable[key] = str(value)

    with open(filepath, 'w') as f:
        json.dump(metrics_serializable, f, indent=2)

    print(f"Metrics saved to: {filepath}")

def load_metrics(filepath):
    with open(filepath, 'r') as f:
        metrics = json.load(f)

    return metrics

def generate_wordcloud(text, title="Word Cloud", max_words=100):
    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color='white',
        max_words=max_words,
        colormap='viridis'
    ).generate(text)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.set_title(title, fontsize=16)
    ax.axis('off')

    return fig

def analyze_review_trends(df, date_column='date', sentiment_column='sentiment'):
    if date_column not in df.columns:
        return None

    df[date_column] = pd.to_datetime(df[date_column])

    trends = df.groupby([pd.Grouper(key=date_column, freq='D'), sentiment_column]).size().unstack(fill_value=0)

    return trends

def get_sentiment_statistics(df, sentiment_column='sentiment'):
    stats = {
        'total_reviews': len(df),
        'sentiment_counts': df[sentiment_column].value_counts().to_dict(),
        'sentiment_percentages': (df[sentiment_column].value_counts(normalize=True) * 100).to_dict()
    }

    if 'rating' in df.columns:
        stats['avg_rating'] = df['rating'].mean()
        stats['rating_by_sentiment'] = df.groupby(sentiment_column)['rating'].mean().to_dict()

    return stats

def extract_keywords(texts, top_n=20):
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(max_features=top_n, stop_words='english')

    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()

        avg_tfidf = tfidf_matrix.mean(axis=0).A1
        keywords = sorted(zip(feature_names, avg_tfidf), key=lambda x: x[1], reverse=True)

        return keywords
    except:
        return []

def sentiment_to_rating(sentiment, score=None):
    if sentiment == 'positive':
        return 5 if score is None or score > 0.5 else 4
    elif sentiment == 'negative':
        return 1 if score is None or score < -0.5 else 2
    else:
        return 3

def rating_to_sentiment(rating):
    if rating >= 4:
        return 'positive'
    elif rating <= 2:
        return 'negative'
    else:
        return 'neutral'
