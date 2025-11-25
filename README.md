# Sentiment Analysis System

Comprehensive NLP system for analyzing sentiment in reviews, customer feedback, and social media text.

## Overview

Automatically classify text as positive, negative, or neutral using multiple analysis methods including machine learning, rule-based approaches, and aspect-based sentiment analysis.

### Key Features

- Multiple analysis methods (ML, VADER, TextBlob)
- Aspect-based sentiment detection
- Batch processing support
- Word cloud visualization
- Feature importance analysis
- Interactive dashboard
- Real-time prediction

## Business Value

**Customer Insights:**
- Understand customer satisfaction
- Identify product strengths and weaknesses
- Track brand reputation
- Prioritize improvement areas

**Operational Efficiency:**
- Automate feedback analysis
- Reduce manual review time
- Scale customer intelligence
- Enable data-driven decisions

## Project Structure

```
7. Sentiment Analysis System/
├── data/
│   └── reviews.csv              # Generated review data
├── models/                       # Trained models
├── src/
│   ├── data_generator.py        # Synthetic review generation
│   ├── text_preprocessor.py    # NLP preprocessing
│   ├── sentiment_models.py     # ML and rule-based models
│   ├── aspect_analyzer.py      # Aspect-based analysis
│   └── utils.py                 # Utilities
├── dashboard/
│   └── app.py                   # Streamlit interface
├── requirements.txt
└── README.md
```

## Installation

```bash
cd "7. Sentiment Analysis System"
pip install -r requirements.txt
```

Download NLTK data:

```python
import nltk
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')
```

## Quick Start

### Launch Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard includes:
- Single text analysis
- Batch processing
- Model performance metrics
- Data insights and visualizations

### Generate Sample Data

```python
from src.data_generator import ReviewDataGenerator

generator = ReviewDataGenerator()
df = generator.generate_dataset(n_samples=5000)
```

### Train Model

```python
from src.text_preprocessor import TextPreprocessor
from src.sentiment_models import SentimentClassifier
from sklearn.model_selection import train_test_split

preprocessor = TextPreprocessor(use_lemmatization=True, remove_stopwords=True)

X = preprocessor.preprocess_batch(df['review'].tolist())
y = df['sentiment'].tolist()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = SentimentClassifier(model_type='logistic', vectorizer_type='tfidf')
model.train(X_train, y_train)

metrics = model.evaluate(X_test, y_test)
print(metrics)
```

### Analyze Text

```python
from src.sentiment_models import RuleBasedSentiment

text = "This product is amazing! Highly recommend it."

ml_sentiment = model.predict([preprocessor.preprocess(text)])[0]
print(f"ML Prediction: {ml_sentiment}")

vader = RuleBasedSentiment(method='vader')
vader_sentiment, vader_score = vader.analyze(text)
print(f"VADER: {vader_sentiment} (score: {vader_score})")
```

### Aspect-Based Analysis

```python
from src.aspect_analyzer import AspectBasedSentiment

analyzer = AspectBasedSentiment()
text = "Great quality but the price is too high. Customer service was excellent."

summary = analyzer.get_summary(text)
print("Positive aspects:", summary['positive_aspects'])
print("Negative aspects:", summary['negative_aspects'])
```

## Analysis Methods

### 1. Machine Learning (Supervised)

Trained classifier using:
- **Preprocessing:** Lowercasing, stop word removal, lemmatization
- **Vectorization:** TF-IDF with unigrams and bigrams
- **Model:** Logistic Regression (default)
- **Output:** Sentiment class and confidence scores

Advantages:
- High accuracy with proper training
- Customizable to specific domains
- Probability scores for confidence

Models supported:
- Logistic Regression (best balance)
- Naive Bayes (fast, baseline)
- SVM (high accuracy)
- Random Forest (robust)

### 2. Rule-Based (VADER)

Valence Aware Dictionary and Sentiment Reasoner:
- Pre-built sentiment lexicon
- No training required
- Optimized for social media text
- Handles emoticons, slang, capitalization

Output:
- Compound score (-1 to +1)
- Positive/negative/neutral classification
- Individual pos/neg/neu scores

### 3. TextBlob

Pattern-based sentiment analysis:
- Simple API
- Polarity score (-1 to +1)
- Subjectivity score (0 to 1)
- Good for general text

### 4. Aspect-Based Sentiment

Analyzes sentiment for specific aspects:

**Detected Aspects:**
- Quality
- Price/Value
- Performance
- Design/Appearance
- Durability
- Customer Service
- Ease of Use

For each aspect:
- Sentiment classification
- Confidence score
- Contributing text

## Text Preprocessing

### Cleaning Steps

1. **Lowercasing:** Convert to lowercase
2. **URL Removal:** Remove http/https links
3. **Mention Removal:** Remove @mentions
4. **Hashtag Removal:** Remove #hashtags
5. **Punctuation Removal:** Strip punctuation
6. **Number Removal:** Remove digits
7. **Whitespace Normalization:** Clean extra spaces

### NLP Processing

1. **Tokenization:** Split into words
2. **Stop Word Removal:** Remove common words (the, is, at, etc.)
3. **Lemmatization:** Convert to base form (running -> run)
4. **Filtering:** Remove short words (< 3 characters)

## Feature Engineering

### TF-IDF Vectorization

**Term Frequency-Inverse Document Frequency:**
- Weighs words by importance
- Reduces impact of common words
- Captures discriminative features

**Configuration:**
- Max features: 5000
- N-gram range: (1, 2)
- Min document frequency: 2
- Max document frequency: 0.8

### N-Grams

Captures word combinations:
- Unigrams: Single words ("great", "terrible")
- Bigrams: Word pairs ("not good", "highly recommend")

## Model Performance

Typical metrics on generated data:

**Machine Learning Model:**
- Accuracy: 85-90%
- Precision: 82-88%
- Recall: 80-86%
- F1-Score: 83-87%

**VADER:**
- Accuracy: 75-80%
- Works well on social media text
- No training required

Performance varies based on:
- Data quality and diversity
- Domain specificity
- Text length and complexity
- Training data size

## Dashboard Features

### Single Text Analysis

- Input text via typing or pasting
- Choose analysis method
- Real-time sentiment prediction
- Confidence scores
- Probability distribution
- Aspect-based breakdown

### Batch Processing

- Upload CSV files
- Process multiple texts
- Download results
- Distribution visualizations
- Comparative analysis (ML vs VADER)

### Model Performance

- Confusion matrix
- Classification metrics
- Feature importance
- Top words per sentiment class

### Data Insights

- Sentiment distribution
- Rating correlations
- Word clouds (positive/negative)
- Sample reviews by sentiment

## Use Cases

### E-commerce

**Product Reviews:**
- Monitor product satisfaction
- Identify improvement areas
- Track competitor products
- Prioritize product development

**Customer Feedback:**
- Analyze support tickets
- Measure customer satisfaction
- Identify pain points

### Social Media

**Brand Monitoring:**
- Track brand mentions
- Measure campaign effectiveness
- Identify PR crises early
- Analyze competitor sentiment

**Influencer Analysis:**
- Evaluate influencer sentiment
- Track campaign performance
- Audience reaction analysis

### Market Research

**Consumer Insights:**
- Product launch feedback
- Feature preference analysis
- Market trend detection
- Competitive positioning

### Customer Service

**Ticket Analysis:**
- Prioritize urgent issues
- Identify common complaints
- Measure service quality
- Track resolution satisfaction

## Real-World Integration

### Data Sources

Compatible with:
- Amazon/Yelp reviews
- Twitter/Reddit posts
- Customer surveys
- Support tickets
- App store reviews

### Data Format

CSV with text column:
```csv
text,rating
"Great product!",5
"Terrible quality",1
```

Or use the preprocessor directly:
```python
texts = ["Review 1", "Review 2", "Review 3"]
sentiments = model.predict(preprocessor.preprocess_batch(texts))
```

## Advanced Usage

### Custom Training Data

```python
import pandas as pd

df = pd.read_csv('your_reviews.csv')

preprocessor = TextPreprocessor()
X = preprocessor.preprocess_batch(df['text'])
y = df['sentiment']

model = SentimentClassifier(model_type='logistic')
model.train(X_train, y_train)
```

### Feature Extraction

```python
top_features = model.get_top_features('positive', top_n=20)

for word, score in top_features:
    print(f"{word}: {score:.3f}")
```

### Aspect Customization

```python
aspect_analyzer = AspectBasedSentiment()

aspect_analyzer.aspects['shipping'] = ['shipping', 'delivery', 'package', 'arrived']

summary = aspect_analyzer.get_summary(review_text)
```

### Ensemble Predictions

```python
ml_pred = ml_model.predict([text])[0]
vader_pred, _ = vader.analyze(text)

if ml_pred == vader_pred:
    final_prediction = ml_pred
else:
    final_prediction = ml_pred
```

## Limitations

### Technical

- Sarcasm detection is challenging
- Context-dependent meanings may be missed
- Short texts have less context
- Negation handling can be imperfect
- Domain-specific jargon requires training

### Data

- Model quality depends on training data
- Imbalanced data affects performance
- New slang/terms not in training data
- Cross-domain generalization is limited

### Language

- Currently English only
- Cultural context variations
- Idioms and expressions
- Regional language differences

## Best Practices

### Data Collection

1. **Diverse Sources:** Include various text types
2. **Balanced Classes:** Equal positive/negative/neutral samples
3. **Quality Labels:** Accurate sentiment labels
4. **Sufficient Size:** At least 1000+ samples per class

### Model Selection

1. **Domain Match:** Choose model suited to your text type
2. **Performance Testing:** Validate on holdout data
3. **Regular Updates:** Retrain with new data
4. **Ensemble Methods:** Combine multiple models

### Deployment

1. **API Endpoint:** Create REST API for integration
2. **Batch Processing:** Handle large datasets efficiently
3. **Monitoring:** Track prediction distribution over time
4. **Feedback Loop:** Collect corrections to improve model

## Troubleshooting

### Low Accuracy

- Check data quality and labels
- Increase training data size
- Try different models
- Adjust preprocessing steps
- Use domain-specific training data

### Slow Processing

- Use batch prediction
- Reduce max_features in TF-IDF
- Use Naive Bayes instead of SVM
- Simplify preprocessing

### Inconsistent Predictions

- Ensemble multiple methods
- Increase training data diversity
- Review edge cases manually
- Adjust classification thresholds

## Future Enhancements

### Technical

- Deep learning models (LSTM, BERT, GPT)
- Multi-language support
- Emotion detection (joy, anger, fear, sadness)
- Sarcasm detection
- Named entity recognition integration
- Real-time streaming analysis

### Business

- API endpoint deployment
- Database integration
- Automated reporting
- Alert system for negative sentiment
- Trend analysis over time
- Competitor comparison

## Performance Optimization

### Speed

```python
model = SentimentClassifier(model_type='naive_bayes')

preprocessor = TextPreprocessor(use_lemmatization=False, remove_stopwords=True)

batch_size = 1000
for i in range(0, len(texts), batch_size):
    batch = texts[i:i+batch_size]
    predictions = model.predict(batch)
```

### Accuracy

```python
from sklearn.ensemble import VotingClassifier

models = [
    ('nb', MultinomialNB()),
    ('lr', LogisticRegression()),
    ('svm', LinearSVC())
]

ensemble = VotingClassifier(estimators=models, voting='soft')
```

## Evaluation Metrics

### Accuracy

Overall correctness: (TP + TN) / Total

Good when classes are balanced

### Precision

Of predicted positives, how many are correct: TP / (TP + FP)

Important when false positives are costly

### Recall

Of actual positives, how many we found: TP / (TP + FN)

Important when false negatives are costly

### F1-Score

Harmonic mean of precision and recall

Balanced metric for imbalanced data

## Resources

### Datasets

- Amazon Product Reviews
- Yelp Reviews Dataset
- Twitter Sentiment140
- IMDB Movie Reviews
- Stanford Sentiment Treebank

### Papers

- "VADER: A Parsimonious Rule-based Model for Sentiment Analysis"
- "Sentiment Analysis and Opinion Mining" (Liu)
- "Aspect-Based Sentiment Analysis" (Pontiki et al.)

### Libraries

- NLTK: Natural Language Toolkit
- TextBlob: Simplified Text Processing
- VADER: Sentiment Analysis
- scikit-learn: Machine Learning

## License

MIT License

---

**Note:** This system is for educational and business analytics purposes. Ensure compliance with data privacy regulations and terms of service when analyzing user-generated content.
