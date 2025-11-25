import sys
from pathlib import Path

current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from wordcloud import WordCloud
import matplotlib.pyplot as plt

from src.data_generator import ReviewDataGenerator
from src.text_preprocessor import TextPreprocessor
from src.sentiment_models import SentimentClassifier, RuleBasedSentiment
from src.aspect_analyzer import AspectBasedSentiment
from src.utils import get_sentiment_statistics, extract_keywords
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="wide"
)

@st.cache_data
def load_or_generate_data():
    data_path = Path('data/reviews.csv')
    if data_path.exists():
        return pd.read_csv(data_path)
    else:
        generator = ReviewDataGenerator()
        return generator.generate_dataset(n_samples=5000)

@st.cache_resource
def train_models(df):
    preprocessor = TextPreprocessor(use_lemmatization=True, remove_stopwords=True)

    X = preprocessor.preprocess_batch(df['review'].tolist())
    y = df['sentiment'].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = SentimentClassifier(model_type='logistic', vectorizer_type='tfidf')
    model.train(X_train, y_train)

    metrics = model.evaluate(X_test, y_test)

    return model, preprocessor, metrics

def main():
    st.title("Sentiment Analysis System")
    st.markdown("Analyze sentiment in reviews, feedback, and social media text")

    tabs = st.tabs([
        "Single Text Analysis",
        "Batch Analysis",
        "Model Performance",
        "Data Insights",
        "About"
    ])

    df = load_or_generate_data()
    ml_model, preprocessor, metrics = train_models(df)
    rule_based = RuleBasedSentiment(method='vader')
    aspect_analyzer = AspectBasedSentiment()

    with tabs[0]:
        st.header("Analyze Text Sentiment")

        input_method = st.radio("Input Method", ["Type Text", "Paste Text"])

        if input_method == "Type Text":
            user_text = st.text_input("Enter text to analyze:", "")
        else:
            user_text = st.text_area("Paste text to analyze:", height=150)

        col1, col2 = st.columns(2)

        with col1:
            analysis_method = st.selectbox(
                "Analysis Method",
                ["Machine Learning (Trained Model)", "Rule-Based (VADER)", "TextBlob", "All Methods"]
            )

        with col2:
            show_aspects = st.checkbox("Show Aspect-Based Analysis", value=True)

        if st.button("Analyze Sentiment", type="primary") and user_text:
            st.markdown("---")

            if analysis_method in ["Machine Learning (Trained Model)", "All Methods"]:
                st.subheader("Machine Learning Model")

                processed_text = preprocessor.preprocess(user_text)
                ml_prediction = ml_model.predict([processed_text])[0]
                ml_proba = ml_model.predict_proba([processed_text])[0]

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Predicted Sentiment", ml_prediction.upper())

                sentiment_idx = list(ml_model.model.classes_).index(ml_prediction)
                confidence = ml_proba[sentiment_idx]

                with col2:
                    st.metric("Confidence", f"{confidence:.1%}")

                with col3:
                    color = "green" if ml_prediction == "positive" else "red" if ml_prediction == "negative" else "gray"
                    st.markdown(f"<h3 style='color: {color};'>{'😊' if ml_prediction == 'positive' else '😞' if ml_prediction == 'negative' else '😐'}</h3>", unsafe_allow_html=True)

                proba_df = pd.DataFrame({
                    'Sentiment': ml_model.model.classes_,
                    'Probability': ml_proba
                })

                fig = px.bar(
                    proba_df,
                    x='Sentiment',
                    y='Probability',
                    title="Sentiment Probabilities",
                    color='Sentiment',
                    color_discrete_map={'positive': 'green', 'negative': 'red', 'neutral': 'gray'}
                )

                st.plotly_chart(fig, use_container_width=True)

            if analysis_method in ["Rule-Based (VADER)", "All Methods"]:
                st.subheader("VADER Sentiment Analyzer")

                vader_sentiment, vader_score = rule_based.analyze_vader(user_text)

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("VADER Sentiment", vader_sentiment.upper())

                with col2:
                    st.metric("Compound Score", f"{vader_score:.3f}")

                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=vader_score,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Sentiment Score"},
                    gauge={
                        'axis': {'range': [-1, 1]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [-1, -0.05], 'color': "lightcoral"},
                            {'range': [-0.05, 0.05], 'color': "lightgray"},
                            {'range': [0.05, 1], 'color': "lightgreen"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 0
                        }
                    }
                ))

                st.plotly_chart(fig, use_container_width=True)

            if analysis_method == "TextBlob":
                st.subheader("TextBlob Sentiment Analyzer")

                from textblob import TextBlob
                blob = TextBlob(user_text)
                polarity = blob.sentiment.polarity
                subjectivity = blob.sentiment.subjectivity

                textblob_sentiment = 'positive' if polarity > 0.1 else 'negative' if polarity < -0.1 else 'neutral'

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Sentiment", textblob_sentiment.upper())

                with col2:
                    st.metric("Polarity", f"{polarity:.3f}")

                with col3:
                    st.metric("Subjectivity", f"{subjectivity:.3f}")

                st.info("Polarity: -1 (negative) to +1 (positive) | Subjectivity: 0 (objective) to 1 (subjective)")

            if show_aspects:
                st.markdown("---")
                st.subheader("Aspect-Based Sentiment Analysis")

                aspect_summary = aspect_analyzer.get_summary(user_text)

                if aspect_summary['aspects_found']:
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.write("**Positive Aspects:**")
                        if aspect_summary['positive_aspects']:
                            for aspect in aspect_summary['positive_aspects']:
                                st.write(f"- {aspect}")
                        else:
                            st.write("None")

                    with col2:
                        st.write("**Negative Aspects:**")
                        if aspect_summary['negative_aspects']:
                            for aspect in aspect_summary['negative_aspects']:
                                st.write(f"- {aspect}")
                        else:
                            st.write("None")

                    with col3:
                        st.write("**Neutral Aspects:**")
                        if aspect_summary['neutral_aspects']:
                            for aspect in aspect_summary['neutral_aspects']:
                                st.write(f"- {aspect}")
                        else:
                            st.write("None")

                    st.write("**Detailed Aspect Analysis:**")

                    aspect_data = []
                    for aspect, details in aspect_summary['details'].items():
                        aspect_data.append({
                            'Aspect': aspect.replace('_', ' ').title(),
                            'Sentiment': details['sentiment'],
                            'Score': details['score']
                        })

                    aspect_df = pd.DataFrame(aspect_data)

                    fig = px.bar(
                        aspect_df,
                        x='Aspect',
                        y='Score',
                        color='Sentiment',
                        title="Sentiment by Aspect",
                        color_discrete_map={'positive': 'green', 'negative': 'red', 'neutral': 'gray'}
                    )

                    st.plotly_chart(fig, use_container_width=True)

                else:
                    st.info("No specific aspects detected in the text.")

    with tabs[1]:
        st.header("Batch Sentiment Analysis")

        st.info("Upload a CSV file with a 'text' or 'review' column for batch analysis")

        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])

        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Data Preview")
            st.dataframe(batch_df.head())

            text_column = st.selectbox(
                "Select text column",
                batch_df.columns.tolist()
            )

            if st.button("Run Batch Analysis"):
                with st.spinner("Analyzing..."):
                    texts = batch_df[text_column].astype(str).tolist()

                    processed_texts = preprocessor.preprocess_batch(texts)
                    ml_predictions = ml_model.predict(processed_texts)
                    ml_probabilities = ml_model.predict_proba(processed_texts)

                    vader_results = rule_based.analyze_batch(texts)
                    vader_sentiments = [r[0] for r in vader_results]
                    vader_scores = [r[1] for r in vader_results]

                    max_probs = [max(probs) for probs in ml_probabilities]

                    results_df = pd.DataFrame({
                        'text': texts,
                        'ml_sentiment': ml_predictions,
                        'ml_confidence': max_probs,
                        'vader_sentiment': vader_sentiments,
                        'vader_score': vader_scores
                    })

                    st.success(f"Analyzed {len(results_df)} texts")

                    st.subheader("Analysis Results")
                    st.dataframe(results_df)

                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="Download Results",
                        data=csv,
                        file_name="sentiment_analysis_results.csv",
                        mime="text/csv"
                    )

                    col1, col2 = st.columns(2)

                    with col1:
                        st.subheader("ML Model Distribution")
                        ml_counts = pd.Series(ml_predictions).value_counts()
                        fig = px.pie(
                            values=ml_counts.values,
                            names=ml_counts.index,
                            title="Sentiment Distribution (ML)"
                        )
                        st.plotly_chart(fig, use_container_width=True)

                    with col2:
                        st.subheader("VADER Distribution")
                        vader_counts = pd.Series(vader_sentiments).value_counts()
                        fig = px.pie(
                            values=vader_counts.values,
                            names=vader_counts.index,
                            title="Sentiment Distribution (VADER)"
                        )
                        st.plotly_chart(fig, use_container_width=True)

        else:
            st.write("Sample CSV format:")

            sample_df = df[['review']].head(3)
            sample_df.columns = ['text']
            st.dataframe(sample_df)

            csv_sample = sample_df.to_csv(index=False)
            st.download_button(
                label="Download Sample CSV",
                data=csv_sample,
                file_name="sample_reviews.csv",
                mime="text/csv"
            )

    with tabs[2]:
        st.header("Model Performance Metrics")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        with col2:
            st.metric("Precision (Macro)", f"{metrics['precision_macro']:.2%}")
        with col3:
            st.metric("F1-Score (Macro)", f"{metrics['f1_macro']:.2%}")

        st.subheader("Confusion Matrix")

        cm = np.array(metrics['confusion_matrix'])
        classes = ml_model.model.classes_

        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=[f"Predicted {c}" for c in classes],
            y=[f"Actual {c}" for c in classes],
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 14},
            colorscale='Blues'
        ))

        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted",
            yaxis_title="Actual"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Classification Report")
        st.text(metrics['classification_report'])

        st.subheader("Top Features per Sentiment")

        for sentiment_class in ml_model.model.classes_:
            top_features = ml_model.get_top_features(sentiment_class, top_n=15)

            if top_features:
                st.write(f"**Top words for '{sentiment_class}' sentiment:**")

                features = [f[0] for f in top_features]
                scores = [f[1] for f in top_features]

                fig = px.bar(
                    x=scores,
                    y=features,
                    orientation='h',
                    title=f"Top 15 Features - {sentiment_class.title()}"
                )
                fig.update_layout(
                    xaxis_title="Coefficient",
                    yaxis_title="Word",
                    showlegend=False
                )

                st.plotly_chart(fig, use_container_width=True)

    with tabs[3]:
        st.header("Data Insights")

        stats = get_sentiment_statistics(df)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Reviews", stats['total_reviews'])

        with col2:
            if 'avg_rating' in stats:
                st.metric("Average Rating", f"{stats['avg_rating']:.2f}")

        with col3:
            majority_sentiment = max(stats['sentiment_counts'], key=stats['sentiment_counts'].get)
            st.metric("Most Common Sentiment", majority_sentiment.title())

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Sentiment Distribution")

            fig = px.pie(
                values=list(stats['sentiment_counts'].values()),
                names=list(stats['sentiment_counts'].keys()),
                title="Overall Sentiment Distribution"
            )

            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Sentiment Percentages")

            sentiment_pct_df = pd.DataFrame({
                'Sentiment': list(stats['sentiment_percentages'].keys()),
                'Percentage': list(stats['sentiment_percentages'].values())
            })

            fig = px.bar(
                sentiment_pct_df,
                x='Sentiment',
                y='Percentage',
                title="Sentiment Distribution (%)",
                color='Sentiment',
                color_discrete_map={'positive': 'green', 'negative': 'red', 'neutral': 'gray'}
            )

            st.plotly_chart(fig, use_container_width=True)

        if 'rating' in df.columns:
            st.subheader("Rating Distribution")

            fig = px.histogram(
                df,
                x='rating',
                color='sentiment',
                title="Rating Distribution by Sentiment",
                nbins=5
            )

            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Word Clouds")

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Positive Reviews**")
            positive_text = ' '.join(df[df['sentiment'] == 'positive']['review'].tolist())

            if positive_text:
                wordcloud = WordCloud(
                    width=400,
                    height=200,
                    background_color='white',
                    colormap='Greens'
                ).generate(positive_text)

                fig, ax = plt.subplots(figsize=(8, 4))
                ax.imshow(wordcloud, interpolation='bilinear')
                ax.axis('off')
                st.pyplot(fig)

        with col2:
            st.write("**Negative Reviews**")
            negative_text = ' '.join(df[df['sentiment'] == 'negative']['review'].tolist())

            if negative_text:
                wordcloud = WordCloud(
                    width=400,
                    height=200,
                    background_color='white',
                    colormap='Reds'
                ).generate(negative_text)

                fig, ax = plt.subplots(figsize=(8, 4))
                ax.imshow(wordcloud, interpolation='bilinear')
                ax.axis('off')
                st.pyplot(fig)

        st.subheader("Sample Reviews by Sentiment")

        for sentiment in ['positive', 'negative', 'neutral']:
            with st.expander(f"{sentiment.title()} Reviews (Sample)"):
                sample_reviews = df[df['sentiment'] == sentiment]['review'].head(5)
                for i, review in enumerate(sample_reviews, 1):
                    st.write(f"{i}. {review}")

    with tabs[4]:
        st.header("About Sentiment Analysis")

        st.markdown("""
        ### What is Sentiment Analysis?

        Sentiment analysis uses natural language processing and machine learning to determine
        the emotional tone of text. It classifies text as positive, negative, or neutral.

        ### Applications

        **Business:**
        - Customer feedback analysis
        - Product review monitoring
        - Brand reputation management
        - Market research

        **Social Media:**
        - Public opinion tracking
        - Trend analysis
        - Crisis detection
        - Influencer monitoring

        **Customer Service:**
        - Support ticket prioritization
        - Customer satisfaction measurement
        - Service quality improvement

        ### Methods Used

        **1. Machine Learning (Supervised)**
        - Trained on labeled data
        - Uses TF-IDF vectorization
        - Logistic Regression classifier
        - High accuracy with proper training

        **2. Rule-Based (VADER)**
        - Valence Aware Dictionary and Sentiment Reasoner
        - Pre-built sentiment lexicon
        - No training required
        - Good for social media text

        **3. TextBlob**
        - Simple API
        - Pattern-based approach
        - Provides polarity and subjectivity scores

        **4. Aspect-Based Analysis**
        - Identifies specific aspects (quality, price, etc.)
        - Determines sentiment per aspect
        - More granular insights

        ### Features

        **Text Preprocessing:**
        - Lowercasing
        - URL and mention removal
        - Punctuation removal
        - Stop word removal
        - Lemmatization/Stemming

        **Feature Extraction:**
        - TF-IDF (Term Frequency-Inverse Document Frequency)
        - N-grams (unigrams and bigrams)
        - Handles up to 5000 features

        **Classification:**
        - Multi-class (positive/negative/neutral)
        - Probability scores
        - Confidence metrics

        ### Performance Metrics

        **Accuracy:** Overall correctness

        **Precision:** Correctness of positive predictions

        **Recall:** Coverage of actual positive cases

        **F1-Score:** Harmonic mean of precision and recall

        ### Limitations

        - Sarcasm and irony detection is challenging
        - Context-dependent meanings
        - Language and cultural nuances
        - Emoji and slang interpretation
        - Domain-specific terminology

        ### Best Practices

        1. **Data Quality:** Clean, representative training data
        2. **Regular Updates:** Retrain with new data
        3. **Domain Adaptation:** Customize for specific industries
        4. **Human Review:** Validate critical decisions
        5. **Multi-Method:** Combine different approaches

        ### Use Cases by Industry

        **E-commerce:**
        - Product review analysis
        - Seller rating analysis
        - Customer service improvement

        **Hospitality:**
        - Hotel review monitoring
        - Service quality tracking
        - Competitive analysis

        **Finance:**
        - Market sentiment tracking
        - News sentiment analysis
        - Customer feedback analysis

        **Healthcare:**
        - Patient feedback analysis
        - Service quality monitoring
        - Public health sentiment tracking

        ### Technical Stack

        - **NLP:** NLTK, TextBlob, VADER
        - **ML:** scikit-learn (Logistic Regression, TF-IDF)
        - **Visualization:** Plotly, Matplotlib, WordCloud
        - **Dashboard:** Streamlit

        ### Future Enhancements

        - Deep learning models (LSTM, BERT)
        - Multi-language support
        - Emotion detection (joy, anger, fear, etc.)
        - Sarcasm detection
        - Real-time social media monitoring
        - API endpoint for integration
        """)

if __name__ == "__main__":
    main()
