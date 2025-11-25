import numpy as np
import pandas as pd
from pathlib import Path

class ReviewDataGenerator:
    def __init__(self, random_state=42):
        self.random_state = random_state
        np.random.seed(random_state)

        self.positive_templates = [
            "This product is {adj1} and {adj2}! I {verb} it.",
            "Absolutely {adj1}! Highly recommend this {noun}.",
            "Best {noun} I've ever {verb}. Very {adj1} and {adj2}.",
            "Amazing quality! The {noun} is {adj1} and works {adv}.",
            "Love this! So {adj1} and {adj2}. {verb} using it daily.",
            "Outstanding {noun}! Exceeded my expectations. Very {adj1}.",
            "Fantastic purchase! The {noun} is {adj1} and {adj2}.",
            "Excellent product! I {verb} it. Highly {adj1}.",
            "Perfect! Just what I needed. Very {adj1} and {adj2}.",
            "Great value! The {noun} is {adj1} and works {adv}."
        ]

        self.negative_templates = [
            "This {noun} is {adj1} and {adj2}. Very disappointed.",
            "Terrible quality. The {noun} {verb} and is {adj1}.",
            "Waste of money. {adj1} and {adj2}. Would not recommend.",
            "Poor {noun}. It {verb} after one use. Very {adj1}.",
            "Disappointing. The {noun} is {adj1} and works {adv}.",
            "Awful product. {adj1} and {adj2}. Returning it.",
            "Not worth it. The {noun} is {adj1} and {verb}.",
            "Bad experience. Very {adj1} and {adj2}. Avoid this {noun}.",
            "Horrible {noun}. It {verb} constantly. So {adj1}.",
            "Defective product. {adj1} quality and {adj2} performance."
        ]

        self.neutral_templates = [
            "The {noun} is okay. Nothing special, but works.",
            "Average product. The {noun} is {adj1} but acceptable.",
            "It's fine. The {noun} works as expected. Somewhat {adj1}.",
            "Decent {noun}. Not {adj1} but not {adj2} either.",
            "Fair quality. The {noun} is adequate for the price.",
            "Standard {noun}. It works. Could be {adj1}.",
            "Acceptable product. The {noun} is {adj1} enough.",
            "Reasonable {noun}. Works fine but nothing {adj2}.",
            "Moderate quality. The {noun} is {adj1} and basic.",
            "Satisfactory {noun}. Does the job. Fairly {adj1}."
        ]

        self.positive_words = {
            'adj1': ['excellent', 'amazing', 'fantastic', 'great', 'wonderful', 'perfect', 'outstanding', 'superb'],
            'adj2': ['reliable', 'durable', 'efficient', 'useful', 'practical', 'sturdy', 'comfortable', 'beautiful'],
            'verb': ['love', 'enjoy', 'recommend', 'appreciate', 'adore'],
            'adv': ['perfectly', 'excellently', 'wonderfully', 'flawlessly', 'smoothly'],
            'noun': ['product', 'item', 'purchase', 'device', 'gadget', 'tool']
        }

        self.negative_words = {
            'adj1': ['terrible', 'awful', 'horrible', 'poor', 'disappointing', 'defective', 'cheap', 'useless'],
            'adj2': ['unreliable', 'fragile', 'inefficient', 'uncomfortable', 'broken', 'flimsy', 'defective'],
            'verb': ['broke', 'failed', 'malfunctioned', 'stopped working', 'fell apart'],
            'adv': ['poorly', 'badly', 'terribly', 'horribly', 'inadequately'],
            'noun': ['product', 'item', 'purchase', 'device', 'waste', 'junk']
        }

        self.neutral_words = {
            'adj1': ['average', 'acceptable', 'adequate', 'decent', 'fair', 'moderate', 'standard', 'okay'],
            'adj2': ['special', 'impressive', 'remarkable', 'notable', 'exceptional'],
            'noun': ['product', 'item', 'purchase', 'device', 'thing']
        }

    def generate_review(self, sentiment):
        if sentiment == 'positive':
            template = np.random.choice(self.positive_templates)
            words = self.positive_words
        elif sentiment == 'negative':
            template = np.random.choice(self.negative_templates)
            words = self.negative_words
        else:
            template = np.random.choice(self.neutral_templates)
            words = self.neutral_words

        review = template
        for key, values in words.items():
            if f'{{{key}}}' in review:
                review = review.replace(f'{{{key}}}', np.random.choice(values))

        return review

    def generate_dataset(self, n_samples=5000, output_path='data/reviews.csv'):
        sentiments = np.random.choice(
            ['positive', 'negative', 'neutral'],
            size=n_samples,
            p=[0.5, 0.3, 0.2]
        )

        reviews = []
        ratings = []

        for sentiment in sentiments:
            review = self.generate_review(sentiment)
            reviews.append(review)

            if sentiment == 'positive':
                rating = np.random.choice([4, 5], p=[0.3, 0.7])
            elif sentiment == 'negative':
                rating = np.random.choice([1, 2], p=[0.7, 0.3])
            else:
                rating = 3

            ratings.append(rating)

        df = pd.DataFrame({
            'review': reviews,
            'sentiment': sentiments,
            'rating': ratings
        })

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_file, index=False)

        print(f"Generated {n_samples} reviews")
        print(f"Sentiment distribution:\n{df['sentiment'].value_counts()}")
        print(f"Saved to: {output_path}")

        return df

if __name__ == "__main__":
    generator = ReviewDataGenerator()
    df = generator.generate_dataset(n_samples=5000)
    print("\nSample Reviews:")
    print(df.groupby('sentiment').head(2))
