import re
from collections import defaultdict

class AspectBasedSentiment:
    def __init__(self):
        self.aspects = {
            'quality': ['quality', 'build', 'construction', 'material', 'made', 'craftsmanship'],
            'price': ['price', 'cost', 'expensive', 'cheap', 'value', 'worth', 'money'],
            'performance': ['performance', 'speed', 'fast', 'slow', 'efficient', 'works', 'function'],
            'design': ['design', 'look', 'appearance', 'style', 'color', 'aesthetic', 'beautiful'],
            'durability': ['durable', 'sturdy', 'strong', 'weak', 'fragile', 'last', 'broke'],
            'service': ['service', 'support', 'help', 'customer', 'delivery', 'shipping'],
            'ease_of_use': ['easy', 'simple', 'complicated', 'difficult', 'user-friendly', 'intuitive']
        }

        self.positive_words = [
            'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'love',
            'best', 'perfect', 'awesome', 'outstanding', 'superb', 'happy', 'satisfied',
            'recommend', 'impressive', 'quality', 'reliable', 'comfortable'
        ]

        self.negative_words = [
            'bad', 'terrible', 'awful', 'horrible', 'poor', 'worst', 'hate', 'disappointed',
            'disappointing', 'useless', 'waste', 'broken', 'defective', 'cheap', 'unreliable',
            'uncomfortable', 'difficult', 'problem', 'issue'
        ]

    def extract_aspects(self, text):
        text_lower = text.lower()
        found_aspects = []

        for aspect_name, keywords in self.aspects.items():
            for keyword in keywords:
                if keyword in text_lower:
                    found_aspects.append(aspect_name)
                    break

        return list(set(found_aspects))

    def get_aspect_sentiment(self, text, aspect):
        text_lower = text.lower()

        aspect_keywords = self.aspects.get(aspect, [])

        sentences = re.split(r'[.!?]+', text_lower)

        relevant_sentences = []
        for sentence in sentences:
            if any(keyword in sentence for keyword in aspect_keywords):
                relevant_sentences.append(sentence)

        if not relevant_sentences:
            return 'neutral', 0.0

        positive_count = 0
        negative_count = 0

        for sentence in relevant_sentences:
            words = sentence.split()
            for word in words:
                if word in self.positive_words:
                    positive_count += 1
                elif word in self.negative_words:
                    negative_count += 1

        if positive_count > negative_count:
            sentiment = 'positive'
            score = (positive_count - negative_count) / (positive_count + negative_count + 1)
        elif negative_count > positive_count:
            sentiment = 'negative'
            score = -(negative_count - positive_count) / (positive_count + negative_count + 1)
        else:
            sentiment = 'neutral'
            score = 0.0

        return sentiment, score

    def analyze(self, text):
        aspects = self.extract_aspects(text)

        aspect_sentiments = {}
        for aspect in aspects:
            sentiment, score = self.get_aspect_sentiment(text, aspect)
            aspect_sentiments[aspect] = {
                'sentiment': sentiment,
                'score': score
            }

        return aspect_sentiments

    def get_summary(self, text):
        aspect_sentiments = self.analyze(text)

        summary = {
            'aspects_found': list(aspect_sentiments.keys()),
            'positive_aspects': [k for k, v in aspect_sentiments.items() if v['sentiment'] == 'positive'],
            'negative_aspects': [k for k, v in aspect_sentiments.items() if v['sentiment'] == 'negative'],
            'neutral_aspects': [k for k, v in aspect_sentiments.items() if v['sentiment'] == 'neutral'],
            'details': aspect_sentiments
        }

        return summary
