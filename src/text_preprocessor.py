import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer

class TextPreprocessor:
    def __init__(self, use_lemmatization=True, remove_stopwords=True):
        self.use_lemmatization = use_lemmatization
        self.remove_stopwords = remove_stopwords

        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            try:
                nltk.download('stopwords', quiet=True)
                self.stop_words = set(stopwords.words('english'))
            except:
                self.stop_words = set()

        try:
            word_tokenize("test")
        except LookupError:
            nltk.download('punkt', quiet=True)

        if use_lemmatization:
            try:
                self.lemmatizer = WordNetLemmatizer()
                self.lemmatizer.lemmatize("test")
            except LookupError:
                nltk.download('wordnet', quiet=True)
                self.lemmatizer = WordNetLemmatizer()
        else:
            self.stemmer = PorterStemmer()

    def clean_text(self, text):
        if not isinstance(text, str):
            return ""

        text = text.lower()

        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

        text = re.sub(r'@\w+', '', text)

        text = re.sub(r'#\w+', '', text)

        emoticons = re.findall(r'[:;=][oO\-]?[D\)\]\(\]/\\OpP]', text)

        text = re.sub(r'[:;=][oO\-]?[D\)\]\(\]/\\OpP]', '', text)

        text = text.translate(str.maketrans('', '', string.punctuation))

        text = re.sub(r'\d+', '', text)

        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def tokenize(self, text):
        try:
            tokens = word_tokenize(text)
        except:
            tokens = text.split()

        return tokens

    def remove_stop_words(self, tokens):
        if self.remove_stopwords and self.stop_words:
            tokens = [token for token in tokens if token not in self.stop_words]

        return tokens

    def lemmatize_or_stem(self, tokens):
        if self.use_lemmatization:
            tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        else:
            tokens = [self.stemmer.stem(token) for token in tokens]

        return tokens

    def preprocess(self, text):
        text = self.clean_text(text)

        tokens = self.tokenize(text)

        tokens = self.remove_stop_words(tokens)

        tokens = self.lemmatize_or_stem(tokens)

        tokens = [token for token in tokens if len(token) > 2]

        return ' '.join(tokens)

    def preprocess_batch(self, texts):
        return [self.preprocess(text) for text in texts]
