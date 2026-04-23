"""
FAQ Chatbot - Core NLP Engine
Uses NLTK + TF-IDF cosine similarity to match user questions with FAQs.
"""

import json
import re
import string
import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── NLTK Data Download ──────────────────────────────────────────────
def download_nltk_data():
    resources = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger', 'punkt_tab']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass

download_nltk_data()

# ── NLTK Imports with Graceful Fallback ────────────────────────────
# Bundled English stop words (used if NLTK corpus unavailable)
_BUNDLED_STOPWORDS = {
    'i','me','my','myself','we','our','ours','ourselves','you',"you're","you've",
    "you'll","you'd",'your','yours','yourself','yourselves','he','him','his',
    'himself','she',"she's",'her','hers','herself','it',"it's",'its','itself',
    'they','them','their','theirs','themselves','what','which','who','whom',
    'this','that',"that'll",'these','those','am','is','are','was','were','be',
    'been','being','have','has','had','having','do','does','did','doing','a',
    'an','the','and','but','if','or','because','as','until','while','of','at',
    'by','for','with','about','against','between','into','through','during',
    'before','after','above','below','to','from','up','down','in','out','on',
    'off','over','under','again','further','then','once','here','there','when',
    'where','why','how','all','both','each','few','more','most','other','some',
    'such','no','nor','not','only','own','same','so','than','too','very','s',
    't','can','will','just','don',"don't",'should',"should've",'now','d','ll',
    'm','o','re','ve','y','ain',"aren't","couldn't","didn't","doesn't",
    "hadn't","hasn't","haven't","isn't","mightn't","mustn't","needn't",
    "shan't","shouldn't","wasn't","weren't","won't","wouldn't",'its',
}

try:
    from nltk.corpus import stopwords as _nltk_sw
    _STOP_WORDS = set(_nltk_sw.words('english'))
except Exception:
    _STOP_WORDS = _BUNDLED_STOPWORDS

def _make_lemmatizer():
    try:
        from nltk.stem import WordNetLemmatizer as _WNL
        lem = _WNL()
        lem.lemmatize("testing")   # force-load WordNet now; raises LookupError if missing
        return lem.lemmatize
    except Exception:
        # Naive suffix stripping fallback
        def _simple(word):
            for sfx in ('ing', 'tion', 'tions', 'ness', 'ment', 'ies', 'es', 's'):
                if word.endswith(sfx) and len(word) - len(sfx) > 2:
                    return word[:-len(sfx)]
            return word
        return _simple

_lemmatize = _make_lemmatizer()

try:
    from nltk.tokenize import word_tokenize as _word_tokenize
    # Test it actually works
    _word_tokenize("test sentence")
    def _tokenize(text):
        return _word_tokenize(text)
except Exception:
    def _tokenize(text):
        return re.findall(r'\b[a-z0-9]+\b', text.lower())


class FAQChatbot:
    def __init__(self, faq_file: str = "faqs.json"):
        self.stop_words = _STOP_WORDS
        self.vectorizer = TfidfVectorizer()
        self.faqs = []
        self.faq_vectors = None
        self.load_faqs(faq_file)

    # ──────────────────────────────────────────
    # Data Loading
    # ──────────────────────────────────────────

    def load_faqs(self, faq_file: str):
        """Load FAQ data from a JSON file and vectorize questions."""
        with open(faq_file, 'r', encoding='utf-8') as f:
            self.faqs = json.load(f)

        questions = [self.preprocess(faq['question']) for faq in self.faqs]
        self.faq_vectors = self.vectorizer.fit_transform(questions)
        print(f"✅ Loaded {len(self.faqs)} FAQs successfully.")

    # ──────────────────────────────────────────
    # NLP Preprocessing
    # ──────────────────────────────────────────

    def preprocess(self, text: str) -> str:
        """
        Full NLP preprocessing pipeline:
          1. Lowercase
          2. Remove punctuation & special characters
          3. Tokenize
          4. Remove stop words
          5. Lemmatize
        """
        # 1. Lowercase
        text = text.lower()

        # 2. Remove punctuation and special chars
        text = re.sub(r'[^a-z0-9\s]', '', text)
        text = text.translate(str.maketrans('', '', string.punctuation))

        # 3. Tokenize
        tokens = _tokenize(text)

        # 4. Remove stop words
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 1]

        # 5. Lemmatize
        tokens = [_lemmatize(t) for t in tokens]

        return ' '.join(tokens)

    # ──────────────────────────────────────────
    # Matching
    # ──────────────────────────────────────────

    def find_best_match(self, user_question: str, threshold: float = 0.15):
        """
        Find the most similar FAQ using TF-IDF + cosine similarity.

        Returns:
            dict with keys: answer, question, score, matched
        """
        processed = self.preprocess(user_question)

        if not processed.strip():
            return {
                'matched': False,
                'answer': "I couldn't understand your question. Could you rephrase it?",
                'question': None,
                'score': 0.0
            }

        user_vector = self.vectorizer.transform([processed])
        similarities = cosine_similarity(user_vector, self.faq_vectors).flatten()

        best_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])

        if best_score >= threshold:
            return {
                'matched': True,
                'answer': self.faqs[best_idx]['answer'],
                'question': self.faqs[best_idx]['question'],
                'score': round(best_score, 4)
            }
        else:
            return {
                'matched': False,
                'answer': (
                    "I'm sorry, I don't have an answer for that question. "
                    "Please try rephrasing, or contact our support team directly."
                ),
                'question': None,
                'score': round(best_score, 4)
            }

    def get_all_faqs(self):
        """Return all FAQ questions (for display)."""
        return [(faq['id'], faq['question']) for faq in self.faqs]

    # ──────────────────────────────────────────
    # CLI Chat Loop
    # ──────────────────────────────────────────

    def chat(self):
        """Run an interactive command-line chatbot session."""
        print("\n" + "="*60)
        print("  🤖  FAQ Chatbot  |  Type 'quit' to exit")
        print("="*60)
        print("Ask me anything about our products and services!\n")

        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBot: Goodbye! 👋")
                break

            if not user_input:
                continue

            if user_input.lower() in ('quit', 'exit', 'bye'):
                print("Bot: Goodbye! Have a great day! 👋")
                break

            result = self.find_best_match(user_input)
            print(f"\nBot: {result['answer']}")
            if result['matched']:
                print(f"     [Matched: \"{result['question']}\" | Score: {result['score']}]")
            print()


# ──────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────

if __name__ == '__main__':
    bot = FAQChatbot(faq_file='faqs.json')
    bot.chat()
