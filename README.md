# 🤖 FAQ Chatbot — NLP-Powered Customer Support Assistant

A full-stack FAQ chatbot built with **Python**, **NLTK**, and **scikit-learn** that matches user questions to the most relevant FAQ using **TF-IDF vectorization** and **cosine similarity**. Comes with a clean chat UI served by a **Flask** REST API.

---

## 📌 Project Overview

This project was built as part of an NLP internship task. The chatbot:

- **Collects** FAQs (questions + answers) from a structured JSON file
- **Preprocesses** text using NLTK (tokenization, stop word removal, lemmatization)
- **Matches** user queries to FAQs using TF-IDF + cosine similarity
- **Responds** via a CLI interface or a web-based chat UI
- **Serves** the UI through a Flask REST API

---

## 📁 Project Structure

```
faq_chatbot/
│
├── chatbot.py          # Core NLP engine (preprocessing + matching)
├── app.py              # Flask REST API server
├── index.html          # Web chat UI (served by Flask)
├── faqs.json           # FAQ dataset (15 Q&A pairs)
├── test_chatbot.py     # Unit tests
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## ⚙️ Tech Stack

| Component       | Technology                              |
|-----------------|-----------------------------------------|
| Language        | Python 3.9+                             |
| NLP Library     | NLTK (tokenization, stopwords, lemmatizer) |
| Vectorization   | scikit-learn TF-IDF                    |
| Similarity      | Cosine Similarity                       |
| Web Backend     | Flask + Flask-CORS                     |
| Frontend        | Vanilla HTML/CSS/JavaScript            |

---

## 🚀 Setup & Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/faq-chatbot.git
cd faq-chatbot
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# Activate on Windows:
venv\Scripts\activate

# Activate on macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data

The required NLTK packages download automatically when the chatbot starts. If you want to download them manually:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('punkt_tab')
```

---

## ▶️ How to Run

### Option A — Command Line Chatbot (No Server Needed)

Run the chatbot directly in your terminal:

```bash
python chatbot.py
```

Example interaction:

```
============================================================
  🤖  FAQ Chatbot  |  Type 'quit' to exit
============================================================
Ask me anything about our products and services!

You: How long does delivery take?

Bot: Standard shipping takes 5-7 business days. Express shipping (2-3 business days)
     is available for an additional fee. International orders may take 10-15 business days.
     [Matched: "How long does shipping take?" | Score: 0.7832]
```

Type `quit` or `exit` to end the session.

---

### Option B — Web Chat UI (Full Stack)

**Step 1:** Start the Flask server:

```bash
python app.py
```

You should see:

```
✅ Loaded 15 FAQs successfully.
🚀 FAQ Chatbot server running at http://localhost:5000
```

**Step 2:** Open your browser and go to:

```
http://localhost:5000
```

The chat UI will load with a sidebar showing all FAQ suggestions.

---

## 🧪 Running Tests

```bash
python test_chatbot.py
```

The test suite covers:
- Text preprocessing (lowercase, punctuation removal, stop words, lemmatization)
- Exact and fuzzy question matching
- Score range validation
- Edge cases (empty input, gibberish, very long input, all-stopword input)

Expected output:

```
🧪 Running FAQ Chatbot Tests...

test_case_insensitive ... ok
test_exact_match_return_policy ... ok
test_no_match_gibberish ... ok
test_preprocess_lowercase ... ok
...
----------------------------------------------------------------------
Ran 14 tests in 1.2s

OK
```

---

## 🔌 API Endpoints

| Method | Endpoint      | Description                            |
|--------|---------------|----------------------------------------|
| GET    | `/`           | Serves the chat UI (index.html)        |
| POST   | `/api/chat`   | Match a user question to an FAQ        |
| GET    | `/api/faqs`   | Return all FAQ questions               |
| GET    | `/api/health` | Health check + count of loaded FAQs   |

### POST `/api/chat`

**Request body:**
```json
{
  "message": "How do I track my order?"
}
```

**Response:**
```json
{
  "answer": "Once your order ships, you'll receive a confirmation email...",
  "matched_question": "How can I track my order?",
  "score": 0.7421,
  "matched": true
}
```

---

## 🧠 How the NLP Pipeline Works

```
User Input
    │
    ▼
┌─────────────────────────────┐
│  1. Lowercase               │
│  2. Remove punctuation      │  ← regex + string.punctuation
│  3. Tokenize                │  ← nltk.word_tokenize()
│  4. Remove stop words       │  ← nltk.corpus.stopwords
│  5. Lemmatize               │  ← nltk.stem.WordNetLemmatizer
└─────────────────────────────┘
    │
    ▼
TF-IDF Vectorization  ← sklearn TfidfVectorizer
    │
    ▼
Cosine Similarity  ← compared against all FAQ vectors
    │
    ▼
Best Match (if score ≥ threshold)
    │
    ▼
Return Answer
```

- **TF-IDF** (Term Frequency–Inverse Document Frequency) converts text to numerical vectors, giving higher weight to rare but meaningful words.
- **Cosine Similarity** measures the angle between two vectors — a score of 1 means identical, 0 means completely unrelated.
- **Threshold = 0.15** — if the best match scores below this, the bot says it doesn't know the answer.

---

## 📊 FAQ Dataset

The `faqs.json` file contains 15 FAQs covering:

- Return & exchange policy
- Shipping time & tracking
- Free shipping threshold
- Order cancellation & modification
- Payment methods accepted
- Data privacy & security
- Password reset
- Loyalty/rewards program
- Customer support contact
- Eco-friendly products
- Gift wrapping
- Warranty policy

You can easily extend the dataset by adding more objects to `faqs.json`:

```json
{
  "id": 16,
  "question": "Do you ship internationally?",
  "answer": "Yes, we ship to over 50 countries worldwide..."
}
```

---

## 🗂️ Sample Questions to Try

```
What is your return policy?
How long does shipping take?
I forgot my password
Do you have free shipping?
Which credit cards do you accept?
Is my data safe?
How do I cancel my order?
Do you have a rewards program?
How do I contact support?
Can I exchange a product?
```

---

## 📌 Future Improvements

- [ ] Add intent classification using ML (e.g., Naive Bayes, SVM)
- [ ] Integrate spaCy for better named entity recognition
- [ ] Support multi-turn conversations with context memory
- [ ] Add a database backend (SQLite/PostgreSQL) for dynamic FAQ management
- [ ] Deploy to a cloud platform (Heroku, Render, or AWS)
- [ ] Add admin panel to manage FAQs through the UI

---

## 👤 Author

**Your Name**  
Internship Project — NLP Task 2  
[GitHub](https://github.com/YOUR_USERNAME) | [LinkedIn](https://linkedin.com/in/YOUR_PROFILE)

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
