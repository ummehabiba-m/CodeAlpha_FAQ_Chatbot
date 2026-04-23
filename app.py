"""
Flask API server for FAQ Chatbot.
Exposes REST endpoints consumed by the chat UI (index.html).
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from chatbot import FAQChatbot
import os

app = Flask(__name__, static_folder='.')
CORS(app)

# Initialize the chatbot once at startup
bot = FAQChatbot(faq_file='faqs.json')


# ──────────────────────────────────────────
# Routes
# ──────────────────────────────────────────

@app.route('/')
def index():
    """Serve the chat UI."""
    return send_from_directory('.', 'index.html')


@app.route('/api/chat', methods=['POST'])
def chat():
    """
    POST /api/chat
    Body: { "message": "user question here" }
    Returns: { "answer": "...", "matched_question": "...", "score": 0.xx, "matched": true/false }
    """
    data = request.get_json()
    if not data or 'message' not in data:
        return jsonify({'error': 'Missing "message" field in request body'}), 400

    user_message = data['message'].strip()
    if not user_message:
        return jsonify({'error': 'Message cannot be empty'}), 400

    result = bot.find_best_match(user_message)

    return jsonify({
        'answer': result['answer'],
        'matched_question': result.get('question'),
        'score': result['score'],
        'matched': result['matched']
    })


@app.route('/api/faqs', methods=['GET'])
def get_faqs():
    """
    GET /api/faqs
    Returns a list of all FAQ questions (for the suggestion panel).
    """
    faqs = bot.get_all_faqs()
    return jsonify([{'id': faq[0], 'question': faq[1]} for faq in faqs])


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({'status': 'ok', 'faqs_loaded': len(bot.faqs)})


# ──────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"\n🚀 FAQ Chatbot server running at http://localhost:{port}")
    print("   Press Ctrl+C to stop.\n")
    app.run(debug=True, host='0.0.0.0', port=port)
