"""
test_chatbot.py - Unit tests for the FAQ Chatbot NLP engine.
Run with: python test_chatbot.py
"""

import unittest
from chatbot import FAQChatbot


class TestFAQChatbot(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Initialize chatbot once for all tests."""
        cls.bot = FAQChatbot(faq_file='faqs.json')

    # ── Preprocessing Tests ──

    def test_preprocess_lowercase(self):
        result = self.bot.preprocess("HOW CAN I TRACK MY ORDER?")
        self.assertEqual(result, result.lower())

    def test_preprocess_removes_punctuation(self):
        result = self.bot.preprocess("Hello! How are you???")
        self.assertNotIn('!', result)
        self.assertNotIn('?', result)

    def test_preprocess_removes_stopwords(self):
        result = self.bot.preprocess("how can I reset my password")
        # Common stop words should be removed
        words = result.split()
        self.assertNotIn('how', words)
        self.assertNotIn('can', words)
        self.assertNotIn('my', words)

    def test_preprocess_empty_string(self):
        result = self.bot.preprocess("")
        self.assertEqual(result.strip(), "")

    # ── Matching Tests ──

    def test_exact_match_return_policy(self):
        result = self.bot.find_best_match("What is your return policy?")
        self.assertTrue(result['matched'])
        self.assertIn('30-day', result['answer'])

    def test_similar_question_shipping(self):
        result = self.bot.find_best_match("How many days does delivery take?")
        self.assertTrue(result['matched'])
        self.assertIn('shipping', result['answer'].lower())

    def test_similar_question_tracking(self):
        result = self.bot.find_best_match("track my package")
        self.assertTrue(result['matched'])
        self.assertIn('tracking', result['answer'].lower())

    def test_similar_question_password(self):
        result = self.bot.find_best_match("I forgot my password")
        self.assertTrue(result['matched'])
        self.assertIn('reset', result['answer'].lower())

    def test_similar_question_payment(self):
        result = self.bot.find_best_match("what payment methods do you accept?")
        self.assertTrue(result['matched'])
        self.assertIn('Visa', result['answer'])

    def test_no_match_gibberish(self):
        result = self.bot.find_best_match("zxqwerty asdfghjkl")
        self.assertFalse(result['matched'])

    def test_score_range(self):
        result = self.bot.find_best_match("return policy")
        self.assertGreaterEqual(result['score'], 0.0)
        self.assertLessEqual(result['score'], 1.0)

    def test_result_has_all_keys(self):
        result = self.bot.find_best_match("shipping time")
        self.assertIn('matched', result)
        self.assertIn('answer', result)
        self.assertIn('score', result)

    def test_get_all_faqs(self):
        faqs = self.bot.get_all_faqs()
        self.assertIsInstance(faqs, list)
        self.assertGreater(len(faqs), 0)
        self.assertEqual(len(faqs[0]), 2)  # (id, question) tuples

    # ── Edge Cases ──

    def test_all_stopwords_input(self):
        result = self.bot.find_best_match("the and is a of")
        # Should not crash
        self.assertIn('answer', result)

    def test_very_long_input(self):
        long_q = "I want to know about your return policy " * 10
        result = self.bot.find_best_match(long_q)
        self.assertIn('answer', result)

    def test_case_insensitive(self):
        r1 = self.bot.find_best_match("RETURN POLICY")
        r2 = self.bot.find_best_match("return policy")
        self.assertEqual(r1['matched'], r2['matched'])


if __name__ == '__main__':
    print("🧪 Running FAQ Chatbot Tests...\n")
    unittest.main(verbosity=2)
