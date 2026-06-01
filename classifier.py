import re
import math
from collections import defaultdict

# ─── Training Data ──────────────────────────────────────────────────────────
SPAM_EMAILS = [
    "Congratulations! You have won $1,000,000 prize. Click here to claim NOW!",
    "FREE MONEY! Limited time offer. Act immediately! You are selected winner!",
    "Your account will be suspended! Verify now or lose access forever. Urgent!",
    "Buy cheap Viagra online! No prescription needed. Discount pills available!",
    "Make $5000 per day working from home! Secret method revealed! Click here!",
    "You are pre-approved for a $50,000 loan! No credit check required! Apply now!",
    "WINNER ANNOUNCEMENT: Lottery result! Claim your reward before it expires!",
    "Dear friend, I am a Nigerian prince. Please help transfer $10 million. Urgent!",
    "Hot singles in your area! Click to meet them now! Free membership today!",
    "Lose 30 pounds in 30 days! Miracle weight loss pill doctors don't want you to know!",
    "Your PayPal account has been compromised! Click the link below immediately!",
    "Investment opportunity of a lifetime! 500% returns guaranteed! Limited spots!",
    "Free iPhone 15 Pro! You are our lucky visitor today! Claim your prize!",
    "URGENT: Your subscription is expiring! Renew now to avoid service interruption!",
    "Earn $500 daily with this secret trading bot! No experience required! Join free!",
    "Cheap medications online! No prescription needed! Worldwide shipping available!",
    "You've been selected for exclusive cash prize! Verify your details to claim!",
    "Multi-level marketing opportunity! Join our team and earn unlimited income!",
    "Your computer has a virus! Call this number immediately to fix it for free!",
    "Congratulations winner! Your email was randomly selected from millions globally!"
]

HAM_EMAILS = [
    "Hi Sarah, can we reschedule the meeting to 3pm tomorrow? Let me know if that works.",
    "Please find attached the Q3 financial report for your review. Best regards, Alex.",
    "The project deadline has been moved to next Friday. Please update your tasks accordingly.",
    "Thanks for the feedback on my presentation. I will revise the slides by end of day.",
    "Just a reminder that the team lunch is tomorrow at noon in the main conference room.",
    "I reviewed your pull request and left a few comments. Overall looks great, nice work!",
    "Could you please send me the latest version of the design mockups? Thank you.",
    "The server maintenance is scheduled for Saturday 2am to 4am. Plan accordingly.",
    "Looking forward to our weekly sync tomorrow. I have added the agenda to the invite.",
    "Great work on the client presentation today! The feedback was very positive overall.",
    "I wanted to follow up on the proposal we discussed last week. Any updates on that?",
    "The new onboarding documents are ready for review. Please check the shared drive.",
    "Can you help me understand the deployment process? I am new to the DevOps workflow.",
    "Happy to connect next week. My availability is Monday afternoon or Wednesday morning.",
    "The bug has been fixed and deployed to production. Please verify on your end.",
    "Thank you for attending the workshop. The materials are now available in the portal.",
    "Your order has been shipped and is expected to arrive in 3 to 5 business days.",
    "I appreciate your patience. We are working on resolving the issue as quickly as possible.",
    "The quarterly review is scheduled for the 15th. Please prepare your team reports.",
    "Welcome to the team! Your login credentials have been sent to your registered email."
]

# ─── Feature Keywords ────────────────────────────────────────────────────────
SPAM_KEYWORDS = [
    'free', 'win', 'winner', 'won', 'prize', 'claim', 'urgent', 'immediately',
    'limited', 'offer', 'guaranteed', 'money', 'cash', 'dollar', '$', 'profit',
    'click', 'buy', 'cheap', 'discount', 'congratulations', 'selected', 'lucky',
    'million', 'thousand', 'earn', 'income', 'investment', 'opportunity',
    'verify', 'suspended', 'account', 'expires', 'act', 'now', 'exclusive',
    'secret', 'revealed', 'doctors', 'pills', 'medication', 'weight', 'lose',
    'hot', 'singles', 'miracle', 'guaranteed', 'worldwide', 'approved'
]

SAFE_KEYWORDS = [
    'meeting', 'team', 'project', 'attached', 'report', 'review', 'please',
    'thanks', 'schedule', 'deadline', 'update', 'regards', 'sincerely',
    'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'agenda',
    'presentation', 'feedback', 'question', 'colleague', 'manager', 'client',
    'document', 'file', 'share', 'portal', 'login', 'welcome', 'available'
]


class NaiveBayesClassifier:
    """Simple Multinomial Naive Bayes for spam detection."""

    def __init__(self):
        self.spam_word_counts = defaultdict(int)
        self.ham_word_counts = defaultdict(int)
        self.spam_total = 0
        self.ham_total = 0
        self.vocab = set()
        self.spam_docs = 0
        self.ham_docs = 0

    def tokenize(self, text):
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        return [w for w in text.split() if len(w) > 2]

    def train(self, emails, label):
        for email in emails:
            tokens = self.tokenize(email)
            if label == 'spam':
                self.spam_docs += 1
                for t in tokens:
                    self.spam_word_counts[t] += 1
                    self.spam_total += 1
                    self.vocab.add(t)
            else:
                self.ham_docs += 1
                for t in tokens:
                    self.ham_word_counts[t] += 1
                    self.ham_total += 1
                    self.vocab.add(t)

    def predict(self, text):
        tokens = self.tokenize(text)
        vocab_size = len(self.vocab)
        total_docs = self.spam_docs + self.ham_docs

        log_spam = math.log(self.spam_docs / total_docs)
        log_ham = math.log(self.ham_docs / total_docs)

        for token in tokens:
            # Laplace smoothing
            spam_prob = (self.spam_word_counts[token] + 1) / (self.spam_total + vocab_size)
            ham_prob = (self.ham_word_counts[token] + 1) / (self.ham_total + vocab_size)
            log_spam += math.log(spam_prob)
            log_ham += math.log(ham_prob)

        # Convert log probs to probability
        diff = log_spam - log_ham
        spam_prob = 1 / (1 + math.exp(-diff))
        return spam_prob


class SVMClassifier:
    """Lightweight linear SVM using gradient descent (no scikit-learn needed)."""

    def __init__(self):
        self.weights = {}
        self.bias = 0.0
        self.vocab = []
        self._trained = False

    def tokenize(self, text):
        text = text.lower()
        text = re.sub(r'[^a-z0-9\s]', ' ', text)
        return set(w for w in text.split() if len(w) > 2)

    def build_vocab(self, all_emails):
        word_set = set()
        for email in all_emails:
            word_set.update(self.tokenize(email))
        self.vocab = list(word_set)
        self.weights = {w: 0.0 for w in self.vocab}

    def vectorize(self, text):
        tokens = self.tokenize(text)
        return {w: (1.0 if w in tokens else 0.0) for w in self.vocab}

    def train(self, spam_emails, ham_emails, epochs=30, lr=0.01, C=1.0):
        all_emails = spam_emails + ham_emails
        self.build_vocab(all_emails)

        dataset = [(e, 1) for e in spam_emails] + [(e, -1) for e in ham_emails]

        for _ in range(epochs):
            for email, label in dataset:
                x = self.vectorize(email)
                score = sum(self.weights.get(w, 0) * v for w, v in x.items()) + self.bias
                margin = label * score

                if margin < 1:
                    for w, v in x.items():
                        self.weights[w] = self.weights.get(w, 0) * (1 - lr) + lr * C * label * v
                    self.bias += lr * C * label
                else:
                    for w in self.weights:
                        self.weights[w] *= (1 - lr)

        self._trained = True

    def predict(self, text):
        x = self.vectorize(text)
        score = sum(self.weights.get(w, 0) * v for w, v in x.items()) + self.bias
        # Sigmoid to get probability
        prob = 1 / (1 + math.exp(-score))
        return prob


# ─── Main Classifier ─────────────────────────────────────────────────────────
class SpamClassifier:
    def __init__(self):
        print("🔧 Training Naive Bayes classifier...")
        self.nb = NaiveBayesClassifier()
        self.nb.train(SPAM_EMAILS, 'spam')
        self.nb.train(HAM_EMAILS, 'ham')

        print("🔧 Training SVM classifier...")
        self.svm = SVMClassifier()
        self.svm.train(SPAM_EMAILS, HAM_EMAILS)

        self._history = []
        print("✅ Both classifiers ready!\n")

    def extract_features(self, text):
        text_lower = text.lower()
        features = []

        checks = [
            ("Urgent language", any(w in text_lower for w in ['urgent', 'immediately', 'act now', 'limited time', 'expires']), 'spam', 0.85),
            ("Monetary terms", bool(re.search(r'\$[\d,]+|free money|earn \$|win \$|cash prize', text_lower)), 'spam', 0.90),
            ("CAPS overuse", sum(1 for c in text if c.isupper()) / max(len(text), 1) > 0.15, 'spam', 0.75),
            ("Prize/winner words", any(w in text_lower for w in ['winner', 'won', 'prize', 'congratulations', 'selected', 'lucky']), 'spam', 0.88),
            ("Click bait links", any(w in text_lower for w in ['click here', 'click now', 'click the link', 'click below']), 'spam', 0.82),
            ("Professional greeting", bool(re.search(r'dear\s+\w+|hi\s+\w+|hello\s+\w+|thanks|regards|sincerely', text_lower)), 'safe', 0.70),
            ("Business context", any(w in text_lower for w in ['meeting', 'project', 'schedule', 'team', 'deadline', 'report']), 'safe', 0.80),
            ("No excessive punctuation", text.count('!') <= 2 and text.count('?') <= 3, 'safe', 0.65),
        ]

        for name, triggered, type_, weight in checks:
            if triggered:
                features.append({'name': name, 'weight': weight, 'type': type_})

        return features[:6]

    def get_spam_tokens(self, text):
        text_lower = text.lower()
        tokens = re.findall(r'\b\w+\b', text_lower)
        spam_hits = [t for t in tokens if t in SPAM_KEYWORDS]
        safe_hits = [t for t in tokens if t in SAFE_KEYWORDS]
        return list(set(spam_hits))[:6], list(set(safe_hits))[:4]

    def classify(self, text, algorithm='nb'):
        if algorithm == 'svm':
            prob = self.svm.predict(text)
            algo_name = "Support Vector Machine (SVM)"
        else:
            prob = self.nb.predict(text)
            algo_name = "Naive Bayes"

        verdict = 'spam' if prob >= 0.5 else 'safe'
        confidence = int(prob * 100) if verdict == 'spam' else int((1 - prob) * 100)
        confidence = min(max(confidence, 51), 99)

        features = self.extract_features(text)
        spam_tokens, safe_tokens = self.get_spam_tokens(text)

        if verdict == 'spam':
            reasoning = (
                f"The {algo_name} classifier detected a high spam probability ({confidence}%). "
                f"Key indicators include {'urgency markers, ' if any(f['name'] == 'Urgent language' for f in features) else ''}"
                f"{'monetary terms, ' if any(f['name'] == 'Monetary terms' for f in features) else ''}"
                f"and characteristic spam vocabulary patterns in the feature space."
            )
        else:
            reasoning = (
                f"The {algo_name} classifier identified this as legitimate email ({confidence}% confidence). "
                f"The token distribution and feature vectors closely match professional communication patterns "
                f"with no significant spam signal clusters detected in the high-dimensional feature space."
            )

        result = {
            'verdict': verdict,
            'confidence': confidence,
            'algorithm': algo_name,
            'reasoning': reasoning.strip(),
            'features': features,
            'spam_tokens': spam_tokens,
            'safe_tokens': safe_tokens,
            'raw_score': round(prob, 4)
        }

        self._history.append({'verdict': verdict, 'confidence': confidence, 'preview': text[:60]})
        return result

    def get_stats(self):
        total = len(self._history)
        spam_count = sum(1 for h in self._history if h['verdict'] == 'spam')
        return {
            'total': total,
            'spam': spam_count,
            'safe': total - spam_count
        }
