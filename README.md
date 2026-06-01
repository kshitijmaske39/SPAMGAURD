# SpamGuard AI — Spam Email Classifier

A professional internship-grade spam email classifier built with:
- **Naive Bayes** (Multinomial, with Laplace smoothing)
- **Support Vector Machine** (Linear SVM via gradient descent)
- **Flask** web server
- Clean, modern UI (no external dependencies beyond Flask)

---

## Setup & Run (VS Code)

### 1. Install Python dependencies
Open a terminal in VS Code (`Ctrl + `` ` ``) and run:

```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
python app.py
```

### 3. Open in browser
Visit: **http://127.0.0.1:5000**

---

## Project Structure

```
spamguard/
├── app.py              # Flask routes
├── classifier.py       # Naive Bayes + SVM implementation
├── requirements.txt    # Dependencies
├── templates/
│   └── index.html      # Main UI template
└── static/
    ├── css/
    │   └── style.css   # All styles
    └── js/
        └── main.js     # Frontend logic
```

---

## How It Works

### Naive Bayes Classifier
- Tokenizes email text into words
- Builds word frequency tables for spam and ham
- At prediction time, calculates:  
  `P(spam | words) ∝ P(spam) × ∏ P(word | spam)`
- Uses **Laplace smoothing** to handle unseen words
- Log-space computation to avoid underflow

### SVM Classifier
- Builds a vocabulary from training data
- Vectorizes emails as bag-of-words feature vectors
- Trains a **linear SVM** using hinge loss + gradient descent:  
  `Loss = max(0, 1 - y × (w·x + b)) + λ||w||²`
- Sigmoid function converts raw score to probability

### Feature Extraction
Detects hand-crafted signals:
- Urgency language (urgent, immediately, act now)
- Monetary terms ($, free money, win cash)
- Excessive capitalization (>15% caps ratio)
- Prize/winner vocabulary
- Click-bait patterns
- Professional greeting presence
- Business context keywords

---

## Keyboard Shortcut
- `Ctrl + Enter` — Analyze email quickly

---

## Notes for Presentation
- The classifiers are trained **in-memory** at startup on 40 labeled emails
- In production, you'd use a larger dataset (e.g. SpamAssassin, Enron corpus)
- scikit-learn was intentionally avoided to show the core math from scratch
