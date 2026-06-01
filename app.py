from flask import Flask, render_template, request, jsonify
from classifier import SpamClassifier

app = Flask(__name__)
classifier = SpamClassifier()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    email_text = data.get('text', '').strip()
    algorithm = data.get('algorithm', 'nb')

    if not email_text:
        return jsonify({'error': 'No email text provided'}), 400

    result = classifier.classify(email_text, algorithm)
    return jsonify(result)

@app.route('/stats', methods=['GET'])
def stats():
    return jsonify(classifier.get_stats())

if __name__ == '__main__':
    print("\n🛡️  SpamGuard AI is running!")
    print("   Open http://127.0.0.1:5000 in your browser\n")
    app.run(debug=True)
