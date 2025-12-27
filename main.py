from flask import Flask, request, render_template_string
import tensorflow as tf

MODEL_PATH = "imdb_tf_sentiment.keras"  # <- set to your model path

app = Flask(__name__)

# Load once at startup
model = tf.keras.models.load_model(MODEL_PATH)

PAGE = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Sentiment Predictor</title>
  <style>
    body { font-family: system-ui, Arial; max-width: 720px; margin: 40px auto; padding: 0 16px; }
    textarea { width: 100%; height: 160px; padding: 12px; font-size: 14px; }
    button { padding: 10px 14px; font-size: 14px; cursor: pointer; }
    .card { margin-top: 18px; padding: 14px; border: 1px solid #ddd; border-radius: 10px; }
    .muted { color: #666; font-size: 13px; }
  </style>
</head>
<body>
  <h1>🎬 IMDB Sentiment Predictor</h1>
  <p class="muted">Paste a review, click Predict, and see the result.</p>

  <form method="POST">
    <textarea name="review" placeholder="Type or paste a review...">{{ review_text }}</textarea>
    <div style="margin-top: 10px;">
      <button type="submit">Predict</button>
    </div>
  </form>

  {% if prediction is not none %}
  <div class="card">
    <h3>Result</h3>
    <p><b>Prediction:</b> {{ prediction }}</p>
    <p><b>Positive probability:</b> {{ prob }}</p>
  </div>
  {% endif %}
</body>
</html>
"""

def predict_sentiment(text: str):
    """
    Returns (label, positive_probability_float)
    Assumes model outputs sigmoid probability for "positive".
    """
    x = tf.constant([text])  # important: Saved with TextVectorization layer -> expects strings
    p = float(model(x).numpy().ravel()[0])  # sigmoid output
    label = "Positive" if p >= 0.5 else "Negative"
    return label, p

@app.route("/", methods=["GET", "POST"])
def index():
    review_text = ""
    prediction = None
    prob_str = None

    if request.method == "POST":
        review_text = request.form.get("review", "")
        if review_text.strip():
            prediction, p = predict_sentiment(review_text)
            prob_str = f"{p:.3f}"
        else:
            prediction = "Please enter a review."
            prob_str = ""

    return render_template_string(
        PAGE,
        review_text=review_text,
        prediction=prediction if prediction not in (None, "") else None,
        prob=prob_str
    )

if __name__ == "__main__":
    # Visit: http://127.0.0.1:5000
    app.run(host="127.0.0.1", port=5000, debug=True)
