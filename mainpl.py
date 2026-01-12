from flask import Flask, request, render_template_string
import torch
import torch.nn as nn
from transformers import AutoTokenizer, RobertaModel
from sentimentpl.models import SentimentPLModel

# ======================
# CONFIG
# ======================
MODEL_DIR = "polish_sentiment_model"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = Flask(__name__)
sentimentpl_model = SentimentPLModel(from_pretrained="latest")

# ======================
# MODEL DEFINITION
# MUSI BYĆ IDENTYCZNY JAK W TRENINGU
# ======================
class PolishSentimentModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = RobertaModel.from_pretrained(
            "allegro/herbert-klej-cased-v1"
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Linear(256, 2)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        return self.classifier(outputs.pooler_output)

# ======================
# LOAD MODEL & TOKENIZER
# ======================
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

model = PolishSentimentModel()
model.load_state_dict(
    torch.load(f"{MODEL_DIR}.pth", map_location=DEVICE)
)
model.to(DEVICE)
model.eval()

# ======================
# HTML TEMPLATE
# (analogiczny do wersji angielskiej)
# ======================
PAGE = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Polish Sentiment Predictor</title>
  <style>
    body { font-family: system-ui, Arial; max-width: 720px; margin: 40px auto; padding: 0 16px; }
    textarea { width: 100%; height: 160px; padding: 12px; font-size: 14px; }
    button { padding: 10px 14px; font-size: 14px; cursor: pointer; }
    .card { margin-top: 18px; padding: 14px; border: 1px solid #ddd; border-radius: 10px; }
    .muted { color: #666; font-size: 13px; }
  </style>
</head>
<body>
  <h1>🇵🇱 Polish Sentiment Predictor</h1>
  <p class="muted">Wklej opinię po polsku i sprawdź sentyment.</p>

  <form method="POST">
    <textarea name="review" placeholder="Wpisz lub wklej tekst...">{{ review_text }}</textarea>
    <div style="margin-top: 10px;">
      <button type="submit">Predict</button>
    </div>
  </form>

  {% if prediction is not none %}
<div class="card">
  <h3>Herbert (fine-tuned)</h3>
  <p><b>Prediction:</b> {{ prediction }}</p>
  <p><b>Positive probability:</b> {{ prob }}</p>
</div>

<div class="card">
  <h3>sentimentpl</h3>
  <p><b>Prediction:</b> {{ pl_label }}</p>
  <p><b>Score:</b> {{ pl_score }} (range -1 to 1)</p>
</div>
{% endif %}

</body>
</html>
"""

# ======================
# PREDICTION FUNCTION
# ======================
def predict_sentiment(text: str):
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
        padding=True
    )

    # 🔥 USUŃ token_type_ids JEŚLI ISTNIEJE
    encoded.pop("token_type_ids", None)

    encoded = {k: v.to(DEVICE) for k, v in encoded.items()}

    with torch.no_grad():
        logits = model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"]
        )
        probs = torch.softmax(logits, dim=1)

    positive_prob = probs[0, 1].item()
    label = "Positive" if positive_prob >= 0.5 else "Negative"

    return label, positive_prob

def predict_sentimentpl(text: str):
    """
    sentimentpl returns a float in range [-1, 1]
    """
    score = sentimentpl_model(text).item()

    if score > 0.1:
        label = "Positive"
    elif score < -0.1:
        label = "Negative"
    else:
        label = "Neutral"

    return label, score

# ======================
# ROUTE
# ======================
@app.route("/", methods=["GET", "POST"])
def index():
    review_text = ""
    prediction = None
    prob_str = None

    pl_label = None
    pl_score = None

    if request.method == "POST":
        review_text = request.form.get("review", "").strip()
        if review_text:
            prediction, p = predict_sentiment(review_text)
            prob_str = f"{p:.3f}"

            pl_label, pl_score = predict_sentimentpl(review_text)

    return render_template_string(
        PAGE,
        review_text=review_text,
        prediction=prediction,
        prob=prob_str,
        pl_label=pl_label,
        pl_score=f"{pl_score:.3f}" if pl_score is not None else None
    )

# ======================
# MAIN
# ======================
if __name__ == "__main__":
    # Visit: http://127.0.0.1:5000
    app.run(host="127.0.0.1", port=5000, debug=True)
