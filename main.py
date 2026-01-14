import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pandas as pd
import tensorflow as tf
from flask import Flask, request, render_template_string

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
CSV_PATH = os.path.join(MODELS_DIR, "benchmark_results.csv")

loaded_models = {}

if os.path.exists(MODELS_DIR):
    files = os.listdir(MODELS_DIR)
    for filename in files:
        if filename.endswith(".keras"):
            model_name = filename.replace(".keras", "")
            path = os.path.join(MODELS_DIR, filename)
            try:
                loaded_models[model_name] = tf.keras.models.load_model(path, compile=False)
            except Exception:
                pass

default_model = next(iter(loaded_models)) if loaded_models else None

benchmark_data = []
if os.path.exists(CSV_PATH):
    try:
        df = pd.read_csv(CSV_PATH)
        df = df.sort_values(by="Accuracy", ascending=False)
        df["Accuracy"] = (df["Accuracy"] * 100).round(2).astype(str) + "%"
        benchmark_data = df.to_dict(orient="records")
    except Exception:
        pass

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Sentiment Analysis // Dev Mode</title>
  <style>
    body { background-color: #0d1117; color: #c9d1d9; font-family: 'Consolas', 'Monaco', 'Courier New', monospace; margin: 0; padding: 20px; line-height: 1.6; }
    .container { max-width: 760px; margin: 40px auto; }
    h1 { color: #58a6ff; font-size: 24px; border-bottom: 1px solid #30363d; padding-bottom: 10px; margin-bottom: 30px; }
    h2 { font-size: 18px; color: #8b949e; margin-top: 40px; border-bottom: 1px dashed #30363d; padding-bottom: 5px; }
    
    label { display: block; margin-bottom: 8px; color: #8b949e; font-size: 14px; }
    select, textarea { width: 100%; background-color: #010409; border: 1px solid #30363d; color: #c9d1d9; padding: 12px; font-family: inherit; font-size: 14px; border-radius: 6px; box-sizing: border-box; outline: none; }
    select:focus, textarea:focus { border-color: #58a6ff; }
    select { margin-bottom: 20px; }
    textarea { height: 120px; resize: vertical; margin-bottom: 20px; }
    
    button { width: 100%; background-color: #238636; color: #ffffff; border: 1px solid rgba(240,246,252,0.1); padding: 12px; font-family: inherit; font-weight: bold; cursor: pointer; border-radius: 6px; transition: 0.2s; }
    button:hover { background-color: #2ea043; }

    .result-box { margin-top: 25px; padding: 20px; border: 1px solid #30363d; border-radius: 6px; background: #161b22; }
    .positive { border-left: 5px solid #238636; }
    .negative { border-left: 5px solid #da3633; }
    
    .res-header { font-size: 20px; font-weight: bold; margin: 0; }
    .positive .res-header { color: #3fb950; }
    .negative .res-header { color: #f85149; }
    
    .meta { font-size: 13px; color: #8b949e; margin-top: 8px; }

    table { width: 100%; border-collapse: collapse; margin-top: 15px; font-size: 14px; }
    th { text-align: left; color: #8b949e; border-bottom: 1px solid #30363d; padding: 8px; font-weight: normal; }
    td { padding: 8px; border-bottom: 1px solid #21262d; }
    tr:last-child td { border-bottom: none; }
    .badge { color: #58a6ff; font-size: 11px; margin-left: 8px; border: 1px solid #30363d; padding: 2px 6px; border-radius: 4px; }
    .rank { color: #8b949e; width: 40px; }
    
    .error { color: #f85149; border: 1px solid rgba(248,81,73,0.4); background: rgba(248,81,73,0.1); padding: 10px; border-radius: 6px; margin-bottom: 20px; text-align: center; }
  </style>
</head>
<body>

  <div class="container">
    <h1>> IMDB_SENTIMENT_ANALYZER_V1</h1>

    <form method="POST">
      <label>SELECT_MODEL:</label>
      <select name="model_choice">
        {% for name in model_names %}
          <option value="{{ name }}" {% if name == selected_model %}selected{% endif %}>{{ name }}</option>
        {% endfor %}
      </select>

      <label>INPUT_REVIEW_TEXT:</label>
      <textarea name="review" placeholder="...">{{ review_text }}</textarea>

      <button type="submit">RUN_PREDICTION</button>
    </form>

    {% if error %}
      <div class="error">{{ error }}</div>
    {% endif %}

    {% if prediction %}
      <div class="result-box {{ pred_class }}">
        <p class="res-header">PREDICTION: {{ prediction }}</p>
        <div class="meta">
          CONFIDENCE: {{ confidence }}<br>
          MODEL: {{ selected_model }}
        </div>
      </div>
    {% endif %}

    {% if benchmarks %}
    <h2>BENCHMARK_LEADERBOARD</h2>
    <table>
      <thead>
        <tr>
          <th class="rank">#</th>
          <th>ARCHITECTURE</th>
          <th>ACCURACY_TEST</th>
        </tr>
      </thead>
      <tbody>
        {% for row in benchmarks %}
        <tr>
          <td class="rank">{{ loop.index }}</td>
          <td>
            {{ row.Model }} 
            {% if row.Model == selected_model %}<span class="badge">ACTIVE</span>{% endif %}
          </td>
          <td>{{ row.Accuracy }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
    {% endif %}
  </div>

</body>
</html>
"""

def predict_sentiment(model, text: str):
    x = tf.constant([text])
    p = float(model(x).numpy().ravel()[0])
    
    if p >= 0.5:
        label = "POSITIVE"
        conf_score = p
    else:
        label = "NEGATIVE"
        conf_score = 1.0 - p
        
    return label, conf_score

@app.route("/", methods=["GET", "POST"])
def index():
    review_text = ""
    prediction = None
    confidence_str = None
    pred_class = ""
    error_msg = None
    
    selected_model_name = request.form.get("model_choice", default_model)

    if request.method == "POST":
        review_text = request.form.get("review", "")
        
        if not loaded_models:
            error_msg = "ERROR: NO MODELS FOUND."
        elif selected_model_name not in loaded_models:
            error_msg = f"ERROR: MODEL '{selected_model_name}' MISSING."
        elif not review_text.strip():
            error_msg = "ERROR: INPUT EMPTY."
        else:
            try:
                current_model = loaded_models[selected_model_name]
                label, conf = predict_sentiment(current_model, review_text)
                
                prediction = label
                confidence_str = f"{conf * 100:.2f}%"
                pred_class = label.lower()
            except Exception as e:
                error_msg = f"RUNTIME ERROR: {str(e)}"

    return render_template_string(
        PAGE,
        review_text=review_text,
        prediction=prediction,
        confidence=confidence_str,
        pred_class=pred_class,
        error=error_msg,
        model_names=list(loaded_models.keys()),
        selected_model=selected_model_name,
        benchmarks=benchmark_data
    )

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
