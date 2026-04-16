from flask import Flask, render_template_string, request, jsonify
import numpy as np, re, math, os, joblib, warnings
warnings.filterwarnings("ignore")
from collections import Counter

# Base path (works on Render)
BASE = os.path.dirname(os.path.abspath(__file__))

# ── LOAD MODELS ─────────────────────────────────────────────
print("="*50)
print("Loading HIRS models...")
print("="*50)

hirs_model  = joblib.load(os.path.join(BASE, "hirs_final_model.pkl"))
hirs_scaler = joblib.load(os.path.join(BASE, "hirs_final_scaler.pkl"))
sty_model   = joblib.load(os.path.join(BASE, "hirs_sty_lr.pkl"))
sty_scaler  = joblib.load(os.path.join(BASE, "hirs_sty_scaler.pkl"))
ais_model   = joblib.load(os.path.join(BASE, "hirs_ais_lr.pkl"))
ais_scaler  = joblib.load(os.path.join(BASE, "hirs_ais_scaler.pkl"))

print("Models loaded successfully ✅")

# ── SAFE NLTK SETUP ─────────────────────────────────────────
import nltk
try:
    nltk.data.find('tokenizers/punkt')
except:
    nltk.download('punkt')

# ── SAFE SBERT LOAD ─────────────────────────────────────────
print("Loading SBERT...")
try:
    from sentence_transformers import SentenceTransformer
    SBERT = SentenceTransformer("all-MiniLM-L6-v2")
    print("SBERT loaded ✅")
except Exception as e:
    print("SBERT failed ❌, using fallback:", e)
    SBERT = None

# ── CONSTANTS ───────────────────────────────────────────────
CLASS_NAMES = ["ChatGPT", "AI-Polished", "Human-Fusion", "Human"]

# ── HELPERS ─────────────────────────────────────────────────
def clean_text(t):
    return re.sub(r"[^\w\s]", " ", re.sub(r"\s+", " ", t.strip()).lower()).strip()

# ── FEATURE FUNCTIONS (SIMPLIFIED SAFE) ─────────────────────
def get_L(text):
    words = text.split()
    if len(words) < 5:
        return 0.1
    unique = len(set(words))
    return min(unique / len(words), 1.0)

def get_S(text):
    if SBERT is None:
        return 0.3  # fallback

    try:
        sents = nltk.sent_tokenize(text)
        if len(sents) < 2:
            return 0.3

        embs = SBERT.encode(sents)
        sims = []

        for i in range(len(embs)-1):
            sims.append(np.dot(embs[i], embs[i+1]))

        return float(np.clip(np.var(sims)*10, 0, 1))
    except:
        return 0.3

def get_C(text):
    words = text.split()
    if not words:
        return 0.0
    avg_len = np.mean([len(w) for w in words])
    return min(avg_len/10, 1.0)

def get_A(text):
    words = text.split()
    if len(words) < 2:
        return 0.0
    rep = len(words) - len(set(words))
    return min(rep / len(words), 1.0)

# ── MAIN PREDICTION ─────────────────────────────────────────
def predict(text):
    clean = clean_text(text)

    L = get_L(clean)
    S = get_S(text)
    C = get_C(clean)
    A = get_A(clean)

    X = hirs_scaler.transform([[L, S, C, A]])
    probs = hirs_model.predict_proba(X)[0]

    pred_idx = np.argmax(probs)
    pred_name = CLASS_NAMES[pred_idx]

    return {
        "L": round(L,4),
        "S": round(S,4),
        "C": round(C,4),
        "A": round(A,4),
        "HIRS": round(float(probs[3]),4),
        "pred_name": pred_name,
        "probs": {
            CLASS_NAMES[i]: round(float(probs[i]),4)
            for i in range(len(CLASS_NAMES))
        }
    }

# ── FLASK APP ───────────────────────────────────────────────
app = Flask(__name__)

@app.route("/")
def index():
    return "<h2>HIRS App Running ✅</h2>"

@app.route("/predict", methods=["POST"])
def predict_route():
    try:
        data = request.get_json()
        text = data.get("text","")

        if len(text) < 20:
            return jsonify({"error":"Text too short"})

        return jsonify(predict(text))

    except Exception as e:
        return jsonify({"error":str(e)})

# ── RUN ─────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)