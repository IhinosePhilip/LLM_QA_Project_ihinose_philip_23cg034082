from dotenv import load_dotenv
load_dotenv()   # must run BEFORE reading env
import os
print(os.getenv("HUGGINGFACE_API_KEY"))


from flask import Flask, render_template, request, jsonify
import os, re, requests, json

app = Flask(__name__)
api_key = os.getenv("HUGGINGFACE_API_KEY")
print(api_key)


HUGGINGFACE_API = "https://api-inference.huggingface.co/models/"

def preprocess(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^\w\s\?()]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text

def build_prompt(processed_question: str) -> str:
    return (
        "You are a helpful assistant. Answer the user's question concisely and clearly.\n\n"
        f"QUESTION: {processed_question}\n\n"
        "Provide a short, direct answer. If additional context would help, include a brief example.\n"
    )

def call_huggingface(model: str, api_key: str, prompt: str, timeout=30):
    url = HUGGINGFACE_API + model
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"inputs": prompt}
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    if isinstance(data, list) and data and isinstance(data[0], dict) and "generated_text" in data[0]:
        return data[0]["generated_text"]
    if isinstance(data, dict) and "generated_text" in data:
        return data["generated_text"]
    return json.dumps(data, indent=2)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    body = request.get_json() or {}
    question = body.get("question", "").strip()
    model = body.get("model", "gpt2")
    if not question:
        return jsonify({"error": "No question provided"}), 400

    processed = preprocess(question)
    prompt = build_prompt(processed)
    hf_key = os.getenv("HUGGINGFACE_API_KEY", "").strip()

    if not hf_key:
        # safe fallback
        return jsonify({
            "processed_question": processed,
            "answer": "(Dummy response) No server HUGGINGFACE_API_KEY found. Set it as an environment variable for real calls."
        })

    try:
        answer = call_huggingface(model, hf_key, prompt)
        return jsonify({
            "processed_question": processed,
            "answer": answer
        })
    except Exception as e:
        return jsonify({
            "processed_question": processed,
            "error": str(e),
            "answer": "(Error contacting LLM) see error field."
        }), 500

if __name__ == "__main__":
    # don't use debug=True on production
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)))
