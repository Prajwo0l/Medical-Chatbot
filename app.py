import os

from flask import Flask, jsonify, render_template, request, session

from src.pipeline import NO_ANSWER, RAGPipeline
from src.safety import DISCLAIMER, EMERGENCY_NOTICE, needs_emergency_notice

app = Flask(__name__)
# Set SECRET_KEY in the environment so sessions survive restarts and work across workers.
app.secret_key = os.getenv("SECRET_KEY") or os.urandom(24)

pipeline = RAGPipeline()


@app.route("/")
def index():
    session.clear()
    return render_template("chat.html")


@app.route("/health")
def health():
    return jsonify(status="ok", model=pipeline.llm.model_name, chunks=len(pipeline.children))


@app.route("/get", methods=["POST"])
def chat():
    msg = (request.form.get("msg") or "").strip()
    if not msg:
        return "Please type a question."
    if len(msg) > 1000:
        return "That question is too long. Please keep it under 1000 characters."

    history = session.get("chat_history", [])
    try:
        result = pipeline.answer(msg, history)
    except Exception:
        app.logger.exception("pipeline failure")
        return "Sorry, something went wrong on our side. Please try again in a moment."

    answer = result["answer"]
    if result["citations"]:
        answer += "\n\n📄 Source: " + ", ".join(f"{src} (PDF page {page})" for src, page in result["citations"])
    if answer.strip() != NO_ANSWER:
        answer += f"\n\n{DISCLAIMER}"
    if needs_emergency_notice(msg):
        answer = f"⚠️ {EMERGENCY_NOTICE}\n\n{answer}"

    history += [{"role": "human", "content": msg}, {"role": "ai", "content": result["answer"]}]
    session["chat_history"] = history[-10:]
    app.logger.info("q=%r top_score=%.2f abstained=%s", msg, result["top_score"], result["abstained"])
    return answer


if __name__ == "__main__":
    # debug stays off unless FLASK_DEBUG=1; Werkzeug's debugger must never run on a public host.
    app.run(host="0.0.0.0", port=8080, debug=os.getenv("FLASK_DEBUG") == "1")
