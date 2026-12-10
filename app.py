import logging
import os
from collections import OrderedDict

from flask import Flask, jsonify, render_template, request, session

from src import guardrails as g
from src.pipeline import NO_ANSWER, RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
app = Flask(__name__)
# Set SECRET_KEY in the environment so sessions survive restarts and work across workers.
app.secret_key = os.getenv("SECRET_KEY") or os.urandom(24)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

pipeline = RAGPipeline()
limiter = g.RateLimiter(per_minute=int(os.getenv("RATE_PER_MINUTE", "10")),
                        per_day_total=int(os.getenv("DAILY_REQUEST_CAP", "500")))
cache: "OrderedDict[str, dict]" = OrderedDict()  # first-turn answers only; saves API money
CACHE_SIZE = 256


def answer_for(question, history):
    key = " ".join(question.lower().split())
    if not history and key in cache:
        cache.move_to_end(key)
        return cache[key]
    result = pipeline.answer(question, history)
    if not history:
        cache[key] = result
        while len(cache) > CACHE_SIZE:
            cache.popitem(last=False)
    return result


@app.route("/")
def index():
    session.clear()
    return render_template("chat.html")


@app.route("/health")
def health():
    return jsonify(status="ok", model=pipeline.llm.model_name, sources=pipeline.sources,
                   chunks=len(pipeline.children))


@app.route("/get", methods=["POST"])
def chat():
    msg = (request.form.get("msg") or "").strip()
    if not msg:
        return "Please type a question."
    if len(msg) > g.MAX_CHARS:
        return f"That question is too long. Please keep it under {g.MAX_CHARS} characters."
    action, reply, question = g.screen(msg)  # rules: free, never rate limited
    if action == "answer":
        if not limiter.allow(request.remote_addr or "unknown"):
            return "Too many questions right now. Please wait a minute and try again.", 429
        action, reply, question = g.screen(msg, llm=pipeline.llm)  # rate limited: it costs money
    if action != "answer":
        app.logger.warning("guardrail=%s", action)
        return reply

    msg = question  # injection sentences removed, contact details redacted
    history = session.get("chat_history", [])
    try:
        result = answer_for(msg, history)
    except Exception:
        app.logger.exception("pipeline failure")
        return "Sorry, something went wrong on our side. Please try again in a moment."

    answer = result["answer"]
    if result["citations"]:
        answer += "\n\n📄 Sources:\n" + "\n".join(result["citations"])
    if answer.strip() != NO_ANSWER:
        answer += f"\n\n{g.DISCLAIMER}"
    for notice in reversed(g.input_notices(msg)):
        answer = f"⚠️ {notice}\n\n{answer}"

    history += [{"role": "human", "content": msg}, {"role": "ai", "content": result["answer"][:600]}]
    session["chat_history"] = history[-6:]
    # No question text in logs: health questions are sensitive.
    app.logger.info("chars=%d top_score=%.2f abstained=%s withheld=%s", len(msg), result["top_score"],
                    result["abstained"], result.get("withheld", False))
    return answer


if __name__ == "__main__":
    # debug stays off unless FLASK_DEBUG=1; Werkzeug's debugger must never run on a public host.
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8080")), debug=os.getenv("FLASK_DEBUG") == "1")
