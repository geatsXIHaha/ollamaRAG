"""
Web-based RAG Chat Server for ESTEK Assistant.

Run this on one computer, access from any device on the same network.

Usage:
    python web_chat_app.py

Then open in any browser:
    - This computer: http://localhost:5000
    - Other devices:  http://<this-computer-ip>:5000
"""

import json
import os
from pathlib import Path

from flask import Flask, render_template, request, Response, jsonify
import ollama

from rag_engine import RAGEngine

app = Flask(__name__, template_folder="templates")
rag_engine = RAGEngine()

# Default model — change to your preferred model
DEFAULT_MODEL = "mistral"


# Only show these chat-capable models in the UI
ALLOWED_MODELS = {"mistral", "llama3.2", "gemma3"}
BLOCKED_MODELS = {"llama3.2-vision"}

def get_available_models():
    """Get list of installed Ollama models (filtered to chat-capable only)."""
    try:
        models = ollama.list()
        model_list = []
        for m in models.get("models", []):
            name = m.get("name", "") or m.get("model", "")
            if not name:
                continue
            base = name.split(":")[0]
            if base in BLOCKED_MODELS:
                continue
            if any(name.startswith(a) for a in ALLOWED_MODELS):
                model_list.append(name)
        return sorted(model_list) if model_list else [DEFAULT_MODEL]
    except Exception:
        return [DEFAULT_MODEL]


@app.route("/")
def index():
    """Serve the chat page."""
    models = get_available_models()
    stats = rag_engine.get_stats()
    return render_template(
        "web_chat.html",
        models=models,
        default_model=DEFAULT_MODEL,
        rag_chunks=stats["total_chunks"],
    )


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """Stream a RAG-augmented chat response."""
    data = request.get_json()
    user_message = data.get("message", "").strip()
    model = data.get("model", DEFAULT_MODEL)
    use_rag = data.get("use_rag", True)
    history = data.get("history", [])

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    # Build message list from history
    messages = []
    for h in history[-10:]:  # Keep last 10 exchanges for context window
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": user_message})

    # RAG retrieval
    rag_sources = []
    if use_rag and rag_engine.store.count() > 0:
        context, sources = rag_engine.retrieve_with_sources(user_message, top_k=5)
        rag_sources = sources

        if context:
            rag_system_prompt = f"""You are ESTechs' official AI assistant. Answer questions using ONLY the context below.

<CONTEXT>
{context}
</CONTEXT>

RULES:
1. Answer ONLY from the context above. Do not guess or invent information.
2. When listing items, use bullet points and include available details (specs, descriptions).
3. If the context does not contain the answer, say: "I don't have enough information to answer that. Please check https://estechs.com/ for details."
4. Be concise and professional. Cite the page or section when possible."""

            messages.insert(0, {"role": "system", "content": rag_system_prompt})

    def generate():
        try:
            response = ollama.chat(model=model, messages=messages, stream=True)
            for chunk in response:
                content = ""
                if isinstance(chunk, dict):
                    content = chunk.get("message", {}).get("content", "")
                elif hasattr(chunk, "message"):
                    msg = chunk.message
                    content = getattr(msg, "content", "") or ""
                if content:
                    yield f"data: {json.dumps({'content': content})}\n\n"
            # Send sources at the end
            if rag_sources:
                yield f"data: {json.dumps({'sources': rag_sources})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            yield "data: [DONE]\n\n"

    return Response(generate(), mimetype="text/event-stream")


@app.route("/api/models", methods=["GET"])
def api_models():
    """Return list of available models."""
    return jsonify({"models": get_available_models()})


@app.route("/api/stats", methods=["GET"])
def api_stats():
    """Return RAG database stats."""
    stats = rag_engine.get_stats()
    return jsonify(stats)


if __name__ == "__main__":
    stats = rag_engine.get_stats()
    print(f"\n{'='*50}")
    print(f"  ESTEK RAG Chat Server")
    print(f"  RAG Database: {stats['total_chunks']} chunks indexed")
    print(f"  Model: {DEFAULT_MODEL}")
    print(f"{'='*50}")
    print(f"\n  Local:   http://localhost:5000")

    # Show LAN IP for other devices
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
        print(f"  Network: http://{local_ip}:5000")
    except Exception:
        print(f"  Network: http://<your-ip>:5000")

    print(f"\n  Open the URL above in any browser on your network.\n")

    app.run(host="0.0.0.0", port=5000, debug=False)
