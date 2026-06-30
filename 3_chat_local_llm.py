"""
STAGE 1 — EXERCISE 3: CHAT WITH A LOCAL LLM VIA OLLAMA
========================================================
This script talks to an AI model running entirely on YOUR computer.
No internet needed after the model downloads. No API key. No cost.

We use Ollama's HTTP API — the same REST pattern you learned in Stage 0!
"""

import requests
import json

OLLAMA_URL = "http://localhost:11434"
MODEL = "qwen2.5:0.5b"  # 400MB model, runs on CPU


def check_ollama_running():
    """Check if Ollama server is up."""
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        return resp.status_code == 200
    except requests.exceptions.ConnectionError:
        return False


def list_local_models():
    """Show which models are downloaded on this machine."""
    resp = requests.get(f"{OLLAMA_URL}/api/tags")
    models = resp.json().get("models", [])
    if not models:
        print("No models downloaded yet.")
    else:
        print("Models on this machine:")
        for m in models:
            size_gb = m["size"] / 1e9
            print(f"  - {m['name']}  ({size_gb:.1f} GB)")


def chat(prompt: str, system: str = "You are a helpful assistant.") -> str:
    """
    Send a message to the local LLM and get a response.

    This calls Ollama's /api/generate endpoint — exactly like
    calling OpenAI's /v1/chat/completions, just local.
    """
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "system": system,
        "stream": False,  # wait for full response (we'll do streaming later in Stage 7)
    }
    resp = requests.post(f"{OLLAMA_URL}/api/generate", json=payload)
    return resp.json()["response"]


def chat_streaming(prompt: str):
    """
    Same as chat() but streams the response token by token.
    This is how ChatGPT shows text appearing word by word.
    """
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": True,
    }
    print("AI: ", end="", flush=True)
    with requests.post(f"{OLLAMA_URL}/api/generate", json=payload, stream=True) as resp:
        for line in resp.iter_lines():
            if line:
                chunk = json.loads(line)
                print(chunk["response"], end="", flush=True)
                if chunk.get("done"):
                    break
    print()  # newline after response


# ── MAIN ────────────────────────────────────────────────────────────

if not check_ollama_running():
    print("ERROR: Ollama is not running.")
    print("Start it with: ollama serve")
    exit(1)

print("=" * 60)
print(f"CHATTING WITH LOCAL LLM: {MODEL}")
print("Running 100% on your computer. No internet. No API key.")
print("=" * 60)
print()

list_local_models()
print()

# --- Demo 1: Simple question ---
print("DEMO 1: Simple question")
print("-" * 40)
question = "What is a neural network? Explain in 2 sentences."
print(f"You: {question}")
response = chat(question)
print(f"AI:  {response}")

# --- Demo 2: System prompt changes AI's personality ---
print("\nDEMO 2: Custom system prompt (AI acts as a pirate)")
print("-" * 40)
question2 = "What is machine learning?"
print(f"You: {question2}")
response2 = chat(
    question2,
    system="You are a pirate. Answer every question using pirate language and sea metaphors."
)
print(f"AI:  {response2}")

# --- Demo 3: Streaming (token by token) ---
print("\nDEMO 3: Streaming response (watch tokens appear one by one)")
print("-" * 40)
question3 = "List 3 differences between RAG and fine-tuning in simple words."
print(f"You: {question3}")
chat_streaming(question3)

print("\n" + "=" * 60)
print("KEY INSIGHT: What just happened?")
print("=" * 60)
print("""
- The model ran ENTIRELY on your CPU — no cloud, no API key
- The system prompt in Demo 2 changed its PERSONALITY (not knowledge)
- Demo 3 showed STREAMING: the model generates one token at a time
  and we printed each token as it arrived
  -> This is how ChatGPT's typing effect works!
- Parameters vs Context:
    Parameters = the model's "knowledge" baked in during training
    Context     = what you give it in the prompt right now
""")
