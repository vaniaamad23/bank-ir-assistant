"""Thin wrapper around Ollama for chat completions.

We keep this in one place so swapping models or adding logging is easy.
"""
import ollama
import json
import os
from typing import Optional

# Change this if you pulled a different model. For this CPU-only demo,
# qwen2.5:3b is a faster non-reasoning fallback than Qwen3.
MODEL_NAME = os.getenv("IR_ASSISTANT_MODEL", "qwen2.5:3b")
REQUEST_TIMEOUT = float(os.getenv("IR_ASSISTANT_LLM_TIMEOUT", "60"))
NUM_PREDICT = int(os.getenv("IR_ASSISTANT_NUM_PREDICT", "220"))
KEEP_ALIVE = os.getenv("IR_ASSISTANT_KEEP_ALIVE", "20m")


def chat(prompt: str, system: Optional[str] = None, temperature: float = 0.1) -> str:
    """Single-turn chat. Returns the assistant's text reply.

    Low temperature by default — we want deterministic, factual answers,
    not creative ones.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    client = ollama.Client(timeout=REQUEST_TIMEOUT)
    response = client.chat(
        model=MODEL_NAME,
        messages=messages,
        options={"temperature": temperature, "num_predict": NUM_PREDICT, "num_ctx": 2048},
        keep_alive=KEEP_ALIVE,
    )
    return response["message"]["content"]


def chat_json(prompt: str, system: Optional[str] = None) -> dict:
    """Chat that expects a JSON response. Strips ```json fences and parses.

    Falls back to {} if parsing fails — caller should handle.
    """
    raw = chat(prompt, system=system, temperature=0.0)
    # Strip common markdown fences the model sometimes adds
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        # Remove first line and trailing fence
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Try to find a JSON object inside the text
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                pass
        return {}
