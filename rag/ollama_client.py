import json
import urllib.error
import urllib.request


OLLAMA_BASE_URL = "http://127.0.0.1:11434"


class OllamaError(RuntimeError):
    pass


def _post_json(path, payload):
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{OLLAMA_BASE_URL}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise OllamaError(
            "Could not connect to Ollama. Start it with `ollama serve` and try again."
        ) from exc


def embed_text(model, text):
    response = _post_json("/api/embeddings", {"model": model, "prompt": text})
    embedding = response.get("embedding")
    if not embedding:
        raise OllamaError(f"Ollama did not return an embedding for model `{model}`.")
    return embedding


def generate(model, prompt):
    response = _post_json(
        "/api/generate",
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2},
        },
    )
    return response.get("response", "").strip()
