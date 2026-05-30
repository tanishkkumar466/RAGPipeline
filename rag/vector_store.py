import json
import math
from pathlib import Path


DEFAULT_STORE_PATH = Path("vectorstore/index.json")


def save_store(records, path=DEFAULT_STORE_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def load_store(path=DEFAULT_STORE_PATH):
    path = Path(path)
    if not path.exists():
        raise SystemExit("No vector index found. Run `python ingest.py data/file.pdf` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def cosine_similarity(left, right):
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def search(records, query_embedding, top_k=5):
    scored = []
    for record in records:
        score = cosine_similarity(query_embedding, record["embedding"])
        scored.append((score, record))

    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]
