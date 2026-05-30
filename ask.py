import argparse
import os

from rag.ollama_client import OllamaError, embed_text, generate
from rag.vector_store import load_store, search


DEFAULT_CHAT_MODEL = os.environ.get("OLLAMA_CHAT_MODEL", "qwen2.5-coder:7b")
DEFAULT_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")


def build_prompt(question, matches):
    context_blocks = []
    for rank, (score, record) in enumerate(matches, start=1):
        context_blocks.append(
            f"Context chunk {rank}\n"
            f"PDF page: {record['page']}\n"
            f"Similarity score: {score:.3f}\n"
            f"Text: {record['text']}"
        )

    context = "\n\n".join(context_blocks)
    return f"""You are a careful local RAG assistant.
Answer the question using only the context below.
If the context does not contain the answer, say you do not know from the PDF.
Include citations using only the PDF page numbers shown as "PDF page".
Do not cite context chunk numbers.

Context:
{context}

Question: {question}

Answer:"""


def main():
    parser = argparse.ArgumentParser(description="Ask a question against the local RAG index.")
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("--chat-model", default=DEFAULT_CHAT_MODEL, help="Ollama chat model")
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL, help="Ollama embedding model")
    parser.add_argument("--store", default="vectorstore/index.json", help="Vector store path")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    args = parser.parse_args()

    records = load_store(args.store)

    try:
        query_embedding = embed_text(args.embed_model, args.question)
        matches = search(records, query_embedding, top_k=args.top_k)
        answer = generate(args.chat_model, build_prompt(args.question, matches))
    except OllamaError as exc:
        raise SystemExit(str(exc)) from exc

    print(answer)
    print("\nSources:")
    for rank, (score, record) in enumerate(matches, start=1):
        print(f"{rank}. {record['source']} page {record['page']} score={score:.3f}")


if __name__ == "__main__":
    main()
