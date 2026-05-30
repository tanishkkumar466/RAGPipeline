import argparse
import os
from pathlib import Path

from rag.chunking import chunk_pages
from rag.ollama_client import OllamaError, embed_text
from rag.pdf_loader import load_pdf_pages
from rag.vector_store import save_store


DEFAULT_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")


def main():
    parser = argparse.ArgumentParser(description="Ingest a PDF into the local RAG index.")
    parser.add_argument("pdf", help="Path to a PDF file")
    parser.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="Ollama embedding model")
    parser.add_argument("--store", default="vectorstore/index.json", help="Vector store path")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    pages = load_pdf_pages(pdf_path)
    chunks = chunk_pages(pages)

    records = []
    print(f"Ingesting {len(chunks)} chunks from {pdf_path} with `{args.model}`...")
    try:
        for index, chunk in enumerate(chunks, start=1):
            embedding = embed_text(args.model, chunk["text"])
            records.append(
                {
                    "source": str(pdf_path),
                    "chunk_id": chunk["id"],
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "embedding": embedding,
                }
            )
            print(f"Embedded {index}/{len(chunks)} chunks", end="\r")
    except OllamaError as exc:
        raise SystemExit(str(exc)) from exc

    save_store(records, args.store)
    print(f"\nSaved {len(records)} chunks to {args.store}")


if __name__ == "__main__":
    main()
