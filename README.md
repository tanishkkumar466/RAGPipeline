# Local PDF RAG with Ollama

This is a small local RAG pipeline for testing one PDF at a time with Ollama.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Start Ollama in another terminal:

```bash
ollama serve
```

Make sure you have one chat model and one embedding model:

```bash
ollama pull qwen2.5-coder:7b
ollama pull nomic-embed-text
```

## Use
brew services stop ollama


Put your PDF in `data/`, then run:

```bash
python ingest.py data/your-file.pdf
python ask.py "What is this PDF about?"
```
python ask.py "summary for the full project in just 3 short bullet points"
You can choose models with environment variables:

```bash
OLLAMA_CHAT_MODEL=qwen2.5-coder:7b OLLAMA_EMBED_MODEL=nomic-embed-text python ask.py "Summarize the key points"
```
