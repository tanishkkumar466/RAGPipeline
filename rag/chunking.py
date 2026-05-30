def chunk_pages(pages, chunk_words=220, overlap_words=45):
    chunks = []

    for page in pages:
        words = page["text"].split()
        if not words:
            continue

        start = 0
        while start < len(words):
            end = min(start + chunk_words, len(words))
            text = " ".join(words[start:end])
            chunks.append(
                {
                    "id": f"p{page['page']}-w{start}-{end}",
                    "page": page["page"],
                    "text": text,
                }
            )
            if end == len(words):
                break
            start = max(0, end - overlap_words)

    return chunks
