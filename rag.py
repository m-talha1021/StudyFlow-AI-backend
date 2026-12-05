import re


_TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+")


def chunk_text(text, chunk_size=1500, overlap=120):
    """Fast local chunking; no external API calls.

    Slightly smaller chunks than the original 1800/180 settings keep the
    retrieved context (and therefore provider input-processing time) lower
    while preserving enough surrounding material for grounded answers.
    """
    text = (text or "").strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        # Prefer a paragraph/sentence boundary near the end of the window.
        if end < len(text):
            boundary = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if boundary > start + int(chunk_size * 0.65):
                end = boundary + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def create_embeddings(chunks):
    """Compatibility stub. Retrieval is local and does not require paid embeddings."""
    return []


def _tokens(value):
    return _TOKEN_RE.findall((value or "").lower())


def retrieve_chunks(chunks, embeddings=None, query="", top_k=5):
    """Fast request-local lexical ranking; safe across serverless instances.

    Only query terms are counted (the previous implementation built a full
    Counter for every chunk on every generation). Selection also penalises
    neighbouring chunks a little, so a small top-k covers more of the source
    instead of returning several overlapping slices of one section. Results
    are returned in source order for a coherent prompt.
    """
    if not chunks:
        return []
    limit = max(1, int(top_k or 1))
    query_terms = set(_tokens(query))
    if not query_terms:
        return [{"chunk": item, "score": 0.0} for item in chunks[:limit]]

    scored = []
    for index, chunk in enumerate(chunks):
        counts = {}
        total_terms = 0
        for term in _TOKEN_RE.findall(chunk.lower()):
            total_terms += 1
            if term in query_terms:
                counts[term] = counts.get(term, 0) + 1
        if not total_terms:
            continue
        overlap = sum(counts.values())
        coverage = len(counts) / len(query_terms)
        # Cap repetition so a chunk repeating one generic query word cannot
        # outrank a chunk covering several distinct concepts.
        repetition = min(overlap, 24) / 24
        score = (coverage * 2.0) + repetition
        scored.append([score, index, chunk])

    if not scored or max(row[0] for row in scored) == 0:
        return [{"chunk": chunk, "score": 0.0} for chunk in chunks[:limit]]

    selected = []
    selected_indexes = []
    remaining = scored[:]
    while remaining and len(selected) < limit:
        best = None
        best_adjusted = -1.0
        for row in remaining:
            adjusted = row[0]
            if selected_indexes:
                distance = min(abs(row[1] - chosen) for chosen in selected_indexes)
                if distance == 1:
                    adjusted *= 0.55
                elif distance == 2:
                    adjusted *= 0.8
            if adjusted > best_adjusted:
                best = row
                best_adjusted = adjusted
        selected.append(best)
        selected_indexes.append(best[1])
        remaining.remove(best)

    selected.sort(key=lambda row: row[1])
    return [{"chunk": chunk, "score": score} for score, _, chunk in selected]


def build_context(retrieved_chunks, max_chars=10000):
    """Join retrieved chunks under a hard character budget."""
    if not retrieved_chunks:
        return ""
    parts = []
    used = 0
    for item in retrieved_chunks:
        chunk = (item.get("chunk") or "").strip()
        if not chunk:
            continue
        separator = 7 if parts else 0  # "\n\n---\n\n"
        remaining = max_chars - used - separator
        if remaining <= 0:
            break
        if len(chunk) > remaining:
            chunk = chunk[:remaining].rstrip()
            # Avoid ending in the middle of a word when possible.
            boundary = chunk.rfind(" ")
            if boundary > remaining * 0.75:
                chunk = chunk[:boundary].rstrip()
        if chunk:
            parts.append(chunk)
            used += separator + len(chunk)
    return "\n\n---\n\n".join(parts)
