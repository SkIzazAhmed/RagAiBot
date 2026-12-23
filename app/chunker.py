"""Sentence-aware chunks with overlap. Every chunk knows its pages and its section."""

import re

SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])(?<!Fig\.\s)(?<!Fig\. )")
HEADING = re.compile(r"^(\d{1,2}\.\d(?:\.\d)?)\s+([A-Z][^.?=]{2,80})$")


def _words(s: str) -> int:
    return len(s.split())


def _units(pages):
    """Yield ("heading", text, page) and ("sentence", text, page) in reading order."""
    para, captions, page_no = [], [], None

    def sentences():
        text = re.sub(r"(\w)- (?=[a-z])", r"\1-", " ".join(para))
        para.clear()
        return [s.strip() for s in SENTENCE.split(text) if s.strip()]

    for p in pages:
        page_no, lines, i = p["page"], p["lines"], 0
        while i < len(lines):
            m = HEADING.match(lines[i])
            summary = lines[i].startswith("## ")
            if m or summary:
                for s in sentences():
                    yield "sentence", s, page_no
                for cap, pg in captions:  # captions close the section they belong to
                    yield "sentence", cap, pg
                captions.clear()
                if summary:
                    yield "heading", lines[i][3:], page_no
                    i += 1
                    continue
                title = m.group(2)
                # all-caps headings can wrap: '11.2.1 SOUND WAVES ARE LONGITUDINAL' / 'WAVES'
                while title.isupper() and i + 1 < len(lines) and re.fullmatch(r"[A-Z ]{3,}", lines[i + 1]):
                    i += 1
                    title += " " + lines[i]
                yield "heading", f"{m.group(1)} {title.title() if title.isupper() else title}", page_no
            else:
                para.append(lines[i])
            i += 1
        for s in sentences():
            yield "sentence", s, page_no
        captions += [(cap if cap.endswith(".") else cap + ".", p["page"]) for cap in p.get("captions", [])]
    for cap, pg in captions:
        yield "sentence", cap, pg


def chunk_pages(pages, target_words=140, overlap_words=30, source="chapter.pdf") -> list[dict]:
    chunks, section = [], "Introduction"
    buf: list[tuple[str, int]] = []  # (sentence, page): the page travels with the overlap
    fresh = 0  # words in buf that are not overlap

    def emit():
        nonlocal buf, fresh
        if fresh:
            if fresh < 15 and chunks and chunks[-1]["section"] == section:
                # a tiny tail is not worth its own chunk: add only its new sentences to the last one
                new, n = [], 0
                for s, pg in reversed(buf):
                    if n >= fresh:
                        break
                    new.insert(0, (s, pg))
                    n += _words(s)
                chunks[-1]["text"] += " " + " ".join(s for s, _ in new)
                chunks[-1]["pages"] = sorted({*chunks[-1]["pages"], *(pg for _, pg in new)})
            else:
                chunks.append({
                    "id": f"c{len(chunks):03d}",
                    "text": " ".join(s for s, _ in buf),
                    "pages": sorted({pg for _, pg in buf}),
                    "section": section,
                    "source": source,
                })
        tail, n = [], 0
        for s, pg in reversed(buf):
            if n + _words(s) > overlap_words * 1.5:
                break
            tail.insert(0, (s, pg))
            n += _words(s)
            if n >= overlap_words:
                break
        buf, fresh = tail, 0

    for kind, text, page in _units(pages):
        if kind == "heading":
            emit()
            buf, section = [], text
            continue
        words = text.split()
        for i in range(0, len(words), target_words):  # hard-split run-on 'sentences' (tables)
            part = words[i : i + target_words]
            if fresh and sum(_words(s) for s, _ in buf) + len(part) > target_words * 1.15:
                emit()
            buf.append((" ".join(part), page))
            fresh += len(part)
    emit()
    return chunks


def embed_text(chunk: dict) -> str:
    """Text that gets embedded. The section title gives short chunks their topic."""
    return f"{chunk['section']}. {chunk['text']}"
