"""Compare chunk sizes and the two main design choices: python -m scripts.experiment sample/Sound.pdf

hit@k = the evidence text of a golden question is in the top k chunks.
MRR   = mean of 1/rank of the first chunk with the evidence (1.00 = always ranked first).
"""

import json
import sys

from app import chunker, extract, llm, rag
from app import config as C

gold = [g for g in json.loads((C.ROOT / "tests" / "golden.json").read_text(encoding="utf-8")) if not g.get("refuse")]


def run(label, words=140, overlap=30, weight=rag.LEXICAL_WEIGHT, drop_questions=True):
    chunks = chunker.chunk_pages(extract.extract_pages(sys.argv[1], drop_questions), words, overlap)
    vecs = llm.embed_docs([chunker.embed_text(c) for c in chunks])
    saved, rag.LEXICAL_WEIGHT = rag.LEXICAL_WEIGHT, weight
    ranks = []
    for g in gold:
        hits = rag.retrieve(g["q"], chunks, vecs, k=10)
        ranks.append(next((r for r, (i, _) in enumerate(hits, 1) if g["evidence"].lower() in chunks[i]["text"].lower()), 99))
    rag.LEXICAL_WEIGHT = saved
    n = len(ranks)
    size = sum(len(c["text"].split()) for c in chunks) / len(chunks)
    print(f"{label:34} {len(chunks):6} {size * 4:9.0f} {sum(r <= 1 for r in ranks):4}/{n} {sum(r <= 4 for r in ranks):4}/{n} "
          f"{sum(1 / r for r in ranks if r <= 10) / n:7.2f}")


print(f"{'setup':34} {'chunks':>6} {'words@k=4':>9} {'hit@1':>7} {'hit@4':>7} {'MRR':>7}")
run("80 words, overlap 20", 80, 20)
run("140 words, overlap 30 (used)")
run("250 words, overlap 50", 250, 50)
run("140 words, no overlap", overlap=0)
run("140 words, cosine only", weight=0.0)
run("140 words, question boxes kept", drop_questions=False)
