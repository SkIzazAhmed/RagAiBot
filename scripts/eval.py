"""Score the tutor on tests/golden.json. No server needed.

  python -m scripts.eval sample/Sound.pdf             # full run, calls the LLM
  python -m scripts.eval sample/Sound.pdf --no-llm    # retrieval, gate and images only (fast, free)

Measures: retrieval (is the evidence in the top-k chunks?), refusals, image choice,
answer correctness (expected words) and groundedness (answer wording found in the chunks).
"""

import argparse
import json

from app import chunker, extract, images, llm, rag
from app import config as C


def contains(text, options):
    return any(o.lower() in text.lower() for o in options.split("|"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    chunks = chunker.chunk_pages(extract.extract_pages(args.pdf), C.CHUNK_WORDS, C.OVERLAP_WORDS)
    vecs = llm.embed_docs([chunker.embed_text(c) for c in chunks])
    index = images.ImageIndex()
    gold = json.loads((C.ROOT / "tests" / "golden.json").read_text(encoding="utf-8"))
    if args.no_llm:  # stand-in answer: the best retrieved chunk
        llm.chat = lambda system, user: user.split("]\n", 1)[1].split("\n\n[")[0]
    print(f"{len(chunks)} chunks, K={C.TOP_K}, model: {'none' if args.no_llm else C.CHAT_MODEL}\n")

    tally = {k: [] for k in ("retrieval", "refusal", "answered", "image", "answer")}
    supports = []
    for g in gold:
        res = rag.answer(g["q"], chunks, vecs, index)
        img = res["image"]["id"] if res["image"] else None
        notes = []

        def check(name, ok, note):
            tally[name].append(ok)
            if not ok:
                notes.append(note)

        if g.get("refuse"):
            check("refusal", not res["grounded"], "should have been refused: " + res["answer"][:150])
        else:
            hits = rag.retrieve(g["q"], chunks, vecs)
            check("retrieval", any(contains(chunks[i]["text"], g["evidence"]) for i, _ in hits), "evidence not retrieved")
            check("answered", res["grounded"], f"refused by {res['refused_by']}")
            if res["grounded"]:
                if g["image"] != "any":
                    check("image", img == g["image"], f"image {img}, expected {g['image']}")
                if not args.no_llm:
                    check("answer", all(contains(res["answer"], w) for w in g["answer_has"]), "answer: " + res["answer"][:250])
                    supports.append(res["support"]["score"])
                    if res["support"]["unsupported_numbers"]:
                        notes.append(f"numbers not in context: {res['support']['unsupported_numbers']}")
        by = f"refused ({res['refused_by']})" if not res["grounded"] else img or "no image"
        print(f"{res['top_score']:.2f}  {g['q'][:58]:58}  {by}")
        for n in notes:
            print("        ^", n)

    print()
    labels = {
        "retrieval": "evidence in the top-k chunks", "answered": "in-chapter questions answered",
        "refusal": "off-topic / injection refused", "image": "correct image or none", "answer": "answer has the expected facts",
    }
    for k, label in labels.items():
        if tally[k]:
            print(f"{label:32} {sum(tally[k])}/{len(tally[k])}")
    if supports:
        print(f"{'average answer support':32} {sum(supports) / len(supports):.2f}")


if __name__ == "__main__":
    main()
