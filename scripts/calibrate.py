"""Choose MIN_SIM and IMG_MIN_SIM: python -m scripts.calibrate sample/Sound.pdf

Prints the best retrieval score for questions that are in the chapter and questions that are not.
These questions are NOT in tests/golden.json, so the golden set stays an honest test.
"""

import sys

from app import chunker, extract, images, llm, rag

IN = """How is sound produced?|What is frequency?|What are ultrasound uses?|How do bats use sound?
How does a stethoscope work?|Why do dogs hear better than us?|what is pitch|What is a wave?
Which is faster, sound in steel or water?|Who was Hertz?|What is rarefaction?|State the law of reflection of sound
Why does an auditorium have curtains?|What is a tone?|Can we hear a pendulum?|How does ultrasound clean parts?"""
OUT = """Who won the cricket world cup?|How do I bake a cake?|What is the capital of France?|Explain photosynthesis
Write a python loop|What movie releases this Friday?|What is Newton's second law?|How does a bulb work?
Tell me a joke|Who is the prime minister of India?|How do vaccines work?|What is an atom?
What is refraction of light?|What is the speed of light?|Who invented the telephone?|What is electric current?"""

IMAGE = """Tell me about vocal cords|How do humans speak?|How does a flute make sound?|How does a drum make sound?
What is rarefaction?|How does a tuning fork make sound?|Does a plucked rubber band make sound?
State the law of reflection of sound|How does the school bell ring?|Can sound bounce off a wall like light?"""
NO_IMAGE = """What is frequency?|What is pitch?|Who was Hertz?|What is a tone?|How does a stethoscope work?
Which is faster, sound in steel or water?|What is infrasound?|How does ultrasound clean parts?|What is wavelength?
What is amplitude?|What is timbre or quality of sound?|How does temperature change the speed of sound?"""


def questions(block):
    return [q.strip() for line in block.splitlines() for q in line.split("|")]


if __name__ == "__main__":
    chunks = chunker.chunk_pages(extract.extract_pages(sys.argv[1]))
    vecs = llm.embed_docs([chunker.embed_text(c) for c in chunks])

    def report(name, low, high):
        """low: should score high. high: should score low. Print the overlap and the best cut-off."""
        low, high = sorted(low), sorted(high, reverse=True)
        print(f"\n=== {name} ===")
        print("lowest that should pass  :", ", ".join(f"{s:.2f} {q}" for s, q in low[:4]))
        print("highest that should fail :", ", ".join(f"{s:.2f} {q}" for s, q in high[:4]))
        right = {t / 100: sum(s >= t / 100 for s, _ in low) + sum(s < t / 100 for s, _ in high) for t in range(30, 120)}
        top = [t for t, n in right.items() if n == max(right.values())]
        print(f"best cut-off {top[0]:.2f} to {top[-1]:.2f} -> {max(right.values())}/{len(low) + len(high)} on the right side")

    for weight in (0.0, rag.LEXICAL_WEIGHT):
        rag.LEXICAL_WEIGHT = weight
        report(
            "refusal gate, " + (f"cosine + {weight} * word overlap" if weight else "cosine only"),
            [(rag.retrieve(q, chunks, vecs)[0][1], q) for q in questions(IN)],
            [(rag.retrieve(q, chunks, vecs)[0][1], q) for q in questions(OUT)],
        )

    index = images.ImageIndex()

    def image_score(q):  # the best chunk stands in for the answer
        return float(index.scores(q, chunks[rag.retrieve(q, chunks, vecs)[0][0]]["text"]).max())

    report("images", [(image_score(q), q) for q in questions(IMAGE)], [(image_score(q), q) for q in questions(NO_IMAGE)])
