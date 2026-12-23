"""Pick the one diagram that fits an answer, or none. A wrong picture is worse than no picture."""

import json
import re

import numpy as np

from . import config as C
from . import llm

IN_QUESTION, IN_ANSWER = 0.15, 0.03  # keyword bonuses


class ImageIndex:
    def __init__(self, path=None):
        self.items = json.loads((path or C.ROOT / "data" / "images.json").read_text(encoding="utf-8"))
        for it in self.items:
            if not (C.STATIC_DIR / "images" / it["filename"]).exists():
                raise FileNotFoundError(f"images.json lists a missing file: {it['filename']}")
            it["url"] = f"/static/images/{it['filename']}"
        self._vectors = None

    @property
    def vectors(self) -> np.ndarray:
        if self._vectors is None:
            self._vectors = llm.embed_docs(
                [f"{i['title']}. {', '.join(i['keywords'])}. {i['description']}" for i in self.items]
            )
        return self._vectors

    def scores(self, question: str, answer: str) -> np.ndarray:
        """0.7 * sim(question) + 0.3 * sim(answer) + a bonus if a keyword of the image is mentioned."""
        s = 0.7 * (self.vectors @ llm.embed_query(question)) + 0.3 * (self.vectors @ llm.embed_query(answer[:500]))
        for j, it in enumerate(self.items):
            def said(text): return any(re.search(rf"\b{re.escape(k)}s?\b", text, re.I) for k in it["keywords"])
            s[j] += IN_QUESTION if said(question) else IN_ANSWER if said(answer) else 0
        return s

    def pick(self, question: str, answer: str) -> dict | None:
        s = self.scores(question, answer)
        j = int(np.argmax(s))
        if s[j] < C.IMG_MIN_SIM:
            return None
        return {**self.items[j], "score": round(float(s[j]), 3)}
