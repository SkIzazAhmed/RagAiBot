"""One folder per topic: data/topics/<topicId>/{chunks.json, vectors.npy}. Survives a restart."""

import json
import re

import numpy as np

from . import config as C

_cache: dict[str, tuple[list[dict], np.ndarray]] = {}


def _folder(topic_id: str):
    # ids come from the browser: only our own 12-hex-digit format may touch the disk
    if not re.fullmatch(r"[0-9a-f]{12}", topic_id):
        raise ValueError("Invalid topicId")
    return C.DATA_DIR / "topics" / topic_id


def save(topic_id: str, chunks: list[dict], vectors: np.ndarray) -> None:
    d = _folder(topic_id)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "vectors.npy", vectors)
    (d / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    _cache[topic_id] = (chunks, vectors)


def load(topic_id: str):
    """(chunks, vectors), or None if the topic does not exist."""
    if topic_id not in _cache:
        d = _folder(topic_id)
        if not (d / "chunks.json").exists():
            return None
        _cache[topic_id] = (json.loads((d / "chunks.json").read_text(encoding="utf-8")), np.load(d / "vectors.npy"))
    return _cache[topic_id]
