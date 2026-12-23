"""The only file that talks to models: embed() for vectors, chat() for answers."""

import re
from functools import lru_cache

import httpx
import numpy as np

from . import config as C

# bge models are trained with this instruction on the question side only
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class ModelError(RuntimeError):
    """A model is unavailable. The message is safe to show to the user."""


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    TextEmbedding.add_custom_model(
        model=C.EMBED_MODEL,
        pooling=PoolingType.CLS,
        normalization=True,
        sources=ModelSource(hf=C.EMBED_MODEL),
        dim=384,
        model_file="onnx/model.onnx",
    )
    kwargs = {"specific_model_path": C.EMBED_MODEL_PATH} if C.EMBED_MODEL_PATH else {}
    return TextEmbedding(C.EMBED_MODEL, **kwargs)


def embed_docs(texts: list[str]) -> np.ndarray:
    """(n, 384) matrix of unit vectors, so a dot product IS the cosine similarity."""
    try:
        model = _embedder()
    except Exception as e:  # first run downloads about 130 MB from Hugging Face
        raise ModelError("The embedding model could not be loaded. The first run needs internet access.") from e
    m = np.array(list(model.embed(texts, batch_size=16)), dtype="float32")
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def embed_query(text: str) -> np.ndarray:
    return embed_docs([QUERY_PREFIX + text])[0]


def chat(system: str, user: str) -> str:
    if C.LLM_KEY_NAME and not C.LLM_API_KEY:
        raise ModelError(f"{C.LLM_KEY_NAME} is not set. Add it to the .env file.")
    headers = {"Authorization": f"Bearer {C.LLM_API_KEY}"} if C.LLM_API_KEY else {}
    try:
        r = httpx.post(
            f"{C.LLM_BASE_URL}/chat/completions",
            headers=headers,
            timeout=httpx.Timeout(180, connect=5),
            json={
                "model": C.CHAT_MODEL,
                "temperature": 0.2,
                "max_tokens": 1500,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
        )
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
    except httpx.ConnectError as e:
        hint = "Is Ollama running?" if C.LLM_PROVIDER == "ollama" else "Check your internet connection."
        raise ModelError(f"Could not reach the language model. {hint}") from e
    except httpx.TimeoutException as e:
        raise ModelError("The language model took too long to answer. Please try again.") from e
    except httpx.HTTPStatusError as e:
        code = e.response.status_code
        why = {
            401: "the API key was rejected",
            404: f"the model '{C.CHAT_MODEL}' was not found",
            429: "the free-tier rate limit was reached, wait a little",
        }.get(code, f"error {code}")
        raise ModelError(f"The language model refused the request: {why}.") from e
    except (KeyError, IndexError, TypeError, ValueError, httpx.HTTPError) as e:
        raise ModelError("The language model sent back an unreadable reply.") from e

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # reasoning models
    if not text:
        raise ModelError("The language model returned an empty answer. Please try again.")
    return text
