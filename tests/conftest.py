import pytest
from fastapi.testclient import TestClient

from app import config as C
from app import llm, main, store


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    C.DATA_DIR = tmp_path_factory.mktemp("data")
    return C.DATA_DIR


@pytest.fixture
def client(data_dir):
    return TestClient(main.app)


@pytest.fixture(scope="session")
def topic(data_dir):
    pdf = (C.ROOT / "sample" / "Sound.pdf").read_bytes()
    r = TestClient(main.app).post("/upload", files={"file": ("Sound.pdf", pdf)})
    assert r.status_code == 200, r.text
    return r.json()["topicId"]


@pytest.fixture
def fake_llm(monkeypatch):
    """Replaces the chat model. Records calls; set .reply to choose what it answers."""

    class Fake:
        calls: list = []
        reply = None

        def __call__(self, system, user):
            self.calls.append(user)
            return self.reply or user.split("]\n", 1)[1].split("\n\n[")[0]  # echo the best chunk

    fake = Fake()
    fake.calls = []
    monkeypatch.setattr(llm, "chat", fake)
    return fake


@pytest.fixture
def forget_cache():
    return store._cache.clear
