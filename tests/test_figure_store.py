"""
Card figures survive deploys (app/figure_store.py). FIG_CACHE_DIR is wiped by
every deploy, so the first readers waited while each figure came from arXiv
again; a private Hugging Face dataset now keeps a copy. No network in tests.
"""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import figure_store as fs


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setattr(fs, "REPO", "owner/researchit-figures")
    monkeypatch.setattr(fs, "TOKEN", "test-token")
    monkeypatch.setattr(fs, "_known", set())
    monkeypatch.setattr(fs, "_pending", {})
    monkeypatch.setattr(fs, "_state", {**fs._state, "restored": 0, "restore_failed": 0, "uploaded": 0})
    return fs


class _Client:
    def __init__(self, status=200, content=b"WEBP"):
        self.calls = []
        self.status, self.content = status, content

    async def get(self, url, **kw):
        self.calls.append(url)
        return SimpleNamespace(status_code=self.status, content=self.content)


def test_off_without_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(fs, "REPO", "")
    monkeypatch.setattr(fs, "TOKEN", "")
    monkeypatch.setattr(fs, "_pending", {})
    assert not fs.enabled()
    assert asyncio.run(fs.restore("2401.00001", "0-abcdef12.webp", tmp_path / "x.webp")) is False
    fs.note_made("2401.00001", tmp_path / "0-abcdef12.webp")
    assert fs._pending == {}


def test_a_file_the_store_never_held_costs_no_request(store, monkeypatch, tmp_path):
    client = _Client()
    monkeypatch.setattr(fs.http_client, "get_client", lambda: client)
    assert asyncio.run(store.restore("2401.00001", "0-abcdef12.webp", tmp_path / "f.webp")) is False
    assert client.calls == []                       # reader latency never gets worse


def test_a_known_file_is_restored_into_the_cache(store, monkeypatch, tmp_path):
    client = _Client(content=b"RIFFxxxxWEBP")
    monkeypatch.setattr(fs.http_client, "get_client", lambda: client)
    store._known.add("2401.00001/0-abcdef12.webp")
    path = tmp_path / "2401.00001" / "0-abcdef12.webp"
    assert asyncio.run(store.restore("2401.00001", "0-abcdef12.webp", path)) is True
    assert path.read_bytes() == b"RIFFxxxxWEBP"
    assert client.calls == ["https://huggingface.co/datasets/owner/researchit-figures/resolve/main/2401.00001/0-abcdef12.webp"]


def test_a_missing_copy_is_forgotten(store, monkeypatch, tmp_path):
    monkeypatch.setattr(fs.http_client, "get_client", lambda: _Client(status=404, content=b""))
    store._known.add("2401.00001/0-abcdef12.webp")
    assert asyncio.run(store.restore("2401.00001", "0-abcdef12.webp", tmp_path / "f.webp")) is False
    assert "2401.00001/0-abcdef12.webp" not in store._known


def test_made_files_upload_in_one_commit_and_become_known(store, monkeypatch, tmp_path):
    made = []
    for n in range(3):
        p = tmp_path / f"{n}-abcdef12.webp"
        p.write_bytes(b"x")
        store.note_made("2401.00001", p)
        made.append(p)
    store.note_made("2401.00001", made[0])          # queued once
    commits = []
    monkeypatch.setattr(fs, "_commit", lambda items: commits.append(items) or len(items))
    assert asyncio.run(store.flush()) == 3
    assert len(commits) == 1 and len(commits[0]) == 3
    assert store._pending == {} and "2401.00001/2-abcdef12.webp" in store._known
    store.note_made("2401.00001", made[1])          # already stored: not queued again
    assert store._pending == {}


def test_a_failed_upload_stays_pending(store, monkeypatch, tmp_path):
    p = tmp_path / "0-abcdef12.webp"
    p.write_bytes(b"x")
    store.note_made("2401.00001", p)

    def boom(items):
        raise RuntimeError("hub down")
    monkeypatch.setattr(fs, "_commit", boom)
    assert asyncio.run(store.flush()) == 0
    assert "2401.00001/0-abcdef12.webp" in store._pending


def test_the_figure_route_restores_before_going_to_arxiv(store, monkeypatch, tmp_path):
    """A stored copy means no arXiv request and no pacer wait."""
    from app import config, paper_source_svc
    from app.routers import figures
    monkeypatch.setattr(config, "FIG_CACHE_DIR", str(tmp_path))
    fig = {"src": "x1.png", "kind": "img", "w": 800, "h": 600}
    source = SimpleNamespace(arxiv_id="2401.00001", figures_allowed=True, figures=[fig])

    async def get(aid):
        return source
    monkeypatch.setattr(paper_source_svc, "get", get)
    monkeypatch.setattr(figures, "safe_src", lambda *a, **k: True)
    h8 = figures.path_hash(figures.figure_key(fig))
    name = f"0-{h8}.webp"
    store._known.add(f"2401.00001/{name}")
    monkeypatch.setattr(fs.http_client, "get_client", lambda: _Client(content=b"RIFFstored"))

    async def never(*a, **k):
        raise AssertionError("went to arXiv")
    monkeypatch.setattr(figures, "_generate", never)
    path, data = asyncio.run(figures.thumbnail("2401.00001", 0, h8, "webp"))
    assert path is not None and Path(path).read_bytes() == b"RIFFstored"


def test_uploads_run_often_enough_to_survive_frequent_deploys():
    assert fs.UPLOAD_EVERY_S <= 900 and fs.UPLOAD_BATCH <= 100
