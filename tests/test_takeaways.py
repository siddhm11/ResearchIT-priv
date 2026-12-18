"""The one-sentence takeaway: which replies may be shown, and where they are kept."""
import asyncio

import pytest

from app import db, takeaways

TITLE, ABSTRACT = "WASP: Streaming Personalization", "We study 3 models and find errors drop by 12.5% in simulations."


@pytest.mark.parametrize("text, ok", [
    ("Errors fall by 12.5% in simulations when models adapt to each user as they go.", True),
    ("Errors fall by 40% in simulations when models adapt to each user as they go.", False),      # invented number
    ("We show that errors fall when models adapt to each user as they go.", False),
    ("Researchers built a model that adapts to each user as they go.", False),
    ("Models can adapt to each user. Errors fall as they go along.", False),                      # two sentences
    ("INSUFFICIENT", False),
    ("Errors fall.", False),
])
def test_only_a_sentence_that_passes_every_check_is_kept(text, ok):
    assert (takeaways.clean(text, TITLE, ABSTRACT) is not None) == ok


def test_stored_once_and_a_declined_paper_is_not_asked_again(tmp_path, monkeypatch):
    import app.config as cfg
    for mod in (cfg, db):
        monkeypatch.setattr(mod, "DB_PATH", str(tmp_path / "t.db"))
    asyncio.run(db.init_db())
    monkeypatch.setattr(takeaways, "_declined", set())
    replies = {"2612.00001": ("A line.", "m"), "2612.00002": (None, "m"), "2612.00003": (None, None)}

    async def write(arxiv_id, title, abstract):
        return replies[arxiv_id]
    monkeypatch.setattr(takeaways, "write", write)
    got = [asyncio.run(takeaways.write_and_store(a, TITLE, ABSTRACT)) for a in replies]
    assert got == ["written", "declined", "failed"]
    assert [asyncio.run(takeaways.wanted(a)) for a in replies] == [False, False, True]
