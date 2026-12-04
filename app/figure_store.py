"""
Keep card figures across deploys in a private Hugging Face dataset.

Thumbnails live in FIG_CACHE_DIR (/tmp/figcache on the Space), which every
deploy wipes, while the paper_sources rows that point at them replicate to
Turso. After a deploy the first readers therefore waited while each figure was
fetched from arXiv again through the readers' pacer (one request per 2 s): a
10-card page whose files were all gone took ~14 s to show its last image.

This keeps a copy of each thumbnail made, and restores it before going to
arXiv:

    restore(arxiv_id, name, path)  a file the store holds is downloaded into the
                                   cache (one HTTPS GET to the Hub, no pacer)
    note_made(arxiv_id, path)      a freshly made file is queued for upload
    start() / stop()               owned by the app lifespan

Only files the store is known to hold are fetched: the list of stored files is
read once at start, so a figure the store has never seen costs no extra
request and reader-facing latency never gets worse. Uploads go in one commit
per batch (every UPLOAD_EVERY_S, 10 min, or sooner at UPLOAD_BATCH files).

Off unless FIG_STORE_REPO (e.g. "user/researchit-figures", a private dataset)
and FIG_STORE_TOKEN (a token that can write to it) are both set. Uses
huggingface_hub, already installed for the models (Dockerfile); if it is
missing, uploads stay off and restores still work over plain HTTPS.
"""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

from app import errors, http_client

REPO = os.getenv("FIG_STORE_REPO", "").strip()
TOKEN = os.getenv("FIG_STORE_TOKEN", "").strip()
# Every 10 minutes, or at 50 files: deploys came less than an hour apart, and
# each restart lost whatever was still waiting (2026-12-04).
UPLOAD_EVERY_S = int(os.getenv("FIG_STORE_UPLOAD_EVERY_S", "600"))
UPLOAD_BATCH = int(os.getenv("FIG_STORE_UPLOAD_BATCH", "50"))
MAX_PER_COMMIT = 500
RESTORE_TIMEOUT_S = 5.0
HUB = "https://huggingface.co"

_known: set[str] = set()          # "arxiv_id/name" files the store holds
_pending: dict[str, Path] = {}    # made here, not uploaded yet
_state: dict = {"listed": False, "restored": 0, "restore_failed": 0, "uploaded": 0,
                "upload_failed": 0, "last_upload": None, "status": "off"}
_tasks: set[asyncio.Task] = set()
_wake: asyncio.Event | None = None


def enabled() -> bool:
    return bool(REPO and TOKEN)


def _key(arxiv_id: str, name: str) -> str:
    return f"{arxiv_id}/{name}"


def _api():
    from huggingface_hub import HfApi            # optional: present on the Space
    return HfApi(token=TOKEN)


def _list_files() -> set[str]:
    return set(_api().list_repo_files(REPO, repo_type="dataset"))


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


async def restore(arxiv_id: str, name: str, path: Path) -> bool:
    """Download a stored copy of `name` into `path`. True if the file is there now."""
    key = _key(arxiv_id, name)
    if not enabled() or key not in _known:
        return False
    try:
        resp = await http_client.get_client().get(
            f"{HUB}/datasets/{REPO}/resolve/main/{key}",
            headers={"Authorization": f"Bearer {TOKEN}"},
            timeout=RESTORE_TIMEOUT_S, follow_redirects=True)
        if resp.status_code != 200 or not resp.content:
            _state["restore_failed"] += 1
            if resp.status_code == 404:
                _known.discard(key)
            return False
        await asyncio.to_thread(_write_atomic, path, resp.content)
    except Exception as e:                         # the store is a convenience, never a failure
        _state["restore_failed"] += 1
        errors.report("figure_store", f"restoring {key} failed", e)
        return False
    _state["restored"] += 1
    return True


def held(arxiv_id: str, name: str) -> bool:
    """True if the store is known to hold this file (restore() will fetch it)."""
    return enabled() and _key(arxiv_id, name) in _known


def note_made(arxiv_id: str, path: Path) -> None:
    """Queue a thumbnail made here for upload, unless the store has it already."""
    key = _key(arxiv_id, path.name)
    if not enabled() or key in _known or key in _pending:
        return
    _pending[key] = path
    if len(_pending) >= UPLOAD_BATCH and _wake is not None:
        _wake.set()


def _commit(items: list[tuple[str, Path]]) -> int:
    from huggingface_hub import CommitOperationAdd
    ops = [CommitOperationAdd(path_in_repo=key, path_or_fileobj=str(p)) for key, p in items if p.exists()]
    if ops:
        _api().create_commit(REPO, operations=ops, repo_type="dataset",
                             commit_message=f"{len(ops)} figure thumbnails")
    return len(ops)


async def flush() -> int:
    """Upload what is pending, in commits of MAX_PER_COMMIT. Returns files uploaded."""
    done = 0
    while _pending:
        batch = list(_pending.items())[:MAX_PER_COMMIT]
        try:
            n = await asyncio.to_thread(_commit, batch)
        except Exception as e:
            _state["upload_failed"] += 1
            errors.report("figure_store", "uploading thumbnails failed", e)
            return done                             # keep them pending; try next round
        for key, _p in batch:
            _pending.pop(key, None)
            _known.add(key)
        done += n
        _state["uploaded"] += n
        _state["last_upload"] = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    return done


async def _load_list() -> None:
    try:
        files = await asyncio.to_thread(_list_files)
    except Exception as e:
        _state["status"] = "list failed"
        errors.report("figure_store", "listing the store failed", e)
        return
    _known.update(files)
    _state.update(listed=True, status="on")


async def _loop() -> None:
    global _wake
    _wake = asyncio.Event()
    await _load_list()
    while True:
        try:
            await asyncio.wait_for(_wake.wait(), timeout=UPLOAD_EVERY_S)
        except asyncio.TimeoutError:
            pass
        _wake.clear()
        await flush()


async def start() -> None:
    if not enabled():
        _state["status"] = "off (set FIG_STORE_REPO and FIG_STORE_TOKEN)"
        return
    _state["status"] = "starting"
    task = asyncio.create_task(_loop(), name="figure-store")
    _tasks.add(task)                              # strong reference (CLAUDE.md §3.6b)
    task.add_done_callback(_tasks.discard)


async def stop() -> None:
    for task in list(_tasks):
        task.cancel()
    if enabled() and _pending:
        try:                                      # a deploy's last thumbnails still count,
            await asyncio.wait_for(flush(), 20)   # but never hold up shutdown for long
        except asyncio.TimeoutError:
            pass


def status() -> dict:
    return {**_state, "repo_set": bool(REPO), "known": len(_known), "pending": len(_pending)}
