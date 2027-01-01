"""
Shared pytest configuration.

The critical thing here is that the test suite must never talk to the
production Turso database.

`app/config.py` calls `load_dotenv(".env.local")` at import time, so on a
developer machine the real `TURSO_URL` and `TURSO_DB_TOKEN` are live by the
time any test imports the app. Every test that builds a `TestClient(app)`
runs the FastAPI lifespan, and the lifespan starts `turso_sync`, which:

  - on startup calls `restore()`, pulling real users' interactions, profiles
    and clusters into the temporary test database, and
  - on shutdown calls `sync_once()`, pushing whatever the test just wrote
    back up to the production database.

That is how a `pytest` run silently became a read/write against live user
data. It went unnoticed because the tests that trigger it were erroring out
on an unrelated event-loop bug, so nobody read their output.

`turso_svc` (metadata reads) is deliberately left alone -- it is read-only
and several tests legitimately depend on it. Only the replication daemon is
disabled.
"""
import os
import asyncio
from collections import OrderedDict

import pytest

# A developer's .env.local points METADATA_SIDECAR_PATH at the real 3 GB
# sidecar. local_meta reads it at import, and load_dotenv never overrides a
# name already set, so set it here, before any app import: with the sidecar
# live, starter and search tests took sidecar paths CI never sees and failed
# on the developer machine only. Opt back in for sidecar experiments.
if os.getenv("RESEARCHIT_TEST_USE_SIDECAR") != "1":
    os.environ["METADATA_SIDECAR_PATH"] = os.path.join(
        os.path.dirname(__file__), "no-sidecar-in-tests.sqlite")


@pytest.fixture(autouse=True)
def _isolate_application_state(request, tmp_path, monkeypatch):
    """Tests must never write to the developer's actual reading library."""
    # Browser tests drive a separate server process, so this process's state is
    # not theirs to isolate. Their module-scoped playwright fixture also keeps an
    # event loop running, where the asyncio.run() below would raise.
    if request.node.get_closest_marker("browser"):
        return
    from app import config, db, search_cache, user_state
    from app.routers import recommendations
    search_cache.clear()
    path = str(tmp_path / "isolated-app.db")
    monkeypatch.setattr(config, "DB_PATH", path)
    monkeypatch.setattr(db, "DB_PATH", path)
    monkeypatch.setattr(user_state, "_cache", OrderedDict())
    monkeypatch.setattr(recommendations, "_FEED_CACHE", OrderedDict())
    asyncio.run(db.init_db())


@pytest.fixture(autouse=True, scope="session")
def _disable_turso_replication():
    """Hard-disable the Turso sync daemon for the whole test session.

    Set RESEARCHIT_TEST_ALLOW_TURSO_SYNC=1 to opt back in, which should only
    ever be done against a scratch database.
    """
    if os.getenv("RESEARCHIT_TEST_ALLOW_TURSO_SYNC") == "1":
        yield
        return

    # Set the app's own kill switch rather than monkeypatching enabled(). Using
    # the real mechanism means the tests exercise the code path that protects a
    # dev server, instead of a stub that could drift away from it -- and it
    # leaves enabled() itself testable.
    previous = os.environ.get("TURSO_SYNC_DISABLED")
    os.environ["TURSO_SYNC_DISABLED"] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("TURSO_SYNC_DISABLED", None)
        else:
            os.environ["TURSO_SYNC_DISABLED"] = previous


@pytest.fixture(autouse=True, scope="session")
def _search_results_in_the_page():
    """Search tests read results from the first response; production sends the
    page first and fetches them (SEARCH_SHELL, tests/test_search_shell.py)."""
    previous = os.environ.get("SEARCH_SHELL")
    os.environ["SEARCH_SHELL"] = "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("SEARCH_SHELL", None)
        else:
            os.environ["SEARCH_SHELL"] = previous


@pytest.fixture(autouse=True, scope="session")
def _no_sidecar_warmup():
    """App startup reads the 2.9 GB sidecar into the page cache in production
    (local_meta.start_warmup). Tests that boot the app must not pay for that;
    tests of the warm-up itself call _warm() directly."""
    previous = os.environ.get("SIDECAR_WARMUP")
    os.environ["SIDECAR_WARMUP"] = "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("SIDECAR_WARMUP", None)
        else:
            os.environ["SIDECAR_WARMUP"] = previous


@pytest.fixture(autouse=True, scope="session")
def _no_starter_warmup():
    """A booted app searches its own starter list in the background
    (app/search_start.py); tests of that call run_next() directly."""
    previous = os.environ.get("SEARCH_STARTERS_WARM")
    os.environ["SEARCH_STARTERS_WARM"] = "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("SEARCH_STARTERS_WARM", None)
        else:
            os.environ["SEARCH_STARTERS_WARM"] = previous


@pytest.fixture(autouse=True, scope="session")
def _disable_rate_limiting():
    """Rate limiting off by default for the suite.

    app/rate_limit.py keeps its counters in module-level state, and the
    TestClient presents the same client identity for every request, so the whole
    session shares one bucket. Enough tests hitting /search would silently start
    getting 429s -- a failure that would look like a routing or template bug and
    would land on whichever test happened to run 31st.

    tests/test_rate_limit.py re-enables it per-test with monkeypatch, so the
    limiter itself is still covered.
    """
    from app import config

    original = config.RATE_LIMIT_ENABLED
    config.RATE_LIMIT_ENABLED = False
    try:
        yield
    finally:
        config.RATE_LIMIT_ENABLED = original


def pytest_addoption(parser):
    """`--update-golden` rewrites expected-output files instead of comparing.

    Used by tests/test_arxiv_html.py after a deliberate parser change; review
    the resulting diff of tests/fixtures/ by hand before committing it.
    """
    parser.addoption("--update-golden", action="store_true", default=False,
                     help="rewrite golden files in tests/fixtures/ from current output")


@pytest.fixture
def update_golden(request) -> bool:
    return request.config.getoption("--update-golden")


BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
              "(KHTML, like Gecko) Version/18.0 Safari/605.1.15")


@pytest.fixture(autouse=True, scope="session")
def _clients_are_browsers():
    """Test clients introduce themselves as a browser.

    httpx says "python-httpx/x.y", which app/bots.py rightly treats as a script:
    no cookie, no reader state, no clicks logged. Nearly every route test plays
    a reader, so the suite's clients say what a reader's browser says;
    tests/test_bots.py sends crawler User-Agents on purpose.
    """
    import httpx._client as hc

    original = hc.USER_AGENT
    hc.USER_AGENT = BROWSER_UA
    try:
        yield
    finally:
        hc.USER_AGENT = original


@pytest.fixture
def in_2026(monkeypatch):
    """Hacker News pages as they read in December 2026: the year menu's groups
    (2015-2019, 2020-2022) move with the calendar, and so did these tests."""
    from datetime import datetime

    from app import hn_svc
    from app.routers import trending

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 15, tzinfo=tz)
    monkeypatch.setattr(hn_svc, "datetime", Frozen)
    monkeypatch.setattr(trending, "datetime", Frozen)
