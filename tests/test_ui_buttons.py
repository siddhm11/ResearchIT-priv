"""
Buttons that silently did nothing or did the wrong thing (live click-through,
2026-12-01). Each check pins the cause, not the symptom.
"""
import re

APP_JS = open("app/static/app.js").read()
CSS = open("app/static/styles.css").read()


def _tpl(path: str) -> str:
    return open(f"app/templates/{path}").read()


def test_digest_copy_buttons_do_not_hit_the_generic_copy_handler():
    # app.js copies a data-copy value as it stands: the clipboard got "#dg-link".
    assert 'data-copy="#' not in _tpl("digest.html")
    assert "data-copy-from" in _tpl("digest.html")


def test_a_pending_remove_flushed_on_leave_stays_an_unsave():
    flush = APP_JS[APP_JS.index("function flushPending"):]
    flush = flush[:flush.index("window.addEventListener('pagehide'")]
    assert "endpointFor(id, p.action)" in flush


def test_seed_counter_lives_where_scripts_run():
    # Step 2 is inserted by innerHTML, which never runs <script>.
    assert "<script" not in _tpl("partials/seed_search.html")
    assert "window.bumpSeedCount = function" in _tpl("onboarding.html")


def test_seed_save_keeps_the_title_and_remove_can_restore_it():
    rows = _tpl("partials/seed_results.html")
    assert 'hx-target="closest .seed-act"' in rows and "seed-save-tpl" in rows
    assert "closest('.seed-row')" in APP_JS and "function unsaveSeed" in APP_JS


def test_no_element_pairs_disabled_elt_this_with_its_own_indicator():
    # htmx 1.9.12 shares one requestCount between the two: the loading class
    # is never removed.
    for path in ("index.html", "partials/seed_results.html"):
        assert 'hx-disabled-elt="this"' not in _tpl(path)


def test_disabled_buttons_look_disabled():
    assert re.search(r"\.btn:disabled[^{]*\{[^}]*opacity", CSS)
    assert ".btn.htmx-request" in CSS


def test_desktop_share_falls_back_to_copying():
    share = APP_JS[APP_JS.index("closest('[data-share]')"):]
    share = share[:share.index("closest('[data-copy]')")]
    assert "pointer: coarse" in share and "copyLink()" in share
