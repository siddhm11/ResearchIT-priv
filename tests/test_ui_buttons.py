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


def test_remove_on_a_paper_page_brings_save_back():
    # The paper page's Save/Pass row has no card around it; Remove found no
    # card and did nothing. It now asks for the row in its unsaved state.
    from fastapi.testclient import TestClient
    from app import user_state as us
    from app.main import app
    uid = "paper-page-remove"
    with TestClient(app) as c:
        c.cookies.set("arxiv_user_id", uid)
        c.post("/api/papers/2401.00009/save", data={"source": "paper"})
        r = c.post("/api/papers/2401.00009/unsave", data={"source": "paper", "rerender": "1"})
        assert r.status_code == 200 and "btn-save" in r.text and "Saved" not in r.text
        # A card's Remove still gets an empty body (the card is hidden instead).
        c.post("/api/papers/2401.00009/save", data={"source": "paper"})
        assert c.post("/api/papers/2401.00009/unsave", data={"source": "saved"}).text == ""
    assert "2401.00009" not in us.get_user_state(uid).positive_list


def test_page_buttons_without_a_card_still_act():
    dismiss = APP_JS[APP_JS.index("function dismissPaper"):]
    dismiss = dismiss[:dismiss.index("function actOnPage")]
    assert "if (!card) return;" not in dismiss and "actOnPage(btn, id)" in dismiss
