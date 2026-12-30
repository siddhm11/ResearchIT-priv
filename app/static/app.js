/* ═══════════════════════════════════════════════════════════════════════════
   ResearchIT — client script

   Deliberately small. Everything that htmx can express in markup is left in
   markup; this file covers only the three things it cannot:

     1. theme persistence
     2. progressive disclosure (abstract, "why this?")
     3. DEFERRED DISMISSAL, which is the interesting one — see below

   Removed from the previous version: the rotating "Encoding your query with
   BGE-M3…" progress messages. They narrated the implementation to someone who
   only wanted papers, and the skeleton already communicates "loading".
   ═══════════════════════════════════════════════════════════════════════════ */

(function () {
  'use strict';

  /* How long Undo stays available. Long enough to catch a misfire, short
     enough that the pending queue never grows meaningfully. */
  var UNDO_MS = 5000;

  /* ── Theme ─────────────────────────────────────────────────────────────
     Only ever writes an explicit choice. With nothing stored the document
     stays unstamped and follows prefers-color-scheme, so a user who has
     never touched the toggle tracks their OS. Icon swapping is pure CSS. */

  function currentTheme() {
    var explicit = document.documentElement.getAttribute('data-theme');
    if (explicit) return explicit;
    return window.matchMedia &&
      window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }

  window.toggleTheme = function () {
    var next = currentTheme() === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('researchit-theme', next); } catch (e) { /* private mode */ }
  };

  /* ── Progressive disclosure ────────────────────────────────────────── */

  window.toggleAbstract = function (btn) {
    var p = document.getElementById(btn.getAttribute('aria-controls'));
    if (!p) return;
    var clamped = p.classList.toggle('is-clamped');
    btn.setAttribute('aria-expanded', String(!clamped));
    btn.textContent = clamped ? 'Read more' : 'Show less';
  };

  window.toggleWhy = function (btn, id) {
    var p = document.getElementById('why-' + id);
    if (!p) return;
    var hidden = p.classList.toggle('hidden');
    btn.setAttribute('aria-expanded', String(!hidden));
  };

  /* ── Deferred dismissal + undo ─────────────────────────────────────────
     The card is hidden immediately, but the POST is held for UNDO_MS. Undo
     cancels the request rather than compensating for it.

     Why not commit-then-reverse: a dismissal is folded into the user's
     negative EWMA profile, and an EWMA is a lossy running average with no
     exact inverse. A reversed dismissal would leave a permanent smudge on the
     profile. Deferring keeps it out entirely.

     NN/g's rule for repetitive destructive actions is undo over confirmation,
     since a confirm dialog charges everyone who meant it. */

  var pending = new Map();   // arxivId -> { timer, card, vals }

  /* Un-saving is not disliking. "Remove" on an already-saved card used to post
     to /not-interested — the only unwind path that existed — so correcting a
     misclick was recorded as a dislike, added to the negative deque, and folded
     into the negative EWMA profile that the ranker subtracts at 0.15. The
     button now names the act it performs via data-action. */
  function endpointFor(id, action) {
    return '/api/papers/' + encodeURIComponent(id) + '/' +
           (action === 'unsave' ? 'unsave' : 'not-interested');
  }

  function payloadFor(vals) {
    var body = new FormData();
    Object.keys(vals || {}).forEach(function (k) {
      if (vals[k] !== null && vals[k] !== undefined) body.append(k, vals[k]);
    });
    return body;
  }

  function commitDismiss(id) {
    var p = pending.get(id);
    if (!p) return;
    pending.delete(id);
    var body = payloadFor(p.vals);
    body.append('layout', currentLayout());
    fetch(endpointFor(id, p.action), { method: 'POST', body: body })
      .catch(function () { /* the card is already gone; a lost dismissal is
                              recoverable, an error dialog here is not worth it */ });
    if (p.card && p.card.parentNode) p.card.remove();
    topUpFeed();
    /* Pages that count their cards (the Library) recount when one goes. */
    document.dispatchEvent(new CustomEvent('researchit:removed', { detail: { id: id } }));
  }

  function undoDismiss(id) {
    var p = pending.get(id);
    if (!p) return;
    clearTimeout(p.timer);
    pending.delete(id);
    if (p.card) p.card.classList.remove('is-leaving');
    if (p.restore) p.restore();
  }

  function dismissPaper(btn) {
    var id = btn.getAttribute('data-paper-id');
    if (!id || pending.has(id)) return;
    var seed = btn.closest('.seed-row');
    if (seed) { unsaveSeed(btn, seed, id); return; }
    var card = btn.closest('.card, .shelf-card');
    /* A paper's own page has no card to hide: the buttons sat in the page
       header, found no card and silently did nothing. */
    if (!card) { actOnPage(btn, id); return; }

    var vals = {};
    try { vals = JSON.parse(btn.getAttribute('data-vals') || '{}'); } catch (e) { vals = {}; }
    var action = btn.getAttribute('data-action') || 'not-interested';

    card.classList.add('is-leaving');
    pending.set(id, {
      card: card,
      vals: vals,
      action: action,
      timer: setTimeout(function () { commitDismiss(id); }, UNDO_MS)
    });
    showUndoToast(id, action);
  }

  /* Save/Pass row on a paper's own page (#actions-<id>).
     Remove: un-save at once and ask the server for the row in its unsaved
     state (rerender=1), so Save comes back. Un-saving is an undo, never a
     dislike, so there is nothing to defer.
     Pass: deferred with Undo like a card; the button shows it was pressed. */
  function actOnPage(btn, id) {
    var row = btn.closest('[id^="actions-"]');
    var vals = {};
    try { vals = JSON.parse(btn.getAttribute('data-vals') || '{}'); } catch (e) { vals = {}; }
    var action = btn.getAttribute('data-action') || 'not-interested';
    if (action === 'unsave') {
      var body = payloadFor(vals);
      body.append('rerender', '1');
      btn.disabled = true;
      fetch(endpointFor(id, 'unsave'), { method: 'POST', body: body })
        .then(function (r) {
          if (!r.ok) throw new Error(r.status);
          return r.text();
        })
        .then(function (html) {
          if (row && html) {
            row.innerHTML = html;
            if (window.htmx) window.htmx.process(row);
          }
          var t = makeToast('Removed from your library');
          if (t) setTimeout(function () { closeToast(t); }, 2600);
        })
        .catch(function () {
          btn.disabled = false;
          showError('Couldn’t remove that just now. Try again.');
        });
      return;
    }
    var label = btn.textContent;
    btn.disabled = true;
    btn.textContent = 'Passed';
    pending.set(id, {
      card: null,
      vals: vals,
      action: action,
      restore: function () { btn.disabled = false; btn.textContent = label; },
      timer: setTimeout(function () { commitDismiss(id); }, UNDO_MS)
    });
    showUndoToast(id, action, 'We’ll show fewer papers like this');
  }

  /* Remove on an onboarding seed row. The row is a pick list, not a card, so
     there is nothing to hide: un-save at once (it is an undo, never a dislike,
     so there is no profile damage to defer) and put the Save button back. */
  function unsaveSeed(btn, row, id) {
    var act = row.querySelector('.seed-act');
    var tpl = row.querySelector('template.seed-save-tpl');
    btn.disabled = true;
    fetch(endpointFor(id, 'unsave'), { method: 'POST', body: payloadFor({ source: 'onboarding' }) })
      .then(function (r) {
        if (!r.ok) throw new Error(r.status);
        if (act && tpl) {
          act.innerHTML = tpl.innerHTML;
          if (window.htmx) window.htmx.process(act);
        }
        if (window.bumpSeedCount) window.bumpSeedCount(-1);
      })
      .catch(function () {
        btn.disabled = false;
        var t = makeToast('Couldn’t remove that just now. Try again.');
        if (t) setTimeout(function () { closeToast(t); }, 2600);
      });
  }

  /* Leaving the page with dismissals still pending would silently drop them.
     sendBeacon survives unload, unlike fetch. */
  function flushPending() {
    pending.forEach(function (p, id) {
      clearTimeout(p.timer);
      /* p.action, not the default: a pending Remove sent here as
         /not-interested left the paper saved AND recorded a dislike. */
      var body = payloadFor(p.vals);
      body.append('layout', currentLayout());
      if (navigator.sendBeacon) navigator.sendBeacon(endpointFor(id, p.action), body);
    });
    pending.clear();
  }
  window.addEventListener('pagehide', flushPending);

  /* ── Toasts ────────────────────────────────────────────────────────── */

  function closeToast(el) {
    if (!el || el.classList.contains('is-out')) return;
    el.classList.add('is-out');
    setTimeout(function () { if (el.parentNode) el.remove(); }, 200);
  }

  function makeToast(message) {
    var host = document.getElementById('toasts');
    if (!host) return null;
    var t = document.createElement('div');
    t.className = 'toast';
    var msg = document.createElement('span');
    msg.className = 'msg';
    msg.textContent = message;          // textContent, never innerHTML
    t.appendChild(msg);
    host.appendChild(t);
    return t;
  }

  function showUndoToast(id, action, message) {
    var t = makeToast(message || (action === 'unsave'
      ? 'Removed from your library'
      : location.pathname.indexOf('/search') === 0
        ? 'Hidden from these results'
        : 'Removed from your feed'));
    if (!t) return;
    var undo = document.createElement('button');
    undo.type = 'button';
    undo.className = 'undo';
    undo.textContent = 'Undo';
    undo.addEventListener('click', function () {
      undoDismiss(id);
      closeToast(t);
    });
    t.appendChild(undo);
    setTimeout(function () { closeToast(t); }, UNDO_MS);
  }

  function showError(message) {
    var t = makeToast(message);
    if (t) setTimeout(function () { closeToast(t); }, 4000);
  }

  /* ── Infinite scroll ───────────────────────────────────────────────────
     The loader button carries only hx-trigger="click"; this observer supplies
     the scroll half by clicking it when it comes near the viewport.

     Both htmx built-ins were tried against the deployed build first and are
     documented in rec_page.html: `revealed` cannot fire when combined with a
     second trigger (htmx's poller matches the attribute exactly), and
     `intersect once` wired its handler but never fired on real scrolling.
     Owning the observer is deterministic and testable.

     rootMargin pre-loads a screen early so the next page is usually already
     in place by the time the user reaches the bottom. */

  var feedObserver = null;

  function watchLoader() {
    var more = document.querySelector('.feed-more');
    if (!more) return;
    if (!feedObserver) {
      feedObserver = new IntersectionObserver(function (entries) {
        entries.forEach(function (e) {
          if (!e.isIntersecting) return;
          var el = e.target;
          feedObserver.unobserve(el);           // one shot per loader
          if (!el.classList.contains('htmx-request')) el.click();
        });
      }, { rootMargin: '800px 0px' });
    }
    if (more.dataset.watched !== '1') {
      more.dataset.watched = '1';
      feedObserver.observe(more);
    }
  }

  /* ── Dates in the reader's time zone ─────────────────────────────────
     The server writes its own date (UTC), which is yesterday for a reader in
     India until 05:30 (audit F12). Rewrite each <time class="local-date">
     from its datetime, in the browser's zone, as "Sunday 8 November 2026". */

  function localDates(root) {
    var els = (root || document).querySelectorAll('time.local-date[datetime]');
    if (!els.length || !window.Intl) return;
    var fmt = new Intl.DateTimeFormat('en-GB', {
      weekday: 'long', day: 'numeric', month: 'long', year: 'numeric' });
    els.forEach(function (el) {
      var d = new Date(el.getAttribute('datetime'));
      if (isNaN(d)) return;
      var p = {};
      fmt.formatToParts(d).forEach(function (x) { p[x.type] = x.value; });
      el.textContent = p.weekday + ' ' + p.day + ' ' + p.month +
        (el.hasAttribute('data-short') ? '' : ' ' + p.year);
    });
  }
  localDates();

  /* Each appended page brings its own loader, so re-arm after every swap: once
     it has settled, not on afterSwap. Until then htmx hasn't wired the button
     and the wide feed's cards have no row spans, so the loader sits near the
     top of the window; the observer spent its one click on a dead button and
     the feed stopped at the first page (2026-12-15). */
  document.body.addEventListener('htmx:afterSettle', watchLoader);
  document.addEventListener('DOMContentLoaded', watchLoader);
  watchLoader();

  /* ── Keep the feed populated ───────────────────────────────────────────
     Dismissing shrinks the list. Without this the feed drains toward empty
     as the user triages, which is the opposite of what a feed should do. */

  function topUpFeed() {
    var feed = document.querySelector('.feed');
    if (!feed) return;
    if (feed.querySelectorAll('.card:not(.is-leaving)').length > 3) return;
    var more = document.querySelector('.feed-more');
    if (more && !more.classList.contains('htmx-request')) more.click();
  }

  /* ── Wiring ────────────────────────────────────────────────────────────
     Delegated so htmx-appended pages need no re-binding. */

  document.addEventListener('click', function (e) {
    var btn = e.target.closest && e.target.closest('[data-dismiss]');
    if (btn) { e.preventDefault(); dismissPaper(btn); }
  });

  /* ── Save feedback ─────────────────────────────────────────────────────
     Saving used to change a label and nothing else, which understates it: a
     save is folded into the long-term EWMA profile and, past the clustering
     threshold, into the Ward clusters the whole feed is built from. The
     collection Follow button already says what it changed ("N papers added —
     your feed will reflect this now"); this applies the same courtesy to the
     single most common action in the product.

     Driven from the swap rather than from CSS on .btn-saved, so it fires on
     the ACT of saving. A CSS-only animation would replay on every already-
     saved card the Library renders. */

  function onSaved(target) {
    var btn = target.querySelector('.btn-saved');
    if (btn) {
      btn.classList.add('just-saved');
      setTimeout(function () { btn.classList.remove('just-saved'); }, 400);
    }
    var t = makeToast('Saved — your feed will lean toward this.');
    if (t) setTimeout(function () { closeToast(t); }, 2600);
  }

  document.body.addEventListener('htmx:afterSwap', function (e) {
    /* Only the card's own action row. The seed picker swaps a whole row and
       runs its own counter, and the Library renders saved cards on load. */
    var t = e.target;
    if (t && t.classList && t.classList.contains('card-actions')) onSaved(t);
  });

  /* Fragments that load on their own after paint (plain summary, code chip,
     briefing) carry data-quiet: if one fails or is rate-limited, the page
     simply goes without it. Only something the reader did gets a toast. */
  function quiet(e) {
    var elt = e.detail && e.detail.elt;
    return !!(elt && elt.closest && elt.closest('[data-quiet]'));
  }
  /* A feed outage answers 503 with its own explanation (X-Feed-State:
     unavailable). htmx drops error responses, which left the skeleton up and a
     generic toast; show the server's message instead. */
  document.body.addEventListener('htmx:beforeSwap', function (e) {
    var xhr = e.detail.xhr;
    if (xhr && xhr.status === 503 && xhr.getResponseHeader('X-Feed-State') === 'unavailable') {
      e.detail.shouldSwap = true;
      e.detail.isError = false;
    }
  });
  document.body.addEventListener('htmx:responseError', function (e) {
    if (quiet(e)) return;
    showError('Something went wrong. Please try again.');
  });
  document.body.addEventListener('htmx:sendError', function (e) {
    if (quiet(e)) return;
    showError('Connection lost. Check your network.');
  });

  /* ── Search progress ───────────────────────────────────────────────────
     Two jobs, both about telling the truth about time.

     1. Tick real elapsed seconds. The shimmer is identical at 2s and at 40s,
        so a waiting user cannot tell "nearly there" from "stuck" and reloads —
        which abandons the in-flight request and starts the pipeline over. The
        measured warm p50 is ~2.8s and the first search after a restart has been
        seen at 40s, so this span genuinely needs a readout.

     2. Mark the previous results stale. They stay in the DOM until the swap
        lands, so without this the page shows skeletons above full-strength
        cards for the OLD query with nothing indicating which is live.

     Deliberately no fake stage messages ("Ranking results…" on a timer). They
     would be calibrated to the median and would therefore claim progress they
     cannot observe for the whole of a 40s cold start — misleading exactly when
     the user most needs the truth. */
  var SLOW_HINT_AFTER_MS = 8000;   /* just past the measured p90 of ~4.6s */
  var searchTimer = null;

  function searchProgressStop() {
    if (searchTimer) { clearInterval(searchTimer); searchTimer = null; }
    var hint = document.querySelector('[data-search-hint]');
    if (hint) hint.classList.remove('is-shown');
    var results = document.getElementById('search-results');
    if (results) results.classList.remove('is-stale');
  }

  function searchProgressStart() {
    var out = document.querySelector('[data-search-elapsed]');
    if (!out) return;
    var results = document.getElementById('search-results');
    if (results) results.classList.add('is-stale');

    var started = Date.now();
    out.textContent = '0.0s';
    if (searchTimer) clearInterval(searchTimer);
    searchTimer = setInterval(function () {
      var ms = Date.now() - started;
      out.textContent = (ms / 1000).toFixed(1) + 's';
      if (ms > SLOW_HINT_AFTER_MS) {
        var hint = document.querySelector('[data-search-hint]');
        if (hint) hint.classList.add('is-shown');
      }
    }, 100);
  }

  function isSearchRequest(e) {
    var el = e.detail && e.detail.elt;
    if (el && el.hasAttribute && el.hasAttribute('data-search-deferred')) return true;
    return !!(el && el.closest && el.closest('form.searchbar') &&
              el.getAttribute('hx-target') === '#search-results');
  }

  document.body.addEventListener('htmx:beforeRequest', function (e) {
    if (isSearchRequest(e)) searchProgressStart();
  });
  /* The overview's "Read the whole overview" on phones (styles.css clamps it). */
  document.addEventListener('click', function (e) {
    var b = e.target.closest && e.target.closest('.ai-more');
    if (!b) return;
    var box = b.closest('.ai-summary');
    if (box) { box.classList.add('is-open'); b.setAttribute('aria-expanded', 'true'); }
  });
  /* afterRequest covers success, error and abort alike — afterSwap alone would
     leave the counter running forever on a failed search. */
  document.body.addEventListener('htmx:afterRequest', function (e) {
    if (isSearchRequest(e)) searchProgressStop();
  });

  /* A search that wasn't in memory opens as a page whose results box fetches
     them once. htmx keeps that instruction in its snapshots, and running it
     again on Back put the first search's papers under a later search's query.
     Once the box holds results it has nothing left to fetch. */
  document.body.addEventListener('htmx:beforeHistorySave', function () {
    var box = document.querySelector('#search-results[data-search-deferred]');
    if (!box || !box.firstElementChild) return;
    ['data-search-deferred', 'hx-get', 'hx-trigger'].forEach(function (a) { box.removeAttribute(a); });
  });

  /* The box is the only place the search page shows its query, so it must name
     the results under it. htmx restores Back/Forward from a snapshot of the
     page's HTML, and what a reader typed is not in the HTML: Forward to a search
     run from the box showed its results under the query the page was opened
     with. The URL is right, so the box follows it. */
  document.body.addEventListener('htmx:historyRestore', function () {
    var box = document.getElementById('search-q');
    if (box) box.value = new URLSearchParams(location.search).get('q') || '';
  });

  /* The start page's box takes the cursor where there is a keyboard. On a
     phone it would open the on-screen one over the suggestions below it. */
  var startBox = document.querySelector('[data-focus-if-keyboard]');
  if (startBox && window.matchMedia('(hover: hover) and (pointer: fine)').matches) {
    startBox.focus({ preventScroll: true });
  }

  /* ── Overflow menus ("⋯") and Copy arXiv ID ───────────────────────────
     Used by the redesigned paper page and feed cards. One menu open at a
     time; Escape or a click elsewhere closes it and returns focus to its
     button. Delegated, so htmx-appended cards need no binding. */

  function closeMenus(except) {
    document.querySelectorAll('[data-menu][aria-expanded="true"]').forEach(function (b) {
      if (b === except) return;
      b.setAttribute('aria-expanded', 'false');
      var m = b.nextElementSibling;
      if (m) m.hidden = true;
    });
  }

  document.addEventListener('click', function (e) {
    var target = e.target;
    var btn = target.closest && target.closest('[data-menu]');
    if (btn) {
      e.preventDefault();
      var menu = btn.nextElementSibling;
      var open = btn.getAttribute('aria-expanded') !== 'true';
      closeMenus(btn);
      btn.setAttribute('aria-expanded', open ? 'true' : 'false');
      if (menu) {
        menu.hidden = !open;
        var first = open && menu.querySelector('a, button');
        if (first) first.focus();
      }
      return;
    }
    /* Share a paper: the phone's share sheet where there is one, else copy the link. */
    var share = target.closest && target.closest('[data-share]');
    if (share) {
      e.preventDefault();
      var url = share.getAttribute('data-share');
      var copied = function () {
        var t = makeToast('Link copied');
        if (t) setTimeout(function () { closeToast(t); }, 2000);
      };
      var copyLink = function () {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(url).then(copied, function () {
            var t = makeToast(url);
            if (t) setTimeout(function () { closeToast(t); }, 6000);
          });
        }
      };
      /* The share sheet only on touch screens. On a desktop Chrome has
         navigator.share too, but its sheet opens outside the page and a
         cancelled or refused one did nothing at all: Share looked broken.
         Desktop readers get the link copied and told so. */
      var touch = window.matchMedia && window.matchMedia('(pointer: coarse)').matches;
      if (navigator.share && touch) {
        navigator.share({ title: share.getAttribute('data-share-title') || 'ResearchIT', url: url })
          .catch(function (err) { if (!err || err.name !== 'AbortError') copyLink(); });
      } else {
        copyLink();
      }
      return;
    }
    var copy = target.closest && target.closest('[data-copy]');
    if (copy) {
      e.preventDefault();
      var text = copy.getAttribute('data-copy');
      var done = function () {
        var t = makeToast('Copied ' + text);
        if (t) setTimeout(function () { closeToast(t); }, 2000);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, function () {});
      }
    }
    if (!(target.closest && target.closest('.menu'))) closeMenus(null);
    else if (target.closest('a, button')) closeMenus(null);
  });

  document.addEventListener('keydown', function (e) {
    if (e.key !== 'Escape') return;
    var open = document.querySelector('[data-menu][aria-expanded="true"]');
    if (open) { closeMenus(null); open.focus(); }
  });

  /* ── Feed card v2: per-card text tabs, Why this paper, text preference ──
     Each card opens on the reader's preferred text (researchit-cardtext,
     "plain" or "abs"; set from the feed rail) and can switch on its own. */

  var CARDTEXT_KEY = 'researchit-cardtext';

  function cardText(card, which) {
    var box = card.querySelector('[data-cardtext]');
    if (!box || !box.querySelector('[data-cardtab]')) return;
    box.querySelectorAll('[data-cardtab]').forEach(function (t) {
      t.setAttribute('aria-selected', t.getAttribute('data-cardtab') === which ? 'true' : 'false');
    });
    box.querySelectorAll('[data-panel]').forEach(function (p) {
      p.hidden = p.getAttribute('data-panel') !== which;
    });
  }

  function cardTextPref() {
    try { return localStorage.getItem(CARDTEXT_KEY) === 'abs' ? 'abs' : 'plain'; } catch (e) { return 'plain'; }
  }

  function applyCardTextPref(root) {
    var pref = cardTextPref();
    (root || document).querySelectorAll('.pc').forEach(function (card) { cardText(card, pref); });
  }

  document.addEventListener('click', function (e) {
    var tab = e.target.closest && e.target.closest('[data-cardtab]');
    if (tab) { cardText(tab.closest('.pc'), tab.getAttribute('data-cardtab')); return; }
    var more = e.target.closest && e.target.closest('[data-row-more]');
    if (more) {
      var text = document.getElementById(more.getAttribute('aria-controls'));
      if (!text) return;
      text.hidden = !text.hidden;
      more.setAttribute('aria-expanded', text.hidden ? 'false' : 'true');
      return;
    }
    var why = e.target.closest && e.target.closest('[data-why]');
    if (why) {
      var panel = document.getElementById('why-' + why.getAttribute('data-why'));
      if (panel) panel.classList.toggle('hidden');
    }
  });
  document.addEventListener('DOMContentLoaded', function () { applyCardTextPref(document); });
  document.body.addEventListener('htmx:afterSwap', function (e) { applyCardTextPref(e.target && e.target.parentNode || document); });

  /* ── Figures that cannot be shown ──
     /fig/ answers 404 when a thumbnail cannot be made (too large, not an
     image, arXiv refused). Hide that figure rather than leave a broken box:
     its card figure or search thumbnail, the key-figure section, or its tile
     in All figures (and that section too once no tile is left). Error events
     do not bubble, so this listens in the capture phase; this script runs at
     the end of the page, so images that failed before it ran are swept up
     once. */
  function hideFigure(img) {
    if (!img || img.tagName !== 'IMG' || (img.getAttribute('src') || '').indexOf('/fig/') !== 0) return;
    var box = img.closest('.pc-fig, .pr-fig, .card-thumb, #sec-fig, .figs > button');
    if (!box) return;
    box.hidden = true;
    var grid = box.parentNode && box.parentNode.classList.contains('figs') ? box.parentNode : null;
    if (grid && !grid.querySelector(':scope > button:not([hidden])')) {
      var section = grid.closest('section');
      if (section) section.hidden = true;
    }
  }
  document.addEventListener('error', function (e) { hideFigure(e.target); }, true);
  /* complete with no width means the request failed; a lazy image not yet
     requested is not complete. */
  document.querySelectorAll('img[src^="/fig/"]').forEach(function (img) {
    if (img.complete && img.naturalWidth === 0) hideFigure(img);
  });

  /* ── Trending card figures ──
     The plate shimmers until its image paints, then the image fades in; one
     that fails shows the paper's name instead, so the card keeps its shape.
     Load and error do not bubble, hence the capture phase. Images that
     settled before this script ran, or came in with the shelf from htmx's
     cache, are swept up by markFigs. */
  function markFig(img) {
    var box = img && img.closest && img.closest('.tc-fig, .tp-thumb');
    if (box && img.complete) box.classList.add(img.naturalWidth > 0 ? 'is-loaded' : 'is-failed');
  }
  function markFigs(root) {
    (root || document).querySelectorAll('.tc-fig img, .tp-thumb img').forEach(markFig);
  }
  ['load', 'error'].forEach(function (type) {
    document.addEventListener(type, function (e) { if (e.target.tagName === 'IMG') markFig(e.target); }, true);
  });
  markFigs();
  document.body.addEventListener('htmx:afterSwap', function (e) { markFigs(e.target && e.target.parentNode || document); });

  /* ── Wide feed (FEED_WIDE): two columns, rail, filter, layout logging ──
     The feed stays one list in served order; each card spans grid rows to
     its height so the two columns pack without reordering anything. */

  var WIDE = window.matchMedia ? window.matchMedia('(min-width: 1180px)') : { matches: false };
  var ROW_PX = 4, GAP_PX = 16;

  /* [data-card-grid]: Search and Library use the feed's frame and two
     columns too (doc 06, 2026-12-04); only the feed has the interest rail. */
  /* [data-grid2]: two columns laid out by CSS alone (a reading list's
     numbered rows); counted as grid2 for the interactions log, never packed. */
  /* [data-rows]: the feed as one list of rows (FEED_LIST); never a grid. */
  var GRID_SEL = '[data-wide-feed]:not([data-rows]), [data-card-grid], [data-grid2]';
  function gridOn() {
    return !!document.querySelector(GRID_SEL) && WIDE.matches;
  }

  /* Which layout an interaction happened in, for the interactions log: a grid
     changes how position relates to attention, so evaluation must split them. */
  function currentLayout() {
    return document.querySelector('[data-rows]') ? 'rows' : gridOn() ? 'grid2' : 'list';
  }

  var spanObserver = 'ResizeObserver' in window ? new ResizeObserver(function (entries) {
    entries.forEach(function (e) { setSpan(e.target); });
  }) : null;

  function setSpan(card) {
    if (!gridOn()) { card.style.gridRowEnd = ''; return; }
    var h = card.getBoundingClientRect().height;
    card.style.gridRowEnd = 'span ' + Math.max(1, Math.ceil((h + GAP_PX) / ROW_PX));
  }

  function layoutFeed() {
    document.querySelectorAll('[data-wide-feed]:not([data-rows]) .feed, [data-card-grid] .fx-main .feed').forEach(function (feed) {
      Array.prototype.forEach.call(feed.children, function (el) {
        if (!el.classList.contains('card') && !el.classList.contains('shelf')) return;
        if (spanObserver && !el.hasAttribute('data-span')) { el.setAttribute('data-span', '1'); spanObserver.observe(el); }
        setSpan(el);
      });
    });
  }

  var activeFilter = '';

  function feedCards() {
    return Array.prototype.slice.call(document.querySelectorAll('[data-wide-feed] .feed > .card'));
  }

  function railCounts() {
    var rail = document.getElementById('rail-ints');
    if (!rail) return;
    var cards = feedCards(), order = [], counts = {}, tones = {}, names = {};
    cards.forEach(function (c) {
      var key = c.getAttribute('data-interest') || '';
      if (!key) return;
      if (!(key in counts)) { order.push(key); counts[key] = 0; tones[key] = c.getAttribute('data-tone');
        names[key] = c.getAttribute('data-interest-name') || (key === 'explore' ? 'Something different' : key); }
      counts[key] += 1;
    });
    order.sort(function (a, b) { return (a === 'explore') - (b === 'explore'); });
    rail.querySelectorAll('[data-filter]:not(.is-all)').forEach(function (b) { b.remove(); });
    var all = rail.querySelector('.is-all');
    all.querySelector('[data-count]').textContent = cards.length;
    all.setAttribute('aria-pressed', activeFilter ? 'false' : 'true');
    order.forEach(function (key) {
      var b = document.createElement('button');
      b.type = 'button';
      b.className = 'rail-int' + (key === 'explore' ? ' is-explore' : ' tone-' + tones[key]);
      b.setAttribute('data-filter', key);
      b.setAttribute('aria-pressed', key === activeFilter ? 'true' : 'false');
      b.textContent = names[key];     /* textContent: labels are data */
      var n = document.createElement('span');
      n.className = 'n';
      n.textContent = counts[key];
      b.appendChild(n);
      rail.appendChild(b);
    });
  }

  function applyFilter() {
    var cards = feedCards(), shown = 0;
    cards.forEach(function (c) {
      var on = !activeFilter || c.getAttribute('data-interest') === activeFilter;
      c.hidden = !on;
      if (on) shown += 1;
    });
    /* What belongs to no interest steps aside while one is picked. */
    document.querySelectorAll('[data-rows] .feed > .shelf, [data-rows] .pick, [data-rows] .pr-note').forEach(function (el) {
      el.hidden = !!activeFilter;
    });
    var note = document.getElementById('filter-note');
    if (note) {
      note.hidden = !activeFilter;
      note.textContent = '';
      if (activeFilter) {
        note.appendChild(document.createTextNode('Showing ' + shown + ' of ' + cards.length + ' papers.'));
        var all = document.createElement('button');
        all.type = 'button';
        all.className = 'link-btn';
        all.setAttribute('data-filter', '');
        all.textContent = 'Show all';
        note.appendChild(all);
      }
    }
    layoutFeed();
  }

  function uiEvent(event, value) {
    var feed = document.querySelector('.feed-more');
    var qid = feed ? (new URLSearchParams((feed.getAttribute('hx-get') || '').split('?')[1] || '')).get('query_id') : '';
    var body = new FormData();
    body.append('event', event);
    body.append('value', value || '');
    body.append('query_id', qid || '');
    if (navigator.sendBeacon) navigator.sendBeacon('/api/ui-event', body);
  }

  document.addEventListener('click', function (e) {
    var f = e.target.closest && e.target.closest('[data-filter]');
    if (f && document.querySelector('[data-wide-feed]')) {
      activeFilter = f.getAttribute('data-filter') || '';
      railCounts();
      applyFilter();
      uiEvent(activeFilter ? 'filter_on' : 'filter_off', activeFilter);
      return;
    }
    var pref = e.target.closest && e.target.closest('[data-cardpref]');
    if (pref) {
      var which = pref.getAttribute('data-cardpref');
      window.ResearchIT.setCardTextPref(which);
      document.querySelectorAll('[data-cardpref]').forEach(function (b) {
        b.setAttribute('aria-pressed', b.getAttribute('data-cardpref') === which ? 'true' : 'false');
      });
      uiEvent('cardtext', which);
      return;
    }
    /* Click-throughs carry the layout they came from (paper.py logs it). */
    var title = e.target.closest && e.target.closest('.card .card-title');
    if (title && title.href) {
      try {
        var u = new URL(title.href, window.location.href);
        u.searchParams.set('lay', currentLayout());
        title.href = u.toString();
      } catch (err) { /* leave the link as it is */ }
    }
  });

  /* Save, Pass and Remove from a card send the layout too. */
  document.body.addEventListener('htmx:configRequest', function (e) {
    var elt = e.detail && e.detail.elt;
    if (elt && elt.closest && elt.closest('.card')) e.detail.parameters.layout = currentLayout();
  });

  function refreshWideFeed() {
    if (document.querySelector('[data-card-grid]')) layoutFeed();
    if (!document.querySelector('[data-wide-feed]')) return;
    railCounts();
    applyFilter();
  }
  document.addEventListener('DOMContentLoaded', function () {
    var pref = cardTextPref();
    document.querySelectorAll('[data-cardpref]').forEach(function (b) {
      b.setAttribute('aria-pressed', b.getAttribute('data-cardpref') === pref ? 'true' : 'false');
    });
    refreshWideFeed();
  });
  document.body.addEventListener('htmx:afterSettle', refreshWideFeed);
  if (WIDE.addEventListener) WIDE.addEventListener('change', layoutFeed);
  window.addEventListener('load', layoutFeed);

  /* Shared with paper.js and the feed. */
  window.ResearchIT = window.ResearchIT || {};
  window.ResearchIT.setCardTextPref = function (which) {
    try { localStorage.setItem(CARDTEXT_KEY, which === 'abs' ? 'abs' : 'plain'); } catch (e) { /* private mode */ }
    applyCardTextPref(document);
  };
  window.ResearchIT.toast = function (message, ms) {
    var t = makeToast(message);
    if (t) setTimeout(function () { closeToast(t); }, ms || 2600);
    return t;
  };
})();

/* ── Reading beacon (app/routers/beacon.py) ────────────────────────────────
   Tells the server a person is reading, so the owner's dashboard counts people
   rather than browsers. One "view" report once the page has been in view for
   1.5 s or is touched, from a browser that is not automated
   (navigator.webdriver); one "leave" report with the seconds it was in view.
   Sends the page path, the referrer (the server keeps only its group, e.g.
   search:google) and utm_source. Nothing else, and nothing for a crawler. */
(function () {
  'use strict';
  var sent = false, timer = null, inView = 0;
  var since = document.visibilityState === 'visible' ? Date.now() : null;

  function post(obj) {
    var body = JSON.stringify(obj);
    try {
      if (navigator.sendBeacon && navigator.sendBeacon('/api/v', new Blob([body], { type: 'application/json' }))) return;
    } catch (e) { /* fall through */ }
    try {
      fetch('/api/v', { method: 'POST', body: body, keepalive: true, credentials: 'same-origin',
                        headers: { 'Content-Type': 'application/json' } });
    } catch (e) { /* a lost count never matters to the reader */ }
  }

  /* A paper page writes a new summary or briefing only for a browser known to
     run its script (routers/paper.py _may_generate). On a first visit that is
     not known yet, so those slots wait here until the server has answered the
     view report and set its cookie, then ask again, once each. */
  var known = false;
  function wake() {
    if (!known || !window.htmx) return;
    document.querySelectorAll('[data-wait-reader]').forEach(function (el) {
      el.removeAttribute('data-wait-reader');
      window.htmx.trigger(el, 'rit-reader');
    });
  }
  document.addEventListener('htmx:afterSettle', wake);

  /* The view report uses fetch, not sendBeacon, because it needs the answer. */
  function report(obj) {
    if (!window.fetch) { post(obj); return; }
    var done = function () { known = true; wake(); };
    fetch('/api/v', { method: 'POST', body: JSON.stringify(obj), keepalive: true, credentials: 'same-origin',
                      headers: { 'Content-Type': 'application/json' } }).then(done, done);
  }

  function view() {
    if (sent) return;
    sent = true;
    if (timer) { clearTimeout(timer); timer = null; }
    var utm = '';
    try { utm = new URLSearchParams(location.search).get('utm_source') || ''; } catch (e) { /* old browser */ }
    report({ k: 'view', p: location.pathname, r: document.referrer || '', u: utm,
           wd: navigator.webdriver === true ? 1 : 0 });
  }

  function arm() {
    if (sent || timer || document.visibilityState !== 'visible') return;
    timer = setTimeout(view, 1500);
  }

  function leave() {
    if (since) { inView += Date.now() - since; since = document.visibilityState === 'visible' ? Date.now() : null; }
    var s = Math.round(inView / 1000);
    inView = 0;
    if (sent && s > 0) post({ k: 'leave', s: s });
  }

  ['pointerdown', 'keydown', 'touchstart', 'scroll'].forEach(function (type) {
    window.addEventListener(type, view, { once: true, passive: true });
  });
  document.addEventListener('visibilitychange', function () {
    if (document.visibilityState === 'visible') { since = Date.now(); arm(); }
    else {
      if (timer && !sent) { clearTimeout(timer); timer = null; }
      leave();
    }
  });
  window.addEventListener('pagehide', leave);
  arm();
})();

/* ── Library (/saved, doc 06 2026-12-04) ─────────────────────────────────
   Search, sort, quick filters, interest filter and Cards/List, all in the
   page over each card's data-* (partials/lib_card.html); nothing is fetched.
   Counts follow removals, and the empty state shows when the last one goes. */
(function () {
  var root = document.querySelector('[data-library]');
  if (!root) return;
  var VIEW_KEY = 'researchit.libraryView';
  var state = { q: '', group: '', filter: '', sort: 'saved' };
  var lib = root.querySelector('[data-lib-root]');
  var WEEK = 7 * 864e5;

  function all() { return Array.prototype.slice.call(root.querySelectorAll('.lib-card')); }
  function ts(s) { var t = Date.parse(String(s || '').replace(' ', 'T').slice(0, 19) + 'Z'); return isNaN(t) ? 0 : t; }
  function pub(c) { var t = Date.parse(c.getAttribute('data-pub') || ''); return isNaN(t) ? 0 : t; }
  function on(c, k) { return c.getAttribute('data-' + k) === '1'; }

  function matches(c) {
    if (state.group && c.getAttribute('data-group') !== state.group) return false;
    if (state.filter === 'unopened' && on(c, 'opened')) return false;
    if (state.filter === 'asked' && !on(c, 'asked')) return false;
    if (state.filter === 'fig' && !on(c, 'fig')) return false;
    if (state.filter === 'week' && ts(c.getAttribute('data-saved')) < Date.now() - WEEK) return false;
    if (state.q) {
      var text = c.getAttribute('data-text') || '';
      var words = state.q.split(/\s+/);
      for (var i = 0; i < words.length; i++) if (words[i] && text.indexOf(words[i]) < 0) return false;
    }
    return true;
  }

  function cmp(a, b) {
    var pa = +a.getAttribute('data-pos'), pb = +b.getAttribute('data-pos');
    if (state.sort === 'saved-old') return pb - pa;
    if (state.sort === 'pub') return (pub(b) - pub(a)) || (pa - pb);
    if (state.sort === 'unopened') return (on(a, 'opened') - on(b, 'opened')) || (pa - pb);
    return pa - pb;                                  /* newest saved: served order */
  }

  function apply() {
    var shown = 0, total = 0;
    root.querySelectorAll('[data-lib-sec]').forEach(function (sec) {
      var grid = sec.querySelector('.lib-grid');
      var cards = Array.prototype.slice.call(grid.querySelectorAll('.lib-card'));
      cards.sort(cmp).forEach(function (c) { grid.appendChild(c); });
      var n = 0;
      cards.forEach(function (c) {
        var show = matches(c);
        c.hidden = !show;
        if (show) n += 1;
      });
      total += cards.length;
      sec.hidden = n === 0;
      var secn = sec.querySelector('[data-lib-secn]');
      if (secn) secn.textContent = n === cards.length ? n + ' saved' : n + ' of ' + cards.length;
      shown += n;
    });
    var filtered = state.q || state.group || state.filter;
    var status = root.querySelector('[data-lib-status]');
    if (status) {
      status.hidden = !filtered || !total;
      status.textContent = filtered ? 'Showing ' + shown + ' of ' + total + ' saved paper' + (total === 1 ? '' : 's') + '.' : '';
    }
    var none = root.querySelector('[data-lib-none]');
    if (none) none.hidden = !(total && !shown);
  }

  function recount() {
    var cards = all(), total = cards.length, by = {};
    cards.forEach(function (c) { var g = c.getAttribute('data-group'); by[g] = (by[g] || 0) + 1; });
    root.querySelectorAll('[data-lib-count]').forEach(function (el) { el.textContent = total; });
    root.querySelectorAll('[data-lib-plural]').forEach(function (el) { el.textContent = total === 1 ? '' : 's'; });
    root.querySelectorAll('[data-lib-n]').forEach(function (el) {
      var k = el.getAttribute('data-lib-n');
      el.textContent = k ? (by[k] || 0) : total;
      var btn = el.closest('[data-lib-group]');
      if (btn && k) btn.hidden = !by[k];
    });
    var unopened = cards.filter(function (c) { return !on(c, 'opened'); }).length;
    var chip = root.querySelector('[data-lib-filter="unopened"] .n');
    if (chip) chip.textContent = unopened;
    if (!total) {
      root.querySelectorAll('.lib-tools, .lib-chips, [data-lib-status], [data-lib-none], [data-lib-root]')
        .forEach(function (el) { el.hidden = true; });
      var empty = root.querySelector('[data-lib-empty]');
      if (empty) empty.hidden = false;
      return;
    }
    if (state.group && !by[state.group]) setGroup('');
    apply();
  }

  function press(sel, attr, val) {
    root.querySelectorAll(sel).forEach(function (b) {
      b.setAttribute('aria-pressed', String((b.getAttribute(attr) || '') === val));
    });
  }
  function setGroup(g) { state.group = g; press('[data-lib-group]', 'data-lib-group', g); }
  function setFilter(f) { state.filter = f; press('[data-lib-filter]', 'data-lib-filter', f); }
  function setView(v) {
    if (lib) lib.classList.toggle('lib--list', v === 'list');
    press('[data-lib-view]', 'data-lib-view', v);
    try { localStorage.setItem(VIEW_KEY, v); } catch (e) { /* private mode: the choice lasts this visit */ }
  }

  root.addEventListener('click', function (e) {
    var t = e.target.closest && e.target.closest('[data-lib-group], [data-lib-filter], [data-lib-view], [data-lib-reset]');
    if (!t) return;
    if (t.hasAttribute('data-lib-group')) setGroup(t.getAttribute('data-lib-group'));
    else if (t.hasAttribute('data-lib-filter')) setFilter(t.getAttribute('data-lib-filter'));
    else if (t.hasAttribute('data-lib-view')) { setView(t.getAttribute('data-lib-view')); return; }
    else {
      var q = root.querySelector('[data-lib-q]');
      if (q) q.value = '';
      state.q = ''; setGroup(''); setFilter('');
    }
    apply();
  });
  var q = root.querySelector('[data-lib-q]'), timer = 0;
  if (q) {
    q.addEventListener('input', function () {
      clearTimeout(timer);
      timer = setTimeout(function () { state.q = q.value.trim().toLowerCase(); apply(); }, 80);
    });
    q.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && q.value) { q.value = ''; state.q = ''; apply(); }
    });
  }
  var sort = root.querySelector('[data-lib-sort]');
  if (sort) sort.addEventListener('change', function () { state.sort = sort.value; apply(); });
  document.addEventListener('researchit:removed', recount);

  var saved = 'cards';
  try { saved = localStorage.getItem(VIEW_KEY) || 'cards'; } catch (e) { /* storage blocked */ }
  setView(saved === 'list' ? 'list' : 'cards');
})();

