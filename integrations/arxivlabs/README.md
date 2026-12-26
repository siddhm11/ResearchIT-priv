# ResearchIT for arXivLabs

A toggle in the "Related Papers" tab of arXiv abstract pages, beside
Influence Flower, CORE Recommender and IArxiv. When a reader switches it on,
it shows the five papers closest in meaning to the one they are reading, and
the five closest from before its year (the older work behind it).

- `researchit.js` goes to `browse/static/js/researchit.js` in
  [arXiv/arxiv-browse](https://github.com/arXiv/arxiv-browse). It makes one
  GET to `https://siddhm11-researchit.hf.space/v1/labs/<id>`, sets no cookie,
  stores nothing, loads no other script, and builds the box with DOM methods
  and `textContent` only.
- The API side is `GET /v1/labs/{arxiv_id}` (`app/routers/agent_v1.py`,
  `agent_api.labs`): CORS `*`, cached a day here and in the browser, no model
  call, no reader rows. Its use is counted as `agent:labs:labs:<outcome>` in
  ops_daily; visits from its links carry `utm_source=arxivlabs` and count as
  `ref:arxivlabs`.

Change the API host in `researchit.js` if the site moves to its own domain
before this is submitted.

## The arXiv-side changes (for the pull request)

`browse/templates/abs/labs_tabs.html`, in the Related Papers tab after the
IArxiv row (`{% endif -%}`):

```html
          <div class="columns is-mobile lab-row">
            <div class="column lab-switch">
              <label class="switch">
                <input id="researchit-toggle"
                       type="checkbox"
                       class="lab-toggle"
                       data-script-url="{{ url_for('static', filename='js/researchit.js') }}"
                       aria-labelledby="label-for-researchit">
                <span class="slider"></span>
                <span class="is-sr-only">ResearchIT recommender toggle</span>
              </label>
            </div>
            <div class="column lab-name">
              <span id="label-for-researchit">ResearchIT</span>
              <em>(<a href="https://siddhm11-researchit.hf.space/about?utm_source=arxivlabs">What is ResearchIT?</a>)</em>
            </div>
          </div>
```

and beside `<div id="iarxivOutput"></div>`:

```html
        <div id="researchit-output" style="display:none"></div>
```

`browse/static/js/toggle-labs.js`: add to `scripts`

```js
    "researchit": $('#researchit-toggle').data('script-url'),
```

and in both places that branch on the toggle id (stored state on load, and
the change handler), beside the `iarxiv-toggle` branch:

```js
        } else if (key == "researchit-toggle") {
          $.cachedScript(scripts["researchit"]).done(function(script, textStatus) {
            console.log(textStatus);
          });
```

(the change handler uses `$(this).attr("id") == "researchit-toggle"`).

## Process

1. Proposal through the arXivLabs support portal
   (<https://info.arxiv.org/labs/project-proposal.html>). Text:
   `research_notes/Agent distribution 2026-12/arxivlabs_proposal.md`.
2. After arXiv agrees, a pull request to arxiv-browse touching only the labs
   area. arXiv says to expect a reply within two months.
