// ResearchIT for arXivLabs: browse/static/js/researchit.js in arXiv/arxiv-browse.
//
// Shown in the "Related Papers" tab of an abstract page when the reader turns
// the ResearchIT toggle on: the papers closest in meaning to this one, and the
// closest from before its year (the older work behind it). One GET to
// ResearchIT's API, no cookies, nothing stored, no third-party scripts.
// Built with DOM methods and textContent only: no innerHTML, so nothing from
// the API is ever parsed as markup.
(function () {
  const API = "https://siddhm11-researchit.hf.space/v1/labs/";
  const FEEDBACK = "https://huggingface.co/spaces/siddhm11/ResearchIT/discussions";
  const container = document.getElementById("researchit-output");
  if (!container) return;

  // arXiv runs this script on every toggle, off included: a filled box means off.
  if (container.childNodes.length > 0) {
    container.replaceChildren();
    container.style.display = "none";
    return;
  }
  container.style.display = "block";

  // "2103.17249" or "hep-th/9711200", without a version suffix.
  const arxivId = window.location.pathname.replace(/^\/abs\//, "").replace(/v\d+$/, "");

  function el(tag, text, attrs) {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
    return node;
  }

  function list(title, papers) {
    const section = el("div", null, { class: "researchit-section" });
    section.appendChild(el("h3", title));
    const ol = el("ol");
    for (const p of papers) {
      const li = el("li");
      li.appendChild(el("a", p.title, { href: p.url, target: "_blank", rel: "noopener" }));
      const who = (p.authors || []).join(", ") + (p.more_authors ? " et al." : "");
      li.appendChild(el("span", " " + [who, p.year].filter(Boolean).join(", "), { class: "researchit-meta" }));
      ol.appendChild(li);
    }
    section.appendChild(ol);
    return section;
  }

  function render(data) {
    const box = el("div", null, { class: "researchit" });
    box.appendChild(el("h2", "ResearchIT"));
    if (!data) {
      box.appendChild(el("p", "ResearchIT could not load related papers right now."));
    } else if (!data.similar.length && !data.older.length) {
      box.appendChild(el("p", "ResearchIT has not indexed this paper yet, so it has no related papers for it."));
    } else {
      if (data.similar.length) box.appendChild(list("Closest in meaning", data.similar));
      if (data.older.length) box.appendChild(list("Older work closest to it (before " + data.older_than + ")", data.older));
    }
    const more = el("p");
    if (data && data.more_url) more.appendChild(el("a", "More on ResearchIT", { href: data.more_url, target: "_blank", rel: "noopener" }));
    more.appendChild(document.createTextNode(" · free, no account. "));
    more.appendChild(el("a", "What is ResearchIT?", {
      href: (data && data.about_url) || "https://siddhm11-researchit.hf.space/about?utm_source=arxivlabs",
      target: "_blank", rel: "noopener" }));
    more.appendChild(document.createTextNode(" · "));
    more.appendChild(el("a", "Feedback", { href: FEEDBACK, target: "_blank", rel: "noopener" }));
    box.appendChild(more);
    container.replaceChildren(box);
  }

  fetch(API + encodeURIComponent(arxivId).replace("%2F", "/"))
    .then((r) => (r.ok || r.status === 404 ? r.json() : Promise.reject(r.status)))
    .then((d) => render(d && Array.isArray(d.similar) ? d : { similar: [], older: [], more_url: "", about_url: "" }))
    .catch(() => render(null));
})();
