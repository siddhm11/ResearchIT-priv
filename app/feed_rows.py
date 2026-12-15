"""
What one row of the list feed says (switch FEED_LIST): a reason, and the paper
in one sentence.

    papers = feed_rows.dress(papers)

Display only: new dicts in the same order, with the same ids and
instrumentation fields, adding

    row_line    the stored one-sentence takeaway (app/takeaways.py) when there
                is one, else the sentence of the abstract that says what the
                paper does, in the paper's own words, else "In plain terms".
    row_ai      True when a model wrote row_line, so the row can say so
    row_people  up to three authors, then how many more
    row_title   the title with simple LaTeX as plain characters
    row_when    the month it first appeared
    row_reason  {"label", "key", "tone", "text", "title"}: which interest the
                paper came from and, when the feed knows, which of the reader's
                own papers it is closest to.

The sentence rule, measured on 345 Hugging Face Daily Papers held back from
tuning (16 Dec 2026), as word overlap (ROUGE-1 F1) with Hugging Face's own
one-sentence summaries: first sentence 20.5, last sentence 14.7, first sentence
with a cue such as "we propose" 31.4, this rule 33.1. The best any single
sentence could score is 41.0. Weights fitted to the other 345 papers scored
33.5, no real gain, so the round numbers below stay.
"""
from __future__ import annotations

import json
import re
from collections import Counter

from app.config import CATEGORY_GROUPS
from app.local_meta import pub_year_month
from app.recommend.labels import cluster_tone

# ── The paper in one sentence ────────────────────────────────────────────────

_ABBREV_END = re.compile(
    r"(?:\b(?:e\.g|i\.e|et al|al|cf|vs|resp|approx|ca|Figs?|Eqs?|Refs?|Secs?|Tabs?|Nos?|Dr|St|etc|w\.r\.t)|\b[A-Z])\.$")
_STOP_AT = re.compile(r"[.!?](?=\s+[A-Z0-9\"“(\[$\\])")
_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an the of to in on and or for with by is are be as that this we our it its from at which while can via into "
    "their these using both more than not".split())

# Strong: the authors saying what they did. Weak: any sentence about this paper.
_DOES = re.compile(
    r"\b(we|this (?:work|paper|study|survey|article|report)|here,? we|paper) (?:\w+ ){0,2}?"
    r"(propose|introduce|present|develop|prove|build|design|release|describe|derive|construct|formulate|create|"
    r"argue|investigate|solve|study|studie)[sd]?\b", re.I)
_ABOUT = re.compile(
    r"\b(here,? we|in this (work|paper|study|article|letter|report)|"
    r"this (work|paper|study|survey|article|review|report) \w+s|"
    r"we (propose|introduce|present|show|demonstrate|develop|find|prove|study|investigate|report|describe|derive|"
    r"establish|design|build|explore|address|analy[sz]e|construct|consider|release|train|argue|formulate|formalize|"
    r"conduct|evaluate|examine|revisit|create|solve|call)(?:d|ed)?)\b", re.I)
_OURS = re.compile(r"\bwe \w+", re.I)
# Openings that set the scene, or lean on a sentence the row does not show.
_SCENE = re.compile(
    r"^(however|yet|but|existing|current|despite|although|while|recent|these|such|it |they )", re.I)
# Openings that add length and no meaning once the sentence stands alone.
_LEAD_IN = re.compile(
    r"^(?:(?:in|with) this (?:work|paper|study|article|letter|report)|to (?:this|that) end|"
    r"to (?:address|tackle|overcome|solve|mitigate|bridge|fill|close|remedy|resolve) (?:this|these|the|that|such) "
    r"(?:\w+ ){0,2}?(?:issues?|gaps?|challenges?|problems?|limitations?|shortcomings?)|"
    r"to (?:address|tackle|overcome|solve|mitigate|remedy|resolve) (?:this|these|that)(?=,)|"
    r"here|therefore|thus|hence|specifically|motivated by this|inspired by this),?\s+(?=(?:we|this) )", re.I)

_LONG_WORDS, _SHORT_WORDS = 38, 12


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    out, start = [], 0
    for m in _STOP_AT.finditer(text):
        if not _ABBREV_END.search(text[start:m.end()]):
            out.append(text[start:m.end()].strip())
            start = m.end()
    out.append(text[start:].strip())
    return [s for s in out if s]


def _words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS]


def key_sentence(title: str, abstract: str) -> str:
    """The sentence of `abstract` that best says what the paper does, or "".

    Some stored abstracts are cut short (PHASE7). A half sentence is never
    shown, and when the part that says what the paper does was cut off, neither
    is the background before it: that would pass for the paper's point.
    """
    found = sentences(abstract)
    if found and not re.search(r"[.!?][\"'”)\]]*$", found[-1]):
        found.pop()
        if not any(_OURS.search(s) or _ABOUT.search(s) for s in found):
            return ""
    if not found:
        return ""
    in_title = set(_words(title or ""))
    counts = Counter(_words(abstract))
    named = re.match(r"([\w\-+. ]{2,30}):", title or "")     # "LeakScale: ..." names its own system
    name = named.group(1).lower() if named else ""

    def score(i: int, s: str) -> float:
        words, length = set(_words(s)), len(s.split())
        return (1.5 * bool(_DOES.search(s))
                + 1.0 * bool(_ABOUT.search(s))
                + 1.0 * len(in_title & words) / max(1, len(in_title))
                + 0.5 * sum(counts[w] for w in words) / max(1, len(words)) / 3
                + 1.0 * bool(name and name in s.lower())
                - 0.5 * i / len(found)
                - 0.5 * max(0, length - _LONG_WORDS) / 10
                - 1.0 * max(0, _SHORT_WORDS - length) / 6
                - 1.0 * bool(_SCENE.match(s)))

    best = max(range(len(found)), key=lambda i: (score(i, found[i]), -i))
    line = _without_name(_LEAD_IN.sub("", found[best]), title or "")
    return line[:1].upper() + line[1:]


_NAMES_ITSELF = re.compile(
    r"^we (?:introduce|present|propose|develop|describe|release) (?:\\\w+\{)?([\w\-+.]{2,30}(?: [\w\-+.]{1,20}){0,2})\}?(?: \([^()]{1,80}\))?, "
    r"(?=(?:a|an|the|our|one) )", re.I)


def _without_name(line: str, title: str) -> str:
    """"We introduce SigLIP 2, a family of ..." under the title "SigLIP 2: ..."
    becomes "A family of ...": the title already said the name."""
    m = _NAMES_ITSELF.match(line)
    if not m or m.group(1).lower() not in title.lower():
        return line
    rest = line[m.end():]
    return rest if len(rest.split()) >= 8 else line


_TEX_SYMBOLS = {
    "approx": "≈", "sim": "~", "times": "×", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "pm": "±", "to": "→",
    "rightarrow": "→", "infty": "∞", "cdot": "·", "ldots": "…", "dots": "…", "neq": "≠", "in": "∈",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "lambda": "λ",
    "mu": "μ", "nu": "ν", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "chi": "χ", "psi": "ψ",
    "omega": "ω", "theta": "θ", "eta": "η", "kappa": "κ", "zeta": "ζ", "Delta": "Δ", "Gamma": "Γ", "Lambda": "Λ",
    "Omega": "Ω", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Theta": "Θ", "Pi": "Π", "ell": "ℓ",
}
_MONEY = "\ue000"                                                # stands in for a literal dollar sign


def untex(text: str) -> str:
    """Simple inline LaTeX as plain characters: "$\\approx 10\\%$" -> "≈ 10%".

    The feed does not load the maths renderer (the paper page does).
    templates_env.plaintex does most of it but spells symbols out ("approx 10%"),
    which is hard to scan in a one-line summary, so they are swapped first.
    """
    text = " ".join((text or "").split())
    if not any(c in text for c in ("$", "\\", "``", "~")):
        return text
    from app.templates_env import plaintex
    out = text.replace("``", "“").replace("''", "”").replace("\\$", _MONEY)
    out = re.sub(r"\\(?:left|right|big|Big|displaystyle)(?![A-Za-z])", "", out)
    out = re.sub(r"\\[()\[\]]", "", out)                        # \( x \) as well as $x$
    out = re.sub(r"\\[,;:!~ ]|\\quad(?![A-Za-z])", " ", out)
    out = re.sub(r"\\([A-Za-z]+)", lambda m: _TEX_SYMBOLS.get(m.group(1), m.group(0)), out)
    out = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", out)
    out = re.sub(r"\\([%&#_])", r"\1", out)
    out = re.sub(r"\{\\(?:it|em|bf|rm|sf|tt|sc)\s+([^{}]*)\}|\{\\([A-Za-z]+)\}", lambda m: m.group(1) or m.group(2), out)
    out = re.sub(r"(?<=\w)~(?=\w)", " ", plaintex(plaintex(out)))     # "248~keV": a space that does not break
    return re.sub(r"\s+", " ", out).replace(_MONEY, "$").strip()


# ── Why it is here ───────────────────────────────────────────────────────────

_AREA_KEYS = list(CATEGORY_GROUPS)
_HOW = {"saved": "because you saved", "asked": "because you asked about", "opened": "because you opened"}


def _area(paper: dict) -> tuple[str, int]:
    """The area a starter paper belongs to, by its main arXiv category."""
    codes = (paper.get("arxiv_categories") or paper.get("category") or "").split()
    for code in codes:
        for i, key in enumerate(_AREA_KEYS):
            if code in CATEGORY_GROUPS[key]["arxiv"]:
                return CATEGORY_GROUPS[key]["name"], cluster_tone(i)
    return "", -1


def reason(paper: dict) -> dict | None:
    """Why `paper` is in the feed, or None when there is nothing true to say.

    `because` is set by the clustered tier only: the closest of the reader's
    own papers and what they did with it. A paper is never "because you saved"
    something the reader only opened.
    """
    source = paper.get("candidate_source") or ""
    because = paper.get("because") or {}
    if source == "exploration":
        return {"label": "Something different", "key": "explore", "tone": -1, "title": "",
                "text": "from an area you picked" if paper.get("explore_area") else "a step away from what you save"}
    if source == "short_term_supplement":
        return {"label": "Your recent reading", "key": "recent", "tone": -1, "title": because.get("title", ""),
                "text": "close to" if because else "close to what you read last"}
    if paper.get("cluster_label"):
        label, tone = paper["cluster_label"], paper.get("cluster_tone", -1)
        if because:
            return {"label": label, "key": label, "tone": tone, "title": because["title"],
                    "text": _HOW.get(because.get("how"), "close to")}
        return {"label": label, "key": label, "tone": tone, "title": "", "text": "one of your interests"}
    if source in ("ewma_longterm", "qdrant_recommend") or source.startswith("cluster_"):
        return {"label": "Your library", "key": "library", "tone": -1, "title": "",
                "text": "similar to papers you saved"}
    if source in ("trending_category_fallback", "trending_default_fallback"):
        area, tone = _area(paper)
        picked = source == "trending_category_fallback"
        return {"label": area or "To start with", "key": area, "tone": tone, "title": "",
                # The feed's first line already says these are to start with.
                "text": "from an area you picked" if picked and area else ""}
    return None


_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def first_month(paper: dict) -> str:
    """"Jul 2026": when the paper first appeared, read from its arXiv ID. The
    stored date is the latest revision's, which makes old papers look new."""
    ym = pub_year_month(str(paper.get("arxiv_id") or ""))
    if ym:
        return f"{_MONTHS[ym[1] - 1]} {ym[0]}"
    return str(paper.get("year") or "")


def people(paper: dict) -> str:
    """"Ada Lin, Bo Reyes, Cy Wu +4"."""
    raw = paper.get("authors") or []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = raw.split(", ")
    names = [str(n).strip() for n in raw if str(n).strip()] if isinstance(raw, list) else []
    return ", ".join(names[:3]) + (f" +{len(names) - 3}" if len(names) > 3 else "")


def dress(papers: list[dict]) -> list[dict]:
    out = []
    for p in papers:
        why = reason(p)
        if why:
            why["title"] = untex(why["title"])
        takeaway = p.get("card_takeaway") or ""
        line = takeaway or untex(key_sentence(p.get("title") or "", p.get("abstract") or ""))
        plain = "" if line else p.get("card_plain") or ""      # the abstract was cut before its point
        out.append({**p, "row_reason": why, "row_when": first_month(p), "row_title": untex(p.get("title") or ""),
                    "row_people": people(p), "row_ai": bool(takeaway or plain),
                    "row_line": line or plain})
    return out
