"""
Rising topics in Hugging Face Daily Papers: the /trending page and the topic line
on the shelf's cards (doc 06 changelog, 2026-10-24).

Once a day, the last WEEKS weeks of Daily Papers that scripts/daily_refresh.py
stored in Turso are grouped into K topics the way a reader's saves are grouped
into interests (CLAUDE.md §3.3: Ward on L2-normalised BGE-M3 vectors, medoids,
Hungarian-matched ids), and each topic's share of every week's list is followed.

What counts as a trend, measured on 26 weeks (5,198 papers, 24 Oct 2026):

  * Not "the last 4 weeks against the rest". At 40 topics, 5 moved by two
    standard errors where shuffled weeks give 1.7 on average and up to 4.
  * A 26-week trend line does hold up: the slope of each topic's weekly share,
    against the same slope with every paper's week shuffled (PERMUTATIONS
    times, weekly totals kept), Benjamini-Hochberg across topics, q < Q_MAX.
    Four topics passed at both 24 and 40 topics.
  * Shares, never counts: the lists ran from 101 to 404 papers a week.

A topic is named by a phrase from its papers' titles, Hugging Face keywords and
summaries, chosen for being common inside it and rare outside it. The name must
appear in NAME_COVERAGE of its papers or the topic gets none: Hugging Face's
own top keywords covered a median 21% of a topic, and one topic that passed the
test was a mix whose best phrase ("benchmark") covered 25%. The name shown must
read as a noun phrase, never a bare verb or adjective (name_topic: "Embodied" ->
"Embodied Agents", "Evaluate" -> "Evaluation", 6 Dec 2026). No model writes the
names (doc 06 defers LLM cluster summaries to Phase 8).

Switch TRENDING_PAGE (app/features.py): off does nothing, shadow computes the
topics and shows nothing, preview shows the page and the topic line to the owner,
on shows everyone.
"""
from __future__ import annotations

import asyncio
import math
import os
import re
from collections import Counter
from datetime import date as Date, datetime, timedelta, timezone

import numpy as np
from scipy.cluster.hierarchy import fcluster, ward
from scipy.spatial.distance import squareform

from app import features, qdrant_svc, turso_svc
from app.recommend.clustering import InterestCluster, _find_medoid, stabilize_cluster_ids

SWITCH = "TRENDING_PAGE"
K = 24                      # topics; 24 and 40 found the same trends
WEEKS = 26
EDGE_WEEKS = 4              # the "from" and "to" shares average this many weeks
PERMUTATIONS = 2000
Q_MAX = 0.05
NAME_COVERAGE = 0.30
ALSO_TERMS = 3
MIN_PAPERS = 500            # fewer stored papers than this and nothing is computed
TOP_PAPERS = 3
BEST_PAPERS = 10            # a topic's own page lists this many of its most upvoted
VECTOR_BATCH = 500

_state: dict = {"topics": [], "topic_of": {}, "computed_at": None, "papers": 0,
                "weeks": 0, "first_week": None, "error": None, "scheduler": "off"}
_task: asyncio.Task | None = None


def _refresh_seconds() -> int:
    return max(3600, int(os.getenv("TRENDING_TOPICS_REFRESH_S", "86400")))


# ── Names (pure) ─────────────────────────────────────────────────────────────

# A phrase never starts or ends with one of these.
_FUNCTION = set("""a an the of for and or to in on with via from by is are be we our us using use toward
towards beyond through into its their this that these those as at can how what when which while without
under over across between new novel approach approaches method methods framework frameworks paper
propose proposed show shows study more less than not no yes do does vs""".split())
# Too general to name a topic: a phrase made only of these is skipped ("large
# language models"), though one may sit inside a longer name ("world models").
_GENERIC = set("""model models learning large language llm llms data based training task tasks performance
results system systems agent agents ai deep neural network networks generation multimodal benchmark
benchmarks evaluation dataset datasets reasoning foundation technical report""".split())
_WORD = re.compile(r"[a-z][a-z0-9\-]+")
_SEGMENT = re.compile(r"[|.;:,()\[\]!?]")

# A name must read as a research topic, a noun phrase. On 6 Dec the namer
# showed "Embodied", "Looped" (adjectives) and "Evaluate" (a verb). Words below
# are never a name alone, and a longer phrase never ends on one: no tagger is
# installed, so these are a short list plus suffixes (_is_modifier). Last words
# are made singular by phrases(), so "-ous" shows as "-ou" ("dexterou").
_ADJECTIVES = set("""interactive autoregressive generative agentic physical robotic spatial visual temporal
efficient recursive sparse linear egocentric general generalist human neural latent adaptive robust causal
discrete parallel speculative synthetic scientific semantic symbolic autonomous conversational collaborative
open deep large small long short fast better global local dynamic static hybrid multilingual private secure
safe hierarchical contrastive implicit explicit reliable faithful trustworthy harmful proactive dense compact
lightweight native universal digital mobile social medical clinical financial legal mathematical geometric
real-world real-time open-source open-ended end-to-end vision-language vision-language-action text-to-image
text-to-video image-to-video audio-visual multi-agent multi-turn multi-modal cross-modal omni-modal""".split())
_VERBS = set("""evaluate improve reveal enable generate learn train scale align detect predict understand
reason plan edit compress distill quantize translate explain optimize boost accelerate unlock achieve
rethink revisit measure benchmark probe make let help""".split())
# Gerunds that name a field ("Planning"), and so may stand alone.
_GERUNDS = set("""planning rendering programming pruning scheduling clustering fine-tuning prompting
red-teaming watermarking captioning tracking grounding benchmarking""".split())
# A rejected verb's own noun: the topic is about that ("Evaluate" -> "Evaluation").
_NOUN_OF = {"evaluate": "evaluation", "evaluating": "evaluation", "align": "alignment",
            "aligning": "alignment", "detect": "detection", "predict": "prediction", "compress": "compression",
            "distill": "distillation", "quantize": "quantization", "translate": "translation",
            "explain": "explanation", "optimize": "optimization", "retrieve": "retrieval", "plan": "planning",
            "edit": "editing"}
_ADJ_SUFFIXES = ("ous", "ou", "able", "ible", "ly")
_IVE_NOUNS = {"objective", "archive", "initiative", "directive", "alternative", "incentive", "narrative",
              "perspective"}
# The last part of a hyphenated modifier ("on-policy", "long-context", "token-level").
_HYPHEN_MODIFIER = set("""level free aware based shot step grained scale time horizon context policy duplex
modal end source ended wise centric agnostic specific efficient intensive oriented language action""".split())
_HYPHEN_PREFIX = {"on", "off", "multi", "full", "real", "open", "high", "low", "zero", "few", "fine", "non"}

# A one-word name ending so is a mass noun and stays singular when shown.
_MASS_SUFFIXES = ("tion", "sion", "ment", "ness", "ance", "ence", "ity", "ing")

NAME_LONGER_BAR = 0.20     # a longer phrase replacing a noun must cover this much of the topic
NAME_MODIFIER_BAR = 0.10    # ... and one completing an adjective or verb ("embodied" -> "embodied agent")
NAME_MULTIWORD_RATIO = 0.9  # a 2-3 word phrase this nearly as distinctive beats a single word
NAME_FRAGMENT_RATIO = 0.85  # "looped language" in nearly every paper with "looped language model" is that


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("sses"):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def phrases(text: str) -> set[str]:
    """Every 1- to 3-word phrase of `text` a topic could be named by, last word
    made singular. Phrases never cross a field or a clause."""
    out = set()
    for segment in _SEGMENT.split(text.lower()):
        words = _WORD.findall(segment)
        for n in (1, 2, 3):
            for i in range(len(words) - n + 1):
                gram = words[i:i + n]
                if gram[0] in _FUNCTION or gram[-1] in _FUNCTION or all(g in _GENERIC for g in gram):
                    continue
                out.add(" ".join(gram[:-1] + [_singular(gram[-1])]))
    return out


def paper_text(p: dict) -> str:
    return " | ".join([p.get("title") or "", " | ".join(p.get("keywords") or []), p.get("summary") or ""])


def _is_modifier(word: str) -> bool:
    """A word that is a verb or an adjective here, never a topic by itself."""
    if word in _GERUNDS:
        return False
    if word in _ADJECTIVES or word in _VERBS or word in _NOUN_OF:
        return True
    if "-" in word:
        first, *_, last = word.split("-")
        return first in _HYPHEN_PREFIX or last in _HYPHEN_MODIFIER or last.endswith(("ed", "ing"))
    if word.endswith("ing") or (word.endswith("ed") and not word.endswith("eed")):
        return True
    if word.endswith("ive") and word not in _IVE_NOUNS:
        return True
    if word.endswith(("aly", "ily", "ply", "bly", "oly")):     # anomaly, family, assembly
        return False
    return word.endswith(_ADJ_SUFFIXES)


def _verb_form(word: str) -> bool:
    """`word` is one of _VERBS, perhaps inflected ("evaluates", "improved", "revealing")."""
    for suffix in ("", "s", "es", "d", "ed", "ing"):
        if suffix and not word.endswith(suffix):
            continue
        stem = word[:len(word) - len(suffix)] if suffix else word
        if stem in _VERBS or stem + "e" in _VERBS:
            return True
    return False


def _reads_as_name(phrase: str) -> bool:
    """A noun phrase: a single word that is no modifier, or 2-3 words that
    neither start with a verb ("improves diffusion") nor end on a modifier
    ("learning with verifiable"). A longer phrase may end in "-ing" ("motion
    planning", "reinforcement learning") unless it follows a function word."""
    words = phrase.split()
    if len(words) == 1:
        return not _is_modifier(phrase)
    if _verb_form(words[0]):
        return False
    last = words[-1]
    if last.endswith("ing"):
        return words[-2] not in _FUNCTION
    return not _is_modifier(last)


def _contains(longer: str, shorter: str) -> bool:
    a, b = longer.split(), shorter.split()
    return len(a) > len(b) and any(a[i:i + len(b)] == b for i in range(len(a) - len(b) + 1))


def name_topic(members: list[set[str]], df: Counter, n_all: int) -> tuple[str | None, float, list[str]]:
    """(name, the share of members carrying it, up to ALSO_TERMS other phrases).

    A topic is named only when some phrase is carried by NAME_COVERAGE of it.
    The name is then the most distinctive such phrase that reads as a noun
    phrase (_reads_as_name), taking, in this order:

      * a 2-3 word phrase that NAME_COVERAGE carries and that is nearly as
        distinctive (NAME_MULTIWORD_RATIO) in place of a single word: "reward"
        -> "reinforcement learning";
      * for a single word, the most distinctive longer phrase containing it
        that NAME_LONGER_BAR of the topic carries ("world" -> "world model"),
        or NAME_MODIFIER_BAR when the word is an adjective or verb ("looped"
        -> "looped transformer", "embodied" -> "embodied agent");
      * a verb's own noun ("evaluate" -> "evaluation");
      * else the next phrase. None reads as a name: the best 2-3 word phrase
        NAME_MODIFIER_BAR carries, or no name.

    A phrase nearly every carrier of which carries a longer phrase containing
    it stands for that phrase ("world action" -> "world action model"). An
    unnamed topic is left out of anything a reader sees."""
    size = len(members)
    counts = Counter(g for m in members for g in m)
    cands = []
    for g, c in counts.items():
        cov = c / size
        lift = cov / (df[g] / n_all)
        if c >= 8 and lift >= 5:
            cands.append((cov * math.log(lift), g, cov))
    cands.sort(reverse=True)
    named = [(sc, g, cov) for sc, g, cov in cands if cov >= NAME_COVERAGE]
    if not named:
        return None, max((cov for _s, _g, cov in cands), default=0.0), []

    def whole(g: str, cov: float) -> tuple[str, float]:
        """`g`, or the longer phrase it is a fragment of."""
        longer = [(c2, h) for _s, h, c2 in cands if _contains(h, g) and c2 >= cov * NAME_FRAGMENT_RATIO]
        return (max(longer)[1], max(longer)[0]) if longer else (g, cov)

    score = {g: s for s, g, _c in cands}

    def phrases_with(word: str, bar: float) -> list[tuple[float, str, float]]:
        out = []
        for _s, g, c2 in cands:
            if " " in g and word in g.split() and c2 >= bar:
                g, c2 = whole(g, c2)
                if _reads_as_name(g):
                    out.append((score[g], g, c2))
        return out

    name = None
    for sc, g, cov in named:
        if " " in g:
            g, cov = whole(g, cov)
            if _reads_as_name(g):
                name = (g, cov)
                break
            continue
        multi = [(s2, *whole(h, c2)) for s2, h, c2 in named if " " in h and s2 >= sc * NAME_MULTIWORD_RATIO]
        multi = [m for m in multi if _reads_as_name(m[1])]
        if multi:
            name = max(multi)[1:]
            break
        modifier = _is_modifier(g)
        longer = phrases_with(g, NAME_MODIFIER_BAR if modifier else max(NAME_LONGER_BAR, cov * 0.35))
        if longer:
            name = max(longer)[1:]
            break
        if not modifier:
            name = (g, cov)
            break
        if g in _NOUN_OF:
            name = (_NOUN_OF[g], cov)
            break
    if name is None:
        fallback = [(s, *whole(g, c)) for s, g, c in cands if " " in g and c >= NAME_MODIFIER_BAR]
        fallback = [f for f in fallback if _reads_as_name(f[1])]
        if not fallback:
            return None, named[0][2], []
        name = max(fallback)[1:]
    name, cov = name
    also = []
    for _s, g, c2 in cands:
        if len(also) == ALSO_TERMS:
            break
        if c2 < 0.12:
            continue
        g = whole(g, c2)[0]
        if _reads_as_name(g) and not any(g in t or t in g for t in [name] + also):
            also.append(g)
    return name, cov, also


def display_name(phrase: str, titles: list[str]) -> str:
    """The phrase as titles write it most often ("Vision-Language-Action
    Models"), plural when titles say it so; sentence case otherwise."""
    head, _, last = phrase.rpartition(" ")
    stem = last[:-1] if last.endswith("y") else last
    pat = re.compile(r"\b" + re.escape(head + " " if head else "") + re.escape(stem) + r"(?:y|ies|s|es)?\b",
                     re.IGNORECASE)
    forms = Counter(m.group(0) for t in titles for m in pat.finditer(t))
    if not forms:
        return phrase[:1].upper() + phrase[1:]
    # A topic reads as a plural ("Robots"). A one-word name takes it when titles
    # use it a tenth as often as the commonest form: "robot" is mostly an
    # adjective there (70 to 12 on 24 Oct), while "memories" (7 to 220) is not
    # how the field names its topic. A longer name needs half as often.
    top, n = forms.most_common(1)[0]
    if " " not in phrase and phrase.endswith(_MASS_SUFFIXES):    # "Evaluation", never "Evaluations"
        singular = [(c, f) for f, c in forms.items() if f.lower() == phrase]
        form = max(singular)[1] if singular else phrase
        return form[:1].upper() + form[1:]
    floor = max(1, math.ceil(n / 10)) if " " not in phrase else (n + 1) // 2
    plural = [(c, f) for f, c in forms.items() if f.lower() != phrase and f.lower().endswith("s") and c >= floor]
    form = max(plural)[1] if plural else top
    return form[:1].upper() + form[1:]


# ── Trend test (pure) ────────────────────────────────────────────────────────

def _slopes(counts: np.ndarray) -> np.ndarray:
    """Each topic's weekly share trend, in share points per 4 weeks."""
    shares = counts / counts.sum(0, keepdims=True)
    x = np.arange(counts.shape[1]) - (counts.shape[1] - 1) / 2
    return (shares * x).sum(1) / (x * x).sum() * 4


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    q = np.empty_like(p, dtype=float)
    running = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        running = min(running, p[i] * len(p) / rank)
        q[i] = running
    return q


def trend_test(topic: np.ndarray, week: np.ndarray, k: int, w: int,
               permutations: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(weekly counts k x w, slopes, q values) for papers labelled `topic` (0..k-1)
    listed in `week` (0..w-1). Every week must hold at least one paper."""
    counts = np.bincount(topic * w + week, minlength=k * w).reshape(k, w).astype(float)
    observed = _slopes(counts)
    rng = np.random.default_rng(seed)
    beat = np.zeros(k)
    for _ in range(permutations):
        shuffled = np.bincount(topic * w + rng.permutation(week), minlength=k * w).reshape(k, w)
        beat += np.abs(_slopes(shuffled.astype(float))) >= np.abs(observed)
    p = (beat + 1) / (permutations + 1)
    return counts, observed, benjamini_hochberg(p)


# ── One computation (pure) ───────────────────────────────────────────────────

def week_index(listed_on: str, first_monday: Date) -> int:
    return (Date.fromisoformat(listed_on) - first_monday).days // 7


def compute(rows: list[dict], vectors: dict, previous: list[dict] | None = None,
            k: int | None = None, permutations: int | None = None) -> dict:
    """Topics from stored Daily Papers `rows` (turso_svc.fetch_hf_daily) and their
    `vectors`. `previous` topics, when given, lend their ids to the matching new
    ones (Hungarian on medoids, as for a reader's interests)."""
    k, permutations = k or K, permutations or PERMUTATIONS
    rows = [r for r in rows if vectors.get(r["arxiv_id"]) is not None]
    if len(rows) < MIN_PAPERS:
        raise ValueError(f"only {len(rows)} papers with vectors")
    newest = max(Date.fromisoformat(r["listed_on"]) for r in rows)
    first_monday = newest - timedelta(days=newest.weekday() + 7 * (WEEKS - 1))
    rows = [r for r in rows if Date.fromisoformat(r["listed_on"]) >= first_monday]
    weeks = np.array([week_index(r["listed_on"], first_monday) for r in rows])
    held = sorted(set(weeks.tolist()))                 # drop weeks with no list at all
    remap = {wk: i for i, wk in enumerate(held)}
    weeks = np.array([remap[wk] for wk in weeks])
    w = len(held)

    X = np.stack([np.asarray(vectors[r["arxiv_id"]], dtype=np.float32) for r in rows])
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-10
    # Euclidean distances of unit vectors from one matrix product, not pdist's loop.
    D = np.sqrt(np.clip(2 - 2 * (X @ X.T), 0, None)).astype(np.float64)
    np.fill_diagonal(D, 0)
    labels = fcluster(ward(squareform(D, checks=False)), k, criterion="maxclust") - 1
    k = int(labels.max()) + 1

    counts, slopes, q = trend_test(labels, weeks, k, w, permutations)
    shares = counts / counts.sum(0, keepdims=True)
    texts = [phrases(paper_text(r)) for r in rows]
    df = Counter(g for t in texts for g in t)

    clusters, topics = [], []
    for t in range(k):
        idx = np.flatnonzero(labels == t)
        members = [rows[i] for i in idx]
        name, coverage, also = name_topic([texts[i] for i in idx], df, len(rows))
        medoid = idx[_find_medoid(X[idx], X[idx].mean(0))]
        clusters.append(InterestCluster(cluster_idx=t, medoid_paper_id=rows[medoid]["arxiv_id"],
                                        medoid_embedding=X[medoid], paper_ids=[r["arxiv_id"] for r in members],
                                        importance=float(len(idx))))
        best = sorted(members, key=lambda r: (-r["upvotes"], r["arxiv_id"]))[:BEST_PAPERS]
        top = best[:TOP_PAPERS]
        rolling = [float(shares[t, max(0, i - EDGE_WEEKS + 1):i + 1].mean()) for i in range(w)]
        topics.append({
            "name": display_name(name, [r["title"] for r in members]) if name else None,
            "also": also,
            "coverage": round(coverage, 3), "papers": len(idx),
            "slope": float(slopes[t]), "q": float(q[t]),
            "from_share": float(shares[t, :EDGE_WEEKS].mean()), "to_share": float(shares[t, -EDGE_WEEKS:].mean()),
            "rolling": rolling,
            "top": [{"arxiv_id": r["arxiv_id"], "title": r["title"], "upvotes": r["upvotes"]} for r in top],
            "best": [{"arxiv_id": r["arxiv_id"], "title": r["title"], "upvotes": r["upvotes"],
                      "listed_on": r["listed_on"]} for r in best]})

    stable = stabilize_cluster_ids(clusters, previous_clusters(previous)) if previous else clusters
    for c, topic in zip(stable, topics):
        topic["id"] = c.cluster_idx
        topic["medoid_paper_id"] = c.medoid_paper_id
        topic["_medoid"] = c.medoid_embedding
    disambiguate(topics)
    assign_slugs(topics)
    topic_of = {r["arxiv_id"]: topics[t]["id"] for r, t in zip(rows, labels)}
    return {"topics": topics, "topic_of": topic_of, "papers": len(rows), "weeks": w,
            "first_week": first_monday.isoformat()}


def disambiguate(topics: list[dict]) -> None:
    """Two topics the namer called the same thing: the bigger keeps the name,
    each other one adds its own most distinctive other phrase, "World Models
    (video generation)". Seen live on 6 Dec: two "World Models" in one list.
    A topic with no other phrase keeps the bare name (its slug still differs)."""
    seen: set[str] = set()
    for t in sorted(topics, key=lambda t: (-t["papers"], t.get("id", 0))):
        name = t.get("name")
        if not name:
            continue
        key = name.lower()
        if key in seen:
            extra = next((g for g in t.get("also") or [] if g.lower() not in key), None)
            if extra:
                t["name"] = f"{name} ({extra})"
        seen.add(t["name"].lower())


def slugify(name: str) -> str:
    """"Vision-Language-Action Models" -> "vision-language-action-models"."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def assign_slugs(topics: list[dict]) -> None:
    """Give every named topic a `slug` for its address, from its name: an
    address survives a restart or a regrouping as long as the name does,
    where the numeric id does not (ids are matched only against the previous
    run in memory). Two topics with one name: the bigger keeps the plain slug,
    the other takes "-2". Unnamed topics get None."""
    taken: set[str] = set()
    for t in sorted(topics, key=lambda t: (-t["papers"], t.get("id", 0))):
        if not t.get("name"):
            t["slug"] = None
            continue
        base = slugify(t["name"]) or "topic"
        if base.isdigit():                 # a digits-only address is read as an old numeric id
            base = f"topic-{base}"
        slug, n = base, 2
        while slug in taken:
            slug, n = f"{base}-{n}", n + 1
        taken.add(slug)
        t["slug"] = slug


def previous_clusters(topics: list[dict]) -> list[InterestCluster]:
    return [InterestCluster(cluster_idx=t["id"], medoid_paper_id=t["medoid_paper_id"],
                            medoid_embedding=t["_medoid"], paper_ids=[], importance=t["papers"])
            for t in topics if t.get("_medoid") is not None]


# ── What the pages read ──────────────────────────────────────────────────────

def is_trend(t: dict) -> bool:
    return t["name"] is not None and t["q"] < Q_MAX


def rising() -> list[dict]:
    return sorted((t for t in _state["topics"] if is_trend(t) and t["slope"] > 0), key=lambda t: -t["slope"])


def cooling() -> list[dict]:
    return sorted((t for t in _state["topics"] if is_trend(t) and t["slope"] < 0), key=lambda t: t["slope"])


def steady() -> list[dict]:
    """Named topics with no trend the test can stand behind, biggest share first.
    Shown as "steady": real groups of papers, with no claim that they move."""
    return sorted((t for t in _state["topics"] if t["name"] is not None and not is_trend(t)),
                  key=lambda t: -t["to_share"])


def label(t: dict) -> str:
    """"rising", "cooling" or "steady": what the page may say about a named topic."""
    if not is_trend(t):
        return "steady"
    return "rising" if t["slope"] > 0 else "cooling"


def get(topic_id: int) -> dict | None:
    """A named topic by id, or None (unnamed topics are never shown)."""
    return next((t for t in _state["topics"] if t["id"] == topic_id and t["name"] is not None), None)


def by_slug(slug: str) -> dict | None:
    """A named topic by its address, or None."""
    return next((t for t in _state["topics"] if t.get("slug") == slug and t["name"] is not None), None)


def path(t: dict) -> str:
    """A topic page's one address: by slug, by id only for a topic without one."""
    return f"/trending/topics/{t.get('slug') or t['id']}"


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-10)


def related(topic: dict, n: int = 4) -> list[dict]:
    """The named topics nearest to `topic` by meaning (their middle papers)."""
    if topic.get("_medoid") is None:
        return []
    me = _unit(topic["_medoid"])
    others = [(float(_unit(t["_medoid"]) @ me), t) for t in _state["topics"]
              if t["id"] != topic["id"] and t["name"] is not None and t.get("_medoid") is not None]
    return [t for _s, t in sorted(others, key=lambda x: -x[0])[:n]]


def nearest(vector) -> dict | None:
    """The topic whose middle paper is closest to `vector`, named or not.

    Labels a paper the daily grouping has not seen (listed since, or never on
    the lists) without grouping again: 24 dot products. Ward groups are not
    exactly the regions around their middle papers, so this is the best guess
    for one paper, not a re-run of the grouping."""
    meds = [t for t in _state["topics"] if t.get("_medoid") is not None]
    if vector is None or not meds:
        return None
    v = _unit(vector)
    return max(meds, key=lambda t: float(_unit(t["_medoid"]) @ v))


def topic_of(arxiv_id: str, vector=None) -> int | None:
    """The topic id of a paper: from the daily grouping, else its nearest topic."""
    tid = _state["topic_of"].get(arxiv_id)
    if tid is not None:
        return tid
    t = nearest(vector)
    return t["id"] if t else None


def topic_line(arxiv_id: str) -> dict | None:
    """The rising topic a paper belongs to, for the card's topic line, or None."""
    tid = _state["topic_of"].get(arxiv_id)
    for t in rising():
        if t["id"] == tid:
            return {"id": t["id"], "slug": t.get("slug"), "name": t["name"], "from": t["from_share"], "to": t["to_share"],
                    "since": _state["first_week"]}
    return None


def coverage() -> dict:
    """What the topics were computed from, for the page's footnote."""
    return {"first_week": _state["first_week"], "weeks": _state["weeks"], "papers": _state["papers"],
            "computed_at": _state["computed_at"], "failed": bool(_state["error"])}


def stats() -> dict:
    return {"switch": features.mode(SWITCH), "scheduler": _state["scheduler"], "papers": _state["papers"],
            "weeks": _state["weeks"], "topics": len(_state["topics"]), "rising": len(rising()),
            "cooling": len(cooling()), "computed_at": _state["computed_at"], "error": _state["error"]}


# ── Refresh ──────────────────────────────────────────────────────────────────

async def refresh(today: Date | None = None) -> dict:
    """Recompute from Turso and Qdrant; on any failure the last topics stay."""
    today = today or datetime.now(timezone.utc).date()
    since = (today - timedelta(weeks=WEEKS + 1)).isoformat()
    rows = await turso_svc.fetch_hf_daily(since)
    ids = [r["arxiv_id"] for r in rows]
    vectors: dict = {}
    for i in range(0, len(ids), VECTOR_BATCH):
        vectors.update(await qdrant_svc.get_paper_vectors(ids[i:i + VECTOR_BATCH], remember=False))
    result = await asyncio.to_thread(compute, rows, vectors, _state["topics"] or None)
    _state.update(result, error=None, computed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    # Each day's list, for the dated daily pages (/day/<date>, app/daily_pages.py).
    days: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("listed_on"):
            days.setdefault(r["listed_on"][:10], []).append(
                {"arxiv_id": r["arxiv_id"], "title": r.get("title") or r["arxiv_id"],
                 "summary": r.get("summary") or "", "upvotes": int(r.get("upvotes") or 0),
                 "github": r.get("github_repo") or "", "stars": int(r.get("github_stars") or 0)})
    _state["days"] = days
    print(f"[trending_topics] {result['papers']} papers, {len(result['topics'])} topics, "
          f"{len(rising())} rising, {len(cooling())} cooling")
    # This month's report (/trending/<yyyy-mm>) is this computation.
    from app import trend_reports
    await trend_reports.record()
    # /trending shows the moving topics' top papers with their figures.
    from app import trending_shelf
    await trending_shelf.warm_figures([p["arxiv_id"] for t in rising() + cooling() for p in t["top"]])
    return stats()


async def _loop() -> None:
    while True:
        try:
            await refresh()
            _state["scheduler"] = "running"
        except Exception as e:  # keep the last good topics; try again next round
            _state["error"] = f"{type(e).__name__}: {e}"[:200]
            print(f"[trending_topics] refresh failed: {_state['error']}")
        await asyncio.sleep(_refresh_seconds())


async def start() -> None:
    global _task
    if not features.active(SWITCH) or _task is not None:
        return
    _state["scheduler"] = "starting"
    _task = asyncio.create_task(_loop(), name="trending-topics")


async def stop() -> None:
    global _task
    if _task is not None:
        _task.cancel()
        try:
            await _task
        except (asyncio.CancelledError, Exception):
            pass
    _task = None
