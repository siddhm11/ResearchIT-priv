"""ResearchIT agent search vs the arXiv API (as arxiv-mcp-server calls it).

Known-answer queries (LitSearch + synthetic) from the embedding-eval cache.
A fixed-seed stratified sample of 300 is run against both systems; each
system's raw answers go to its own JSONL so runs can resume.

    python scripts/agent_eval/search_vs_arxiv.py sample
    python scripts/agent_eval/search_vs_arxiv.py arxiv
    python scripts/agent_eval/search_vs_arxiv.py researchit   # refuses until the capacity flag exists
    python scripts/agent_eval/search_vs_arxiv.py presence     # gold ids of ResearchIT misses -> /v1/papers
    python scripts/agent_eval/search_vs_arxiv.py report

arXiv side reproduces arxiv-mcp-server 0.8.2 (PyPI == GitHub main aeb82ec,
src/arxiv_mcp_server/tools/search.py): no use of the `arxiv` package for
search; a raw GET to https://export.arxiv.org/api/query with
search_query = quote("(ti:(Q) OR abs:(Q))", safe="") (or "(Q)" when Q already
holds a field prefix), sortBy=relevance, sortOrder=descending.
"""
from __future__ import annotations

import json
import os
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "embedding_eval"))
from common import CACHE  # noqa: E402

OUT = ROOT / "reports" / "agent_eval"
SAMPLE = OUT / "sample_qids.json"
ARXIV_JSONL = OUT / "arxiv.jsonl"
RIT_JSONL = OUT / "researchit.jsonl"
PRESENCE_JSONL = OUT / "researchit_presence.jsonl"
METRICS = OUT / "metrics.json"

# Optional: a file that must exist before the live site is queried (set while a
# load test runs, so the two do not disturb each other).
FLAG = Path(os.environ["RIT_WAIT_FLAG"]) if os.getenv("RIT_WAIT_FLAG") else None
RIT_BASE = "https://siddhm11-researchit.hf.space"
RIT_UA = "researchit-search-check/1 (quality compare)"
ARXIV_UA = "researchit-eval/1 (search quality comparison)"
SEED = 7
N_LIT, N_SYN = 170, 130
K = 10

RIT_GAP_S = 60 / 7 + 0.3      # at most 7 searches a minute
PRESENCE_GAP_S = 1.1          # at most 60 fetches a minute
ARXIV_GAP_S = 3.5             # arXiv API terms: one request every 3 s or more


# ── ids ──────────────────────────────────────────────────────────────────────

_VER = re.compile(r"v\d+$")


def norm_id(raw: str) -> str:
    s = str(raw or "").strip()
    for pre in ("http://", "https://"):
        if s.startswith(pre):
            s = s[len(pre):]
    for pre in ("export.arxiv.org/abs/", "arxiv.org/abs/", "www.arxiv.org/abs/", "arxiv.org/pdf/", "arXiv:", "arxiv:"):
        if s.startswith(pre):
            s = s[len(pre):]
    return _VER.sub("", s)


# ── sample ───────────────────────────────────────────────────────────────────

def load_queries() -> list[dict]:
    L = json.loads((CACHE / "search" / "litsearch_queries.json").read_text())
    Y = json.loads((CACHE / "search" / "synthetic_queries.json").read_text())
    for x in L:
        x["kind"] = "litsearch"
    for x in Y:
        x["kind"] = "synthetic"
    return L + Y


def _alloc(counts: dict[str, int], n: int) -> dict[str, int]:
    """Largest-remainder proportional allocation."""
    tot = sum(counts.values())
    raw = {k: n * c / tot for k, c in counts.items()}
    out = {k: int(v) for k, v in raw.items()}
    left = n - sum(out.values())
    for k in sorted(raw, key=lambda k: (-(raw[k] - out[k]), k))[:left]:
        out[k] += 1
    return out


def make_sample() -> list[dict]:
    Q = load_queries()
    rng = random.Random(SEED)
    picked = []
    for kind, n in (("litsearch", N_LIT), ("synthetic", N_SYN)):
        items = [q for q in Q if q["kind"] == kind]
        by_set = defaultdict(list)
        for q in items:
            by_set[q["set"]].append(q)
        alloc = _alloc({s: len(v) for s, v in by_set.items()}, n)
        for s in sorted(by_set):
            pool = sorted(by_set[s], key=lambda q: q["qid"])
            picked += rng.sample(pool, alloc[s])
    return picked


def sample() -> list[dict]:
    if SAMPLE.exists():
        qids = json.loads(SAMPLE.read_text())["qids"]
        Q = {q["qid"]: q for q in load_queries()}
        return [Q[i] for i in qids]
    picked = make_sample()
    OUT.mkdir(parents=True, exist_ok=True)
    SAMPLE.write_text(json.dumps({
        "seed": SEED, "n_litsearch": N_LIT, "n_synthetic": N_SYN,
        "method": "per kind, largest-remainder proportional allocation over `set`; "
                  "random.Random(7).sample over each set sorted by qid, sets in sorted order",
        "qids": [q["qid"] for q in picked]}, indent=1))
    return picked


# ── jsonl ────────────────────────────────────────────────────────────────────

def read_jsonl(p: Path) -> dict[str, dict]:
    """Last row per key (qid, or id for presence)."""
    out = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r.get("qid") or r.get("id")] = r
    return out


def append(p: Path, row: dict) -> None:
    with p.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ── arXiv (arxiv-mcp-server 0.8.2 reproduction) ──────────────────────────────

_FIELD_PREFIXES = ("ti:", "au:", "abs:", "cat:", "co:", "jr:", "rn:", "all:")
ATOM = "{http://www.w3.org/2005/Atom}"
OS_NS = "{http://a9.com/-/spec/opensearch/1.1/}"


def mcp_optimize_query(q: str) -> str:
    """_optimize_query: a no-op in 0.8.2 (only logs on >10 terms)."""
    return q


def mcp_scope_query(q: str) -> str:
    """_scope_user_query, verbatim logic."""
    q = q.strip()
    if not q:
        return q
    if any(p in q.lower() for p in _FIELD_PREFIXES):
        return f"({q})"
    return f"(ti:({q}) OR abs:({q}))"


def mcp_url(q: str, max_results: int = K) -> str:
    final = mcp_scope_query(mcp_optimize_query(q))
    return ("https://export.arxiv.org/api/query?search_query=" + quote(final, safe="")
            + f"&start=0&max_results={max_results}&sortBy=relevance&sortOrder=descending")


def parse_atom(xml: str) -> tuple[list[dict], int | None]:
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml)
    tot = root.find(OS_NS + "totalResults")
    total = int(tot.text) if tot is not None and tot.text and tot.text.strip().isdigit() else None
    rows = []
    for e in root.findall(ATOM + "entry"):
        i = e.find(ATOM + "id")
        if i is None or not i.text:
            continue
        t = e.find(ATOM + "title")
        rows.append({"id": norm_id(i.text.split("/abs/")[-1]),
                     "title": " ".join((t.text or "").split()) if t is not None else ""})
    return rows, total


def run_arxiv() -> None:
    S = sample()
    done = {k for k, r in read_jsonl(ARXIV_JSONL).items() if r.get("status") == "ok"}
    todo = [q for q in S if q["qid"] not in done]
    print(f"[agent_eval] arXiv: {len(todo)} to run ({len(done)} done)")
    last = 0.0
    with httpx.Client(headers={"User-Agent": ARXIV_UA}, timeout=httpx.Timeout(60.0, connect=10.0),
                      follow_redirects=True) as c:
        for n, q in enumerate(todo, 1):
            url = mcp_url(q["query"])
            row = {"qid": q["qid"], "kind": q["kind"], "set": q["set"], "group": q.get("group"),
                   "query": q["query"], "gold": [norm_id(g) for g in q["gold"]], "url": url}
            attempts, notes = 0, []
            while True:
                wait = ARXIV_GAP_S - (time.monotonic() - last)
                if wait > 0:
                    time.sleep(wait)
                attempts += 1
                last = time.monotonic()
                t0 = time.perf_counter()
                try:
                    r = c.get(url)
                    lat = time.perf_counter() - t0
                except httpx.HTTPError as e:
                    notes.append(f"{type(e).__name__}")
                    if attempts >= 4:
                        row.update(status="error", error=notes[-1], attempts=attempts, notes=notes)
                        break
                    time.sleep(10 * attempts)
                    continue
                if r.status_code in (429, 503, 406) and attempts < 4:
                    ra = r.headers.get("Retry-After")
                    notes.append(f"HTTP {r.status_code} retry-after={ra}")
                    time.sleep(min(float(ra), 600) if ra and ra.isdigit() else 15 * attempts)
                    continue
                if r.status_code == 500 and attempts < 2:
                    notes.append("HTTP 500")
                    time.sleep(10)
                    continue
                if r.status_code == 500:
                    # A repeatable 500 is arXiv's query parser refusing the string (e.g. nested
                    # parentheses inside ti:(...)). arxiv-mcp-server hands the agent an error,
                    # so it scores as a miss; kept out of latency.
                    row.update(status="ok", ids=[], titles=[], rejected=True, error="HTTP 500",
                               body=r.text[:300], latency_s=round(lat, 3), attempts=attempts, notes=notes)
                    break
                if r.status_code != 200:
                    row.update(status="error", error=f"HTTP {r.status_code}", attempts=attempts, notes=notes)
                    break
                try:
                    rows, total = parse_atom(r.text)
                except Exception as e:  # noqa: BLE001 - record and move on
                    row.update(status="error", error=f"parse {type(e).__name__}", attempts=attempts, notes=notes)
                    break
                # arXiv's API occasionally returns an empty page for a query with hits;
                # that is a transport glitch, not a ranking, so retry it.
                if not rows and total and attempts < 4:
                    notes.append(f"empty page with totalResults={total}")
                    continue
                row.update(status="ok", ids=[x["id"] for x in rows][:K], titles=[x["title"] for x in rows][:K],
                           total_results=total, latency_s=round(lat, 3), attempts=attempts, notes=notes)
                break
            row["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            append(ARXIV_JSONL, row)
            print(f"[agent_eval] arXiv {n}/{len(todo)} {q['qid']} {row['status']} "
                  f"{row.get('latency_s')}s n={len(row.get('ids') or [])} tot={row.get('total_results')}", flush=True)


# ── ResearchIT ───────────────────────────────────────────────────────────────

def _need_flag() -> None:
    if FLAG is not None and not FLAG.exists():
        sys.exit(f"[agent_eval] refusing: {FLAG} does not exist yet (capacity test running)")


def _rit_get(c: httpx.Client, url: str, params: dict, gap: float, state: dict) -> tuple[httpx.Response | None, float, int, list]:
    attempts, notes = 0, []
    while True:
        wait = gap - (time.monotonic() - state["last"])
        if wait > 0:
            time.sleep(wait)
        attempts += 1
        state["last"] = time.monotonic()
        t0 = time.perf_counter()
        try:
            r = c.get(url, params=params)
        except httpx.HTTPError as e:
            notes.append(type(e).__name__)
            if attempts > 3:
                return None, time.perf_counter() - t0, attempts, notes
            time.sleep(20)
            continue
        lat = time.perf_counter() - t0
        if r.status_code in (429, 503) and attempts <= 3:
            ra = r.headers.get("Retry-After")
            notes.append(f"HTTP {r.status_code} retry-after={ra}")
            time.sleep(min(float(ra), 900) if ra and ra.replace(".", "", 1).isdigit() else 30)
            continue
        return r, lat, attempts, notes


def run_researchit() -> None:
    _need_flag()
    S = sample()
    done = {k for k, r in read_jsonl(RIT_JSONL).items() if r.get("status") == "ok"}
    todo = [q for q in S if q["qid"] not in done]
    print(f"[agent_eval] ResearchIT: {len(todo)} to run ({len(done)} done)")
    state = {"last": 0.0}
    with httpx.Client(headers={"User-Agent": RIT_UA}, timeout=httpx.Timeout(90.0, connect=15.0)) as c:
        for n, q in enumerate(todo, 1):
            row = {"qid": q["qid"], "kind": q["kind"], "set": q["set"], "group": q.get("group"),
                   "query": q["query"], "gold": [norm_id(g) for g in q["gold"]]}
            r, lat, attempts, notes = _rit_get(c, f"{RIT_BASE}/v1/search", {"q": q["query"], "limit": K},
                                               RIT_GAP_S, state)
            if r is None:
                row.update(status="error", error=notes[-1] if notes else "transport", attempts=attempts, notes=notes)
            elif r.status_code in (400, 422):
                # The API refuses the query (e.g. over 300 characters). An agent gets
                # nothing back, so it scores as a miss; kept out of latency.
                row.update(status="ok", ids=[], titles=[], rejected=True, body=r.text[:300],
                           latency_s=round(lat, 3), attempts=attempts, notes=notes)
            elif r.status_code != 200:
                row.update(status="error", error=f"HTTP {r.status_code}", body=r.text[:300],
                           attempts=attempts, notes=notes)
            else:
                d = r.json()
                res = d.get("results") or []
                row.update(status="ok", ids=[norm_id(x.get("id")) for x in res][:K],
                           titles=[x.get("title") for x in res][:K], match=d.get("match"),
                           source=d.get("source"), latency_s=round(lat, 3), attempts=attempts, notes=notes)
            row["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            append(RIT_JSONL, row)
            print(f"[agent_eval] RIT {n}/{len(todo)} {q['qid']} {row['status']} {row.get('latency_s')}s "
                  f"n={len(row.get('ids') or [])} match={row.get('match')} src={row.get('source')} "
                  f"{row.get('error', '')} {notes}", flush=True)


def run_presence() -> None:
    _need_flag()
    rit = read_jsonl(RIT_JSONL)
    have = read_jsonl(PRESENCE_JSONL)
    want = []
    for r in rit.values():
        if r.get("status") != "ok" or set(r["gold"]) & set(r["ids"]):
            continue
        want += [g for g in r["gold"] if g not in have or have[g].get("status") not in (200, 404)]
    want = sorted(set(want))
    print(f"[agent_eval] presence: {len(want)} gold ids to check")
    state = {"last": 0.0}
    with httpx.Client(headers={"User-Agent": RIT_UA}, timeout=httpx.Timeout(60.0, connect=15.0)) as c:
        for g in want:
            r, lat, attempts, notes = _rit_get(c, f"{RIT_BASE}/v1/papers/{g}", {}, PRESENCE_GAP_S, state)
            st = r.status_code if r is not None else None
            row = {"id": g, "status": st, "in_index": True if st == 200 else (False if st == 404 else None),
                   "title": (r.json().get("title") if st == 200 else None), "attempts": attempts, "notes": notes,
                   "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            append(PRESENCE_JSONL, row)
            print(f"[agent_eval] presence {g} {st}", flush=True)


# ── metrics ──────────────────────────────────────────────────────────────────

def rank_of(row: dict) -> int | None:
    gold = set(row["gold"])
    for i, x in enumerate(row.get("ids") or [], 1):
        if x in gold:
            return i
    return None


def agg(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("status") == "ok"]
    n = len(ok)
    if not n:
        return {"n": 0}
    ranks = [rank_of(r) for r in ok]
    lats = sorted(r["latency_s"] for r in ok if not r.get("rejected"))
    p90 = lats[min(len(lats) - 1, int(round(0.9 * (len(lats) - 1))))]
    return {"n": n, "hit1": sum(1 for k in ranks if k == 1) / n,
            "hit10": sum(1 for k in ranks if k is not None) / n,
            "mrr10": sum(1 / k for k in ranks if k) / n,
            "lat_median": statistics.median(lats), "lat_p90": p90,
            "errors": len(rows) - n}


def report() -> None:
    S = sample()
    A = read_jsonl(ARXIV_JSONL)
    R = read_jsonl(RIT_JSONL)
    P = read_jsonl(PRESENCE_JSONL)
    qids = [q["qid"] for q in S]
    both = [i for i in qids if A.get(i, {}).get("status") == "ok" and R.get(i, {}).get("status") == "ok"]

    def not_in_index(i: str) -> bool:
        r = R[i]
        if rank_of(r):
            return False
        st = [P.get(g, {}).get("in_index") for g in r["gold"]]
        return bool(st) and all(s is False for s in st)

    nii = {i for i in both if not_in_index(i)}
    unknown = [i for i in both if not rank_of(R[i]) and any(P.get(g, {}).get("in_index") is None for g in R[i]["gold"])]

    def cut(pred):
        ids = [i for i in both if pred(i)]
        return {"arxiv": agg([A[i] for i in ids]), "researchit": agg([R[i] for i in ids]),
                "researchit_ex_nii": agg([R[i] for i in ids if i not in nii]),
                "arxiv_ex_nii": agg([A[i] for i in ids if i not in nii]), "n_nii": len([i for i in ids if i in nii])}

    meta = {q["qid"]: q for q in S}
    out = {"n_sample": len(qids), "n_both_ok": len(both), "n_not_in_index": len(nii),
           "presence_unknown": unknown, "not_in_index_qids": sorted(nii),
           "arxiv_errors": [i for i in qids if A.get(i, {}).get("status") != "ok"],
           "researchit_errors": [i for i in qids if R.get(i, {}).get("status") != "ok"],
           "overall": cut(lambda i: True), "by_kind": {}, "by_set": {}, "by_group": {}}
    for k in ("litsearch", "synthetic"):
        out["by_kind"][k] = cut(lambda i, k=k: meta[i]["kind"] == k)
    for s in sorted({q["set"] for q in S}):
        out["by_set"][s] = cut(lambda i, s=s: meta[i]["set"] == s)
    for g in sorted({q.get("group") for q in S if q.get("group")}):
        out["by_group"][g] = cut(lambda i, g=g: meta[i].get("group") == g)

    # head to head on reciprocal rank
    def rr(r):
        k = rank_of(r)
        return 1 / k if k else 0.0
    w = sum(1 for i in both if rr(R[i]) > rr(A[i]))
    l = sum(1 for i in both if rr(R[i]) < rr(A[i]))
    out["head_to_head"] = {"researchit_better": w, "arxiv_better": l, "tie": len(both) - w - l,
                           "both_miss": sum(1 for i in both if not rank_of(R[i]) and not rank_of(A[i]))}
    # extras: arXiv empties, ResearchIT weak/source mix
    out["arxiv_zero_results"] = sum(1 for i in both if not A[i]["ids"])
    out["arxiv_total_results_median"] = statistics.median([A[i].get("total_results") or 0 for i in both])
    out["researchit_match"] = {m: sum(1 for i in both if R[i].get("match") == m) for m in ("ok", "weak")}
    out["researchit_source"] = {s: sum(1 for i in both if R[i].get("source") == s)
                                for s in sorted({R[i].get("source") for i in both}, key=str)}
    out["researchit_lt10"] = sum(1 for i in both if len(R[i]["ids"]) < K)
    wk = [i for i in both if R[i].get("match") == "weak"]
    out["weak_hit10"] = (sum(1 for i in wk if rank_of(R[i])) / len(wk)) if wk else None
    METRICS.write_text(json.dumps(out, indent=1))

    def line(name, c, ex=False):
        a, r = (c["arxiv_ex_nii"], c["researchit_ex_nii"]) if ex else (c["arxiv"], c["researchit"])
        if not a.get("n"):
            return f"| {name} | 0 | | | | | | |"
        return (f"| {name} | {a['n']} | {r['hit1']:.0%} / {a['hit1']:.0%} | {r['hit10']:.0%} / {a['hit10']:.0%} | "
                f"{r['mrr10']:.3f} / {a['mrr10']:.3f} | {r['lat_median']:.2f} / {a['lat_median']:.2f} | "
                f"{r['lat_p90']:.2f} / {a['lat_p90']:.2f} |")
    hdr = ("| Slice | Queries | Top-1 hit (RIT / arXiv) | Top-10 hit (RIT / arXiv) | MRR@10 (RIT / arXiv) | "
           "Median s (RIT / arXiv) | p90 s (RIT / arXiv) |\n|---|---|---|---|---|---|---|")
    for ex in (False, True):
        print(f"\n### {'Excluding gold papers not in ResearchIT' if ex else 'All queries'}\n")
        print(hdr)
        print(line("All", out["overall"], ex))
        for k, c in out["by_kind"].items():
            print(line(k, c, ex))
        for k, c in out["by_set"].items():
            print(line(f"set: {k}", c, ex))
        for k, c in out["by_group"].items():
            print(line(f"group: {k}", c, ex))
    print(json.dumps({k: out[k] for k in ("n_sample", "n_both_ok", "n_not_in_index", "head_to_head",
                                          "arxiv_zero_results", "arxiv_total_results_median", "researchit_match",
                                          "researchit_source", "researchit_lt10", "weak_hit10", "arxiv_errors",
                                          "researchit_errors", "presence_unknown")}, indent=1))


def examples(n: int = 5) -> None:
    """Print candidate win/loss examples (by reciprocal-rank gap) for the report."""
    S = sample()
    A, R = read_jsonl(ARXIV_JSONL), read_jsonl(RIT_JSONL)
    P = read_jsonl(PRESENCE_JSONL)
    rows = []
    for q in S:
        a, r = A.get(q["qid"]), R.get(q["qid"])
        if not a or not r or a.get("status") != "ok" or r.get("status") != "ok":
            continue
        ra, rr_ = rank_of(a), rank_of(r)
        rows.append((q, a, r, ra, rr_, (1 / rr_ if rr_ else 0) - (1 / ra if ra else 0)))
    rnd = random.Random(SEED)
    for label, sel in (("RIT wins", [x for x in rows if x[5] > 0]), ("arXiv wins", [x for x in rows if x[5] < 0])):
        sel = sorted(sel, key=lambda x: -abs(x[5]))
        print(f"\n## {label}: {len(sel)}")
        for q, a, r, ra, rr_, d in sel[: 3 * n]:
            print(f"- {q['qid']} [{q['set']}] {q['query']!r} gold={r['gold']} RIT rank={rr_} arXiv rank={ra}")
            print(f"    RIT#1: {r['ids'][:1]} {(r['titles'] or [''])[:1]}")
            print(f"    arXiv#1: {a['ids'][:1]} {(a['titles'] or [''])[:1]}  (arXiv total={a.get('total_results')})")
            if not rr_:
                print(f"    gold presence: {[P.get(g, {}).get('in_index') for g in r['gold']]}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"sample": lambda: print(len(sample()), "queries ->", SAMPLE), "arxiv": run_arxiv,
     "researchit": run_researchit, "presence": run_presence, "report": report,
     "examples": examples}[cmd]()
