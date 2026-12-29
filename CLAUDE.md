# CLAUDE.md — ResearchIT Coding Agent Rulebook

> **Read this file first, every session, before touching anything else.** This file tells you which docs to trust, in what order, and the non-negotiable rules for this codebase. If you skip this file you will produce code that contradicts months of architectural research.
>
> **Last updated**: 2026-12-30

---

## 1. What this codebase is

ResearchIT is a personalized arXiv paper recommendation engine. ~1.8M papers with pre-computed BGE-M3 (1024-dim) dense embeddings. CPU-only (zero GPU). FastAPI + HTMX + Jinja2 on the front, Qdrant Cloud for dense vectors, local FTS5 for lexical search (Zilliz removed 2026-11-13), SQLite for interactions/profiles/clusters/metadata cache, Hugging Face Spaces (Docker SDK, free tier: 16GB RAM, 2 vCPUs) for deployment. Current traffic and deployment state must be verified; this file describes code and recorded architecture, not live telemetry.

**Configured production sharding recorded on 2026-08-12 (historical measurement):** code supports primary + B + recent fanout. Actual collections depend on environment configuration. Re-verify `/healthz/shards`:

| Shard | Collection | Points | Notes |
|---|---|---|---|
| a | `arxiv_dense_a` | 899,456 | `hnsw_on_disk: true` — the only one |
| b | `arxiv_dense_b` | 697,131 | in RAM |
| recent | `arxiv_recent` | 279,778 (2026-10-21) | fanout, `SEARCH_FANOUT_RECENT`; papers from 2025-06 on, new ones daily through arXiv OAI-PMH (PHASE7 §8) |

In that recorded deployment all three were float16 + Binary Quantization, Cosine, `m=32`, `ef_construct=128`, with an `arxiv_id` payload index. A local 5.7 GB SQLite metadata sidecar (1,987,085 rows, full abstracts in `abstract_full`, FTS5 over title/abstract opening/authors, newest 2026-11-06, as of 2026-11-07) is baked into the image, while Turso `papers` (1,876,875 rows, current to 2026-10-20 on 2026-10-21) gets new papers daily; `/healthz/deep` and `/healthz/shards` are the source of truth for all of this.

**Endgame:** an "Instagram for research" — multi-interest aware feed that surfaces relevant papers across a user's distinct research areas without collapsing toward a dominant interest.

**You are a coding agent operating inside this codebase.** Optimize for: (a) not contradicting the architectural decisions in `docs/research/06-Deep-Research-Verdict.md`, (b) shipping working code under tight latency budgets, (c) flagging uncertainty rather than guessing.

---

## 2. The document map — read this before consulting any doc

Start with `docs/CURRENT-STATE.md` for implemented behavior and `docs/DISCOVERY-PLAN.md` for the current improvement plan. The phase plans and walkthroughs are historical snapshots. The research docs were written at different times and **they contradict each other**. Follow this precedence strictly:

### Research documents (`docs/research/`)

| Priority | File | Status | Use it for | Do NOT use it for |
|---|---|---|---|---|
| **1 (canonical)** | `06-Deep-Research-Verdict.md` | **Source of truth** | Any architectural question. Algorithm choices, parameter values, fusion strategy, phase plan, what's in/out of scope. | N/A — always trust this first. |
| **2** | `03-MultiInterest-Recommender-Architecture.md` | Implemented, with corrections from Doc 06 (see addendum at bottom of doc) | Detailed component descriptions where 06 is silent (e.g., specific Qdrant query shapes, MMR mechanics). | Anything 06 contradicts (RRF fusion for recs, alpha_long=0.10, BGE-reranker in hot path). |
| **3** | `02-Recommendation-System-Blueprint.md` | Older blueprint | Background context on the original blueprint. | Onboarding design (it advocates fixed subject vectors — superseded). |
| **4** | `01-Vision-Instagram-for-Research.md` | Product vision | Product/UX intent, growth loops, swipe mechanics, what the user-facing product should *feel* like. | Any backend architecture decisions. |
| **5 (legacy)** | `04-Technical-Roadmap-Legacy.md` | **Superseded** | Historical reference only. | Anything actionable. Treat as read-only context. |
| **6 (history)** | `05-Evolution-Of-Onboarding-And-Interests.md` | Historical narrative | Understanding *why* we pivoted from subject vectors to behavioral. | Implementation guidance — its "pure behavioral" conclusion was itself superseded by 06's hybrid verdict. |

### Phase plans (`docs/phases/`)

| File | What it covers |
|---|---|
| `PHASE1-Zero-ML-Recommender.md` | What Phase 1 built (Qdrant, arXiv API, HTMX) |
| `PHASE2-Hybrid-Search-Plan.md` | Prototype reference for search pipeline (superseded by Phase 3 doc) |
| `PHASE3-Hybrid-Semantic-Search.md` | **Historical Phase 3 implementation plan** — BGE-M3 + Qdrant dense + Zilliz sparse + RRF |
| `PHASE7-Data-Freshness-And-Capacity.md` | **Active** — arXiv ingestion, abstract truncation, Qdrant free-tier capacity. Read before touching the data stores or proposing a reranker retrain. Contains the measured per-point disk cost and the eviction analysis. |
| `PHASE8-Search-And-Recommendation-Design.md` | **Active** — the exact search and recommendation pipelines: every stage, constant and threshold, what is live vs pending, and the rules that must not change. Read before altering either pipeline. |

### Visibility (`docs/`)

| File | What it covers |
|---|---|
| `AEO-PLAN.md` | **Active** — getting ResearchIT found, quoted and used by search and AI answer engines: the evidence, the rules (no cloaking; bots leave no trace in reader data and never cause a model call; numbers computed, never typed), the phases with exit checks, and the owner-only steps. Read before touching `app/bots.py`, `app/routers/seo.py`, `app/routers/pages.py`, page titles/descriptions/JSON-LD, or public-page links. |

### Walkthroughs (`docs/walkthroughs/`)

| File | What it covers |
|---|---|
| `01-Phase1-Code-Tour.md` | File-by-file walkthrough of the Phase 1 zero-ML codebase |
| `02-Phase2-MultiInterest-Recommender.md` | Multi-interest engine implementation (EWMA, Ward, RRF, reranker, MMR) |
| `03-Code-Summary-and-Test-Plan.md` | Codebase summary and three-layered testing strategy |
| `04-Next-Steps-and-Phase-Plan.md` | **Master roadmap** synthesizing all 6 research docs into Phases 3-9 |

### How to use the map in practice

- **Architecture question?** Open `docs/research/06-Deep-Research-Verdict.md`. Stop there if it answers. If 06 is silent, fall through to 03.
- **Product/UX question?** Open `docs/research/01-Vision-Instagram-for-Research.md`.
- **"What is implemented and what is next?"** Open `docs/CURRENT-STATE.md` and `docs/DISCOVERY-PLAN.md`. Do not infer current status from historical phase numbers.
- **"How does module X work?"** Open `docs/walkthroughs/02-Phase2-MultiInterest-Recommender.md` or `03-Code-Summary-and-Test-Plan.md`.
- **Conflict between docs?** Higher-priority doc wins. **Never average or merge contradictory guidance.**
- **The user references a doc by number** (e.g., "per doc 02") — read that doc but flag if 06 contradicts it before acting.

---

## 3. Non-negotiable rules (from doc 06)

These are the hard architectural commitments. **Violating any of these is a regression.** If a task seems to require violating one, stop and ask the user.

### 3.1 Fusion

- **Search uses RRF.** (Different retrievers — dense + sparse — answering the same query. Rank fusion needs no score calibration across retrievers.) **Retained for robustness, not because it measures better** — OpenSearch's BEIR comparison puts RRF 3.86% below tuned score normalization on average and 4.81% below on SciDocs, the closest dataset to this corpus. Do not switch on that evidence alone: normalization only wins *tuned*, and this project has no ground truth to tune against yet. Land the sparse arm and an eval harness first, then settle it on our own data. See the 2026-08-12 entry in doc 06's changelog.
- **A search with no close match says so** (best cross-encoded probability below `SEARCH_WEAK_MATCH = 0.15`): results stay, the AI overview is skipped (doc 06, 2026-11-17).
- **Search results are kept in memory for 10 minutes** (`app/search_cache.py`; 2 when a retrieval arm was missing). Callers get copies, so per-reader fields (saved, `query_id`, position) never reach the shared entry. A reader returning to the same cached results keeps their `query_id` and is not logged again (doc 06, 2026-10-21). The start page's sixteen suggested searches (`app/search_start.py`) are the exception: run in the background about once a day, when no reader needs the models, and held up to 26 h (`SEARCH_STARTERS_WARM`; doc 06, 2026-12-13).
- **Search uses independent FTS5 lexical retrieval by default** when the sidecar is available. Failed BGE encodings must not disable FTS5. Without an FTS index search is dense-only; the Zilliz sparse fallback was removed (doc 06, 2026-11-13). RRF fuses actual available result lists; do not confuse configured backends with successful retrieval. One exception, switch `SEARCH_REWRITE_KEYWORDS`: a query the rewriter changed whose words no single paper contains leaves its own keyword list out (doc 06, 2026-10-23); its dense list and the title boost stay.
- **Recommendations use importance-weighted quota with a floor.** (Different queries — K medoid queries — over the same user. RRF would let the dominant cluster dominate; quota preserves minor interests.)
- **Never use RRF to merge multi-medoid recommendation results.** This is the most common mistake to avoid in this codebase.
- **Quota binds the SERVED order, not just the candidate pool.** Enforced at two points: `merge_quota_results` interleaves clusters on a proportional stride schedule (never concatenates their blocks), and `enforce_quota_on_ranking` re-derives the cross-cluster arrangement after rerank + MMR. Order *within* a cluster is the ranker's; order *across* clusters is quota's. Removing either point collapses a multi-interest feed to a single interest — see the 2026-08-16 entry in doc 06.
- **The page layout must keep the served order too.** The two-column feed (`FEED_WIDE`) is a grid with `grid-auto-flow: row`, never `dense`, never CSS columns or two column containers; no card may sit above the card served before it (`tests/test_e2e_feed_v2.py`). See doc 06, 2026-10-19. With `FEED_LIST` the feed is one column of rows, same order (doc 06, 2026-12-16); a row's "because you saved ..." must name a paper that reader really saved, asked about or opened.
- **Never let fusion order leak into a relevance signal.** `candidate_position` (reranker feature 1) is the index in the merged candidate list, and `position_inverse` (feature 35) carries a 0.10 weight in `heuristic_score`. Any merge that groups a cluster's papers together therefore hands that cluster a scoring bonus on top of its slots.
- **Current status:** Recommendations use per-cluster quota fusion in `app/recommend/fusion.py` and `app/routers/recommendations.py`. `multi_interest_search()` remains only as a legacy helper; do not use it for new recommendation code.

Quota formula:
```
w_k = importance_k / sum(importance_k)
slot_k = max(floor(F * w_k), F_min)   # F = feed size, F_min = 3
# distribute remainder by largest fractional part
```

### 3.2 EWMA decay parameters

- `alpha_long = 0.03` — lives in `app/recommend/profiles.py` as `ALPHA_LONG_TERM`
- `alpha_short = 0.40` — lives in `app/recommend/profiles.py` as `ALPHA_SHORT_TERM`
- `alpha_neg = 0.15` — lives in `app/recommend/profiles.py` as `ALPHA_NEGATIVE`

If you find `alpha_long = 0.10` anywhere in code or config, it is a bug from doc 03. Fix it and reference doc 06 in the commit message.

### 3.3 Clustering

- Algorithm: **Ward hierarchical agglomerative** via `scipy.cluster.hierarchy.ward`.
- Code lives in: `app/recommend/clustering.py`.
- **L2-normalize embeddings BEFORE Ward, then use Euclidean distance.** Cosine Ward via sklearn is mathematically not Ward (Murtagh and Legendre 2014). L2-norm + Euclidean is monotonically equivalent to cosine and gives the intended behavior. This normalization is already in the code.
- **No fixed K.** Cut the dendrogram where the mean silhouette is best, and keep one interest when that is below `SILHOUETTE_MIN = 0.12` (`_choose_k()`; doc 06, 2026-11-13 — the old largest-gap cut merged side interests and split single-topic readers). Cap at `K_max = 7` (currently; doc 06 says `K_max = 20` for heavy users — raise this when users exist) and at ceil(N/2) (`AVG_CLUSTER_SIZE_FLOOR = 2`). Take the finest cut within the cap that leaves no singleton; never fold a split pair into another cluster (doc 06, 2026-09-30).
- **From 1 save, not 5** (doc 06, 2026-11-13; was 2). Below `MIN_PAPERS_FOR_CLUSTERING = 5` each save is its own interest (`per_save_clusters`) on the same quota/MMR path. Do not average unrelated early saves into one vector; Tier 2 EWMA is only the fallback.
- **Medoid, not centroid.** Medoid = arg min over cluster members of sum of squared distances. Cache medoid paper IDs. This is implemented in `_find_medoid()`.
- **Interests come from what readers do, not only saves** (doc 06, 2026-11-08). `db.get_taste_history` feeds the clusterer saves (1.0), papers asked about (0.6) and papers opened (0.3, click or view) from the last 30 days, at most 60 opened/asked papers; a paper since passed on or un-saved is left out. Importance is recency × signal weight. Opened and asked-about papers are excluded from that reader's candidates. Tier 1 still requires `MIN_SAVES_FOR_INTERESTS` saves.
- **Hungarian-match cluster IDs across reclusterings** — implemented via `stabilize_cluster_ids`.
- Recompute on each feed request currently (not nightly batch — no batch job infrastructure yet).

### 3.4 Reranking

- Terminal recommendation scorer: **personalized heuristic by default** (`RERANKER_MODE=heuristic`), optional LightGBM LambdaRank or auto selection. The bundled model has zero splits on personalization inputs 20–30. Preserve a personalized baseline until evaluation supports a replacement.
- **37-feature schema** (see `models/reranker-phase6/production_model/feature_schema.json`):
  - Features 0-19: Content/retrieval (Qdrant score, citations, age, categories)
  - Features 20-22: EWMA similarities (longterm, shortterm, negative)
  - Features 23-30: User behavior (cluster importance, suppression, onboarding match, save/dismiss counts)
  - Features 31-36: Cross features (cosine×recency, cosine×citations, etc.)
- The caller in `recommendations.py` passes **all 37 features** including per-candidate cluster importance and medoid distances (Phase 6.1+6.2).
- The heuristic fallback uses features 0, 6, 20-22, 35.
- Weight budget (heuristic only), readers with a profile: `0.40 * unit(lt) + 0.25 * unit(st) + 0.45 * recency + 0.10 * position - 0.15 * negative_penalty`, where `unit()` min-max rescales across the candidate set. Cold start (no profile): `0.65 * unit(qdrant_cosine) + 0.15 * recency + 0.10 * position`. Recency is `exp(-0.002 * age)` with age from first publication (arXiv ID), not the revision date. Measured and chosen 2026-10-09 (doc 06 changelog); re-check any change with `scripts/embedding_eval/validate_steps.py` and `step2_tradeoff.py`.
- **Cross-Encoder Reranker (`mixedbread-ai/mxbai-rerank-xsmall-v1`, 256 tokens) is used in the Search serving path**, over the **top 10 candidates** (`SEARCH_RERANK_TOP_N`; `SEARCH_RERANK_TOP_N_IDLE` deepens it when the inference pool is idle, default also 10 until full abstracts are restored, then 20). It must return **logits** (`activation_fn=Identity`): the pipeline applies its own sigmoid, and a second one lets the title/citation boosts overwhelm it. After it, title (except an exact title) and citation boosts are scaled ×0.3 (MRR@10 0.584 → 0.612 on 847 known-answer queries; doc 06, 2026-11-13). Replaced MiniLM-L-6 on 2026-10-14: +7.7% MRR@10 on the truncated abstracts production serves, +18% with full abstracts (doc 06 changelog); `RERANKER_MODEL` rolls back without a rebuild. Recommendations must not use the Cross-Encoder in the hot path, but keep using the configured heuristic/LightGBM scoring path.
- **Model inference and blocking network calls run on separate pools** (`app/compute_pool.py`): `run_inference` for encoders and cross-encoders (sized from usable CPUs, torch threads set to match), `run_io` for sync Qdrant calls. Do not put model calls on the default executor or Qdrant calls on the inference pool. `/healthz/runtime` reports memory, CPUs and stage timings.
- If a cross-encoder signal is wanted for recommendations: distill BGE-reranker-v2 offline into a TinyBERT-L2 student (FlashRank recipe) and use the student score as a LightGBM feature on top-20. Phase 8.
- **Model trained on citation pseudo-labels, NOT real user signal.** Features 23-30 were zero during training. Retraining is deferred to Phase 6.4 (100 users or synthetic simulator).
- Health check: `GET /healthz/reranker` → reports `model_loaded`, `n_trees`, `feature_schema_hash`.

### 3.4b Fresh discovery and history

- **A feed that never changes is a bug, not a stable ranking.** Tier 0 puts unseen candidates first and fills that block epsilon-greedily at `_COLD_START_EPSILON = 0.25`. When supply is thin, a deterministic oldest-first repeat block follows. Do not delete impression history to recycle.
- **Personalized tiers exclude the last seven days of impressions before retrieval**, preserving quota/MMR over eligible candidates. If no ranked result remains, retry once without impression exclusion and label repeats. Saves/dismissals remain excluded. Per-user serving locks include the impression write; cached cursors must belong to that user. Recently opened/discovered papers remain available at `/history`.
- **Never restore `propensity: 1.0` on a tier that has any randomness.** A degenerate propensity makes all later IPS/SNIPS/DR analysis impossible, which defeats §3.11. `_cold_start_order()` records the conditional probability at the selected slot. This is not automatically a marginal inclusion probability or a validated IPS estimator; document conditioning before counterfactual analysis.
- Prefer epsilon-greedy over Plackett-Luce/softmax here: its propensities are exactly computable in the form §3.11 already documents. Approximate propensities are silently biased estimates.
- `feed_impressions`, `feed_exposures` and `collection_follows` **are** replicated to Turso (doc 06, 2026-11-13). Before that every deploy showed returning readers last week's papers again, dropped follows, and restarted the exposure log. An unfollow keeps its row with `active = 0` so replication carries it.
- **A reader's library opens elsewhere from one private link** (`/l/<token>`, `app/routers/library.py`; doc 06, 2026-11-17). The token is never the user id. A browser with saves of its own is asked before switching, then its saves are added; switching POSTs must be same-site. `library_links` replicates; a replaced link keeps its row with `revoked = 1`.

### 3.5 Diversity

- MMR with `lambda = 0.6` on BGE-M3 embeddings, run **within each cluster against that
  cluster's own slot budget** — never once globally over the merged feed. Code in
  `app/recommend/diversity.py` via `mmr_rerank()`, driven per-cluster from
  `recommendations.py`. A global MMR is cluster-blind AND truncating: measured, it
  took a correct 61/39 pool and selected 39/1, dumping 60 minority papers into the
  exploration pool where no later quota stage could recover them. See doc 06,
  2026-08-21.
- Trending shelf (switch `TRENDING_SHELF`, `app/trending_shelf.py`): Hugging Face Daily Papers close to the reader's interests, in one block after the fourth card of page 1. It holds no feed slot, so it never enters quota, MMR or the served order; its cards log policy `trending_shelf_v1`. See doc 06, 2026-10-23. With `FEED_LIST` it is one row of three of the same cards (doc 06, 2026-12-16, later entry).
- Exploration: 2 serendipitous papers per page, drawn in `_build_page()`. The pool is starter papers from ticked interests that no cluster medoid covers (`_uncovered_interest_papers`), otherwise the far half of the reader's own candidates. Draws stay uniform so propensities hold.
- Quota (3.1) handles cross-cluster diversity. MMR handles within-quota redundancy.
  This is a statement about WHERE each runs, not just what it is for.
- Do NOT use DPPs in v1.

### 3.6 Cold start / onboarding (the hybrid verdict)

IMPLEMENTED: a front page at `/` for visitors without a finished onboarding (search, the week's papers, "Personalise your feed"; never a redirect to the form; doc 06, 2026-11-17), category/seed onboarding, starter suggestions, a described interest ("In a sentence": suggests areas and opens the seed step on its papers; doc 06, 2026-10-23), and editable `/interests`. ORCID / Scholar import was removed from the current roadmap. The right onboarding is **three-layer hybrid**:

1. arXiv category multi-select — used as a **filter and LightGBM feature**, NOT as the primary user vector.
2. Author import is historical context, not a currently planned implementation.
3. "Add 5 seed papers" library seeder — explicit user-chosen seeds. (DONE)
4. Fallback: popularity-per-selected-category feed for first session if user skips all three. (DONE)

Behavioral takes over once the user crosses **~10 saved papers**. Subject categories remain a feature/filter forever, never the primary vector.

### 3.6b Signal integrity

- **Un-saving is not disliking.** `POST /api/papers/{id}/unsave` removes a paper without writing negative signal; `/not-interested` is for genuine dislike only. Conflating them poisons the negative EWMA profile and the interaction log any future ranker trains on.
- **Pass is not a field-level dislike.** Pass means "not this paper" or "wrong match". It updates the negative profile only; it never hides a category (2026-11-08: three Passes used to remove a reader's own main field for 14 days). Reducing a topic's share belongs to engagement-scaled quota or an explicit reader control, never to a hard filter.
- **Profile updates are serialised per user** (`profiles._lock_for`). They are read-modify-write across awaits, and unserialised, ten concurrent saves left `interaction_count` at 1.
- **Background tasks must be strongly referenced.** asyncio holds only a weak reference; use `events._spawn`, not a bare `asyncio.create_task`.
- **Never call `local_meta` directly from a coroutine.** It is synchronous sqlite3 over 2.7GB; wrap in `asyncio.to_thread`. Guarded by `tests/test_event_loop_blocking.py`.
- **`get_paper_vectors` returns numpy arrays, not lists.** Test with `is None` — `if not vec` raises.
- **A replicated row does not mean the local data is here.** `paper_sources` survives a deploy; the paper's full text and paragraphs do not. Use `paper_source_svc.has_text()` / `ensure(need_text=True)`, and never store a failure that only means this container lacked the text (doc 06, 2026-10-21).
- **One URL, two bodies needs `Vary`.** A route that answers htmx with a fragment and a browser with a page must not let one be cached as the other: `app/main.py` adds `Vary: HX-Request` to every non-static response and `no-store` to fragments, and an `HX-History-Restore-Request` gets the whole page.

### 3.7 Negative signals

The negative EWMA profile is wired into reranking (feature 22 in the current 37-feature schema). The full three-layer system described in Doc 06 is partially implemented:

1. **Session hard filter** — never re-show dismissed items (`seen` set in `recommendations.py`). DONE.
2. **Short-term item penalty** at rerank: `score -= alpha * exp(-dt / tau_neg)` — NOT YET (needs per-item decay tracking).
3. **Long-term EWMA negative profile** — wired as feature 22 with 0.15 heuristic penalty weight. DONE.
4. **Category-level suppression** — REMOVED 2026-11-08. Pass is not a field-level dislike (§3.6b); feature 25 stays in the schema at 0. Planned instead: per-interest share scaled by engagement, clamped 0.5×–1.5× of quota, keeping the `F_min` floor.
5. **LightGBM dismissal labels** — NOT YET (Phase 6, needs 10K+ dismissals).

### 3.8 Latency budget

Historical aspirational budget, **not a verified current latency guarantee**: <30ms compute excluding network/metadata. Measure the actual deployed pipeline separately. Original approximate allocation:
- Qdrant queries (3 medoids, parallel): ~10ms
- Heuristic rerank (LightGBM later): ~1ms
- MMR over union: ~2ms
- Quota + dedup: <1ms
- Negative-profile penalty: <1ms
- Headroom: ~15ms

**Note:** Metadata fetching from arXiv API is now largely avoided via the Turso metadata DB (Phase 3.5). arXiv remains a fallback for missing IDs.

### 3.9 ArXiv ID integrity

ArXiv IDs can have leading zeros (e.g., `0704.0001`). **Treat all arXiv IDs as strings, never integers.** Pandas will silently coerce them — always pass `dtype=str` to `read_csv`. This is a real bug that has bitten this project before.

### 3.10 Per-candidate cluster identity (Phase 6)

The per-cluster origin of each retrieved candidate is preserved end-to-end via `paper_cluster_map: dict[str, int]` (built in `recommendations.py` before `merge_quota_results()`). This mapping flows through to the reranker as per-candidate `cluster_importance` (N,) and `cluster_medoid` (N, 1024) arrays. **Never index the `clusters` list by `cluster_idx`** — `compute_clusters` assigns the id
before re-sorting the list by importance, and `stabilize_cluster_ids` reassigns ids outright,
so id and list position diverge. Look up through a `{cluster_idx: cluster}` map.
**Do not re-introduce dominant-cluster shortcuts as "simplifications"** — LightGBM feature slot 24 (`cluster_distance_to_medoid`) depends on per-candidate medoids to correctly score papers from minority-interest clusters.

### 3.11 Interaction instrumentation invariants (Phase 6.5)

Ranked-surface interactions must preserve available **`query_id`**, **`propensity`**, and **`policy_id`**. Direct paper visits are `view` events without invented attribution; they do not contribute to ranked-click CTR or EWMA updates (they do shape interests at weight 0.3, §3.3). Asking a question about a paper writes an `ask` event (paper id only, never the question text). These are required for Phase 7 evaluation:
- `query_id` (UUID): links all papers in a single feed request for per-feed CTR. A reader returning to the same cached search results keeps the `query_id` they were first shown (`app/search_cache.py`).
- `propensity` (float): probability the serving policy chose to show this paper (1.0 for deterministic, `n_explore/pool_size` for exploration).
- `policy_id` (string): identifies the pipeline version (`_RANKER_VERSION`).

Card saves, passes and clicks also carry `layout` (`list`, `grid2` or `rows`); split any position or CTR analysis by it, since two columns change how position relates to attention. Paper titles named in a search overview link to the paper (`app/overview_links.py`, added after escaping, never model markup); those links carry the search's `query_id` and the paper's rank with `sf=search_overview`, so their clicks never pass for result-list clicks.

The front page's week cards are a ranked surface too (`policy_id = welcome_top_v1`, logged to `feed_exposures`), and so are the ones on `/search` before a search (`search_start_v1`).

**Crawlers are not readers** (doc 06, 2026-11-24). `app/bots.py` classes every request; a bot gets the same HTML but no cookie, reader state, click, view or exposure row, and never causes a model call. Any new public route that sets a cookie, writes an interaction or exposure, or calls a model must check `bots.is_bot(request)` first. **The agent API (`/v1`, `/mcp`; `app/agent_api.py`) is the one exception for local inference:** its `search` runs BGE-M3 and the cross-encoder behind a gate that gives way to readers, but it never causes a Groq call, never writes reader tables, never sets a cookie, never writes the reader search cache, and its links carry no `qid` (doc 06, 2026-12-05). A person's first visit to a public ranked page gets a reader id on that response so its exposures are written. **A cookie is not a reader either** (doc 06, 2026-12-07): until a browser's page script has sent the beacon (`rit_js` cookie, `app/visitor_check.py`), a paper page queues no arXiv fetch and writes no view or reader-day row; the beacon catches them up. Dashboards count only confirmed browsers. The same holds for model calls: `/explain` and `/briefing` write something new only for a confirmed browser, background writing leaves half the daily allowance for readers, and a used-up allowance never makes `/healthz/deep` degraded (doc 06, 2026-12-30).

**`GET /p/<id>` makes no Qdrant call** (doc 06, 2026-12-30): crawlers open hundreds of thousands of paper pages a day, and the io pool is shared with readers' searches. Anything slow on that page is a fragment loaded after paint.

**When adding a new recommendation tier or call path**, always include these three fields in the `paper_tags` dict. The round-trip is: `recommendations.py` → paper dict → `action_buttons.html` `hx-vals` → `events.py` Form params → `db.log_interaction()`.

---

## 4. What is in scope vs out of scope right now

**Current implementation:** see `docs/CURRENT-STATE.md`; the current development
plan and release gates are in `docs/DISCOVERY-PLAN.md`. Historical phase numbers
and test counts are not a live status tracker.

Implemented: hybrid search (Qdrant dense + FTS5 keyword, RRF); Qdrant shard
fanout; 4-tier recommendation cascade; heuristic default with optional LightGBM;
quota fusion, Hungarian matching and within-cluster MMR; category/seed onboarding;
editable interests; mostly-fresh refresh; recent-paper history; paper explanations;
collections; map backend; instrumentation; partial Turso replication; local CI.

Not established by implementation alone: current corpus freshness, full abstract
coverage, live relevance/latency, complete recovery semantics, and user retention.
Exposure logs, impressions and follows are replicated since 2026-11-13; cluster
snapshots, ui_events and ask_log are not. Existing evaluation scripts are
starting points for a held-out quality framework; `/admin/feed` reads the
exposure log against interactions.

**Out of scope until later phases — do not build:**
- S2/ORCID author import for onboarding (removed — not the direction we want).
- Collaborative filtering / LightFM (Phase 9, 500+ users).
- Cross-encoder reranking in the recommendation serving path. Search already uses mxbai-rerank-xsmall.
- Claude/Groq-generated cluster summaries (Phase 8).
- Learned bandit policies. Cold-start epsilon-greedy selection already exists; it is not a learned bandit.
- DPPs, Semantic IDs, TIGER, PinnerFormer-style single-vector models (Phase 9+, only if scale warrants).
- Migration to Supabase (until 10+ concurrent writes/sec observed).
- React SPA (explicitly ruled out — stick with HTMX + Jinja2).
- Redis (explicitly ruled out — in-process caches are fine at this scale).
- Real-time streaming (explicitly ruled out).
- Custom embedding fine-tuning (explicitly ruled out — BGE-M3 is frozen).

If a request asks for one of these, surface that it is out of scope per doc 06 phase plan, then ask whether to proceed anyway or defer.

---

## 5. Workflow rules for the agent

### 5.1 Before doing anything

- Read this file (`CLAUDE.md`).
- If the task touches recommendation logic, also read `docs/research/06-Deep-Research-Verdict.md`.
- If the task touches a specific component, load the relevant doc per section 2.
- Check existing code in the affected module before writing. Do not duplicate utilities.

### 5.2 When to ask vs when to act

**Ask first** if any of these are true:
- The request would violate a section 3 rule.
- The request is ambiguous about which phase it belongs to.
- The request involves changing EWMA parameters, quota formulas, or cluster hyperparameters that exist in code with rationale comments.
- The request would add a new dependency not in `requirements.txt`.

**Act directly** for:
- Bug fixes with a clear repro.
- Adding tests.
- Refactors within a single module that do not change behavior.
- Implementing something explicitly described in doc 06.

### 5.3 Code style

- Python 3.12+. Type hints on all public functions.
- Async by default for FastAPI handlers. Sync is fine for batch scripts.
- No bare `except:`. Catch specific exceptions.
- Logging: use `print()` with `[module_name]` prefix (current convention). Will migrate to structured logging later.
- All embeddings are 1024-dim float32 (BGE-M3 dense). Normalize before storage/comparison.

### 5.4 Tests

- Every new function in `app/recommend/` gets a unit test.
- Every new endpoint gets at least one integration test.
- Use `pytest` + `pytest-asyncio` (asyncio_mode = auto, configured in `pytest.ini`).
- Test files go in `tests/`. `tests/fixtures/` holds static inputs (arXiv HTML pages); otherwise inline fixtures or use `tmp_path`.
- Run tests: `python -m pytest tests/ -v`
- Run the live recommendation benchmark: `python scripts/benchmark_recommendations.py`

Recommendation diagnostics: `.venv/bin/python scripts/run_recommendation_audit.py
--live --encode` generates `reports/recommendations/index.html` with temporary
user storage and replication disabled. Live/semantic gaps must be reported, not
filled with synthetic success. `app/hf_papers_svc.py` never supplies feed
candidates; its Daily Papers lists feed only the separate trending shelf. The
HF discovery shadow pipeline (never served, superseded by the shelf) was removed
on 2026-11-13.

### 5.5 File and folder conventions

This is the **actual** project structure. Do not create directories that do not exist unless building a new phase component.

```
ResearchIT-Final/
|-- CLAUDE.md                    # THIS FILE — agent rulebook
|-- run.py                       # Dev server entry (python run.py)
|-- requirements.txt             # pip dependencies
|-- pytest.ini                   # pytest config (asyncio_mode=auto)
|-- interactions.db              # SQLite database (auto-created)
|
|-- app/                         # FastAPI application
|   |-- main.py                  # App entry, lifespan, router includes
|   |-- config.py                # Settings (QDRANT_URL, COOKIE_NAME, etc.)
|   |-- db.py                    # SQLite schema + async CRUD (aiosqlite)
|   |-- qdrant_svc.py            # Qdrant client: recommend, search_by_vector,
|   |                            #   get_paper_vectors, multi_interest_search
|   |-- arxiv_svc.py             # arXiv API search + metadata fetch + SQLite cache
|   |-- user_state.py            # In-memory user state (positive/negative deques)
|   |-- templates_env.py         # Jinja2 environment setup
|   |
|   |-- embed_svc.py             # BGE-M3 model singleton (Phase 3)
|   |-- groq_svc.py              # LLM query rewriter (Phase 3)
|   |-- hybrid_search_svc.py     # Hybrid search orchestrator (Phase 3)
|   |-- turso_svc.py             # Turso metadata client (Phase 3.5)
|   |-- routers/                 # FastAPI route handlers
|   |   |-- search.py            # GET /search — hybrid semantic search
|   |   |-- recommendations.py   # GET /api/recommendations — 3-tier cascade + quota
|   |   |-- events.py            # POST /api/save, /api/dismiss — triggers EWMA update
|   |   |-- saved.py             # GET /saved — user saved papers
|   |   |-- onboarding.py        # GET /onboarding — onboarding wizard
|   |   |-- health.py            # GET /healthz/reranker — model deployment status
|   |
|   |-- recommend/               # Recommendation engine (Phase 2/4/6)
|   |   |-- __init__.py          # Module docstring
|   |   |-- profiles.py          # EWMA profiles (long/short/negative)
|   |   |-- clustering.py        # Ward clustering + medoids + adaptive threshold
|   |   |-- fusion.py            # Quota fusion (Phase 4)
|   |   |-- reranker.py          # LightGBM reranker + heuristic fallback
|   |   |-- diversity.py         # MMR reranking (exploration is drawn in recommendations.py)
|   |
|   |-- static/                  # CSS, images
|   |-- templates/               # Jinja2 + HTMX templates
|       |-- base.html            # Base layout
|       |-- index.html           # Home page with recommendations
|       |-- search.html          # Search page
|       |-- onboarding.html      # Onboarding wizard
|       |-- partials/            # HTMX partial templates
|
|-- docs/                        # Documentation (see section 2 for precedence)
|   |-- README.md                # Master doc index with reading order
|   |-- TASK-TRACKER.md          # Master task checklist (all phases)
|   |-- research/                # Research documents (01-06)
|   |   |-- 01-Vision-Instagram-for-Research.md
|   |   |-- 02-Recommendation-System-Blueprint.md
|   |   |-- 03-MultiInterest-Recommender-Architecture.md  # Has addendum with corrections
|   |   |-- 04-Technical-Roadmap-Legacy.md
|   |   |-- 05-Evolution-Of-Onboarding-And-Interests.md
|   |   |-- 06-Deep-Research-Verdict.md                   # SOURCE OF TRUTH
|   |-- phases/
|   |   |-- PHASE1-Zero-ML-Recommender.md
|   |   |-- PHASE2-Hybrid-Search-Plan.md                  # Prototype reference
|   |   |-- PHASE3-Hybrid-Semantic-Search.md               # ACTIVE PHASE 3 PLAN
|   |-- walkthroughs/
|       |-- 01-Phase1-Code-Tour.md
|       |-- 02-Phase2-MultiInterest-Recommender.md
|       |-- 03-Code-Summary-and-Test-Plan.md
|       |-- 04-Next-Steps-and-Phase-Plan.md               # MASTER ROADMAP
|
|-- notebooks/                   # Kaggle/Jupyter notebooks (reference only)
|   |-- README.md                # Notebook index + extracted schema details (the
|                                #   .ipynb files themselves are not in the repo)
|
|-- tests/                       # pytest suite: ~1,400 tests in 97 files (2026-10-21)
    |-- test_profiles.py         # EWMA profile tests (11)
    |-- test_clustering.py       # Ward clustering tests (10)
    |-- test_reranker_diversity.py # Reranker + MMR tests (13)
    |-- test_phase6_feature_wiring.py # Phase 6.1+6.2 feature wiring (9)
    |-- test_reranker_integration.py # Phase 6 LightGBM integration (7)
    |-- test_db.py               # SQLite schema tests
    |-- test_qdrant_svc.py       # Qdrant client tests
    |-- test_arxiv_svc.py        # arXiv service tests
    |-- test_integration.py      # Cross-module integration tests
    |-- test_user_state.py       # User state tests
    |-- test_saved.py            # Saved papers tests
```

**Modules planned for future phases:**
- None listed here yet. Add when new components are scoped.

### 5.6 Common commands

```bash
# Run the app (dev server with hot reload)
DEV_RELOAD=1 python run.py
# serves at http://127.0.0.1:7860 (port 7860 for HF Spaces compat)
# Plain `python run.py` runs WITHOUT reload — that is what the container uses.

# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_clustering.py -v

# Run the recommendation benchmark (hits live cloud services)
python scripts/benchmark_recommendations.py

# Install dependencies
pip install -r requirements.txt
```

### 5.7 Commits

- Conventional commits: `feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`.
- If a commit implements a decision from a doc, reference it: `feat(fusion): implement importance-weighted quota per doc 06`.
- Never commit secrets. Environment variables are read from `app/config.py` via `os.getenv()`.
- Phase 3 env vars: `GROQ_API_KEY`, `BGE_M3_MODEL`, `BGE_M3_DEVICE` (the `ZILLIZ_*` secrets are unused since 2026-11-13 and can be deleted). These are set in HF Spaces Secrets, not hardcoded.
- Qdrant env vars (already in config.py): `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION`.

---

## 6. How to update the docs

Architecture evolves. The agent will sometimes encounter decisions that need to be amended. Follow this protocol.

### 6.1 The golden rule

**Doc 06 is the primary architectural reference.** Docs 01-05 are historical. If a new decision contradicts 03/02/01/04/05, do not edit those — instead, either update doc 06 changelog or create a new doc (07+).

**Exception:** Doc 03 has an "Addendum" section at the bottom specifically for recording corrections from Doc 06. This addendum can be updated when new corrections are applied.

### 6.2 When the user makes a new architectural decision

1. Append a dated entry to the bottom of `docs/research/06-Deep-Research-Verdict.md` under a `## Changelog` section.
2. Format:
   ```
   ### YYYY-MM-DD — [short title]
   **Decision:** [the new rule]
   **Supersedes:** [which earlier doc/section, if any]
   **Rationale:** [why — 1-3 sentences]
   **Action items:** [what code changes are implied]
   ```
3. If the decision invalidates a section 3 rule in *this* `CLAUDE.md` file, also update section 3 to match.
4. Update the correction summary table in Doc 03 addendum if applicable.
5. Mention in the user-facing reply: "Logged in doc 06 changelog and updated CLAUDE.md."

### 6.3 When you discover a contradiction the user has not resolved

Do not silently pick a side. Surface it: "Doc 03 says X, doc 06 says Y, the code does Z. Which should I follow?" Then act on the answer and log per 6.2.

### 6.4 Editing other docs

You may edit docs 01-05 only to:
- Fix a typo.
- Update the addendum in Doc 03.
- Add a banner noting it is superseded.
- Nothing else. No content edits, no architectural revisions.

### 6.5 New docs

If a topic is too large for a 06 changelog entry, create `docs/research/07-[topic].md` and add it to the section 2 table in this file with priority and use/don't-use guidance. Do not create new docs without prompting from the user.

---

## 7. Quick reference card

| Question | Answer |
|---|---|
| Source of truth? | `docs/research/06-Deep-Research-Verdict.md` |
| Current state / plan? | `docs/CURRENT-STATE.md` / `docs/DISCOVERY-PLAN.md` |
| Recommendation fusion? | Importance-weighted quota with `F_min=3`, enforced on the pool AND the served order (see §3.1). |
| Search fusion? | RRF (hybrid search in Phase 3). |
| alpha_long? | `0.03` — in `app/recommend/profiles.py` |
| alpha_short? | `0.40` — in `app/recommend/profiles.py` |
| alpha_neg? | `0.15` — in `app/recommend/profiles.py` |
| MMR lambda? | `0.6` — in `app/recommend/diversity.py` |
| Cluster algorithm? | Ward, L2-normalized, Euclidean, best-silhouette cut (one interest below 0.12), `K_max=7`. In `app/recommend/clustering.py`. |
| Reranker? | Personalized heuristic by default; optional LightGBM/auto. |
| Latency budget? | <30ms end-to-end (compute only; metadata I/O excluded). |
| Cold start? | Hybrid: categories + seed papers + popularity fallback (Phase 5 complete). Author import removed from current roadmap. |
| When does behavioral take over? | ~10 saved papers. Currently: from 1 save, interests built from saves, asks and opens (one interest per paper below 5 papers, Ward from 5); EWMA single-vector is a fallback. |
| When to add CF? | 500+ users (Phase 9). |
| Current status? | Local implementation and validation are distinct from deployed status. See `docs/CURRENT-STATE.md`. |
| ArXiv ID type? | String. Always. `dtype=str` in pandas. |
| Embedding model? | BAAI/bge-m3, 1024-dim dense + sparse lexical weights, pinned to commit `5617a9f6` (`config.BGE_M3_PINS`; Dockerfile and ingest use the same). Loaded at startup in `app/embed_svc.py`. Graceful fallback if not installed. |
| How to run? | `python run.py` at http://127.0.0.1:7860 (port 7860 for HF Spaces compat) |
| How to test? | `python -m pytest tests/ -v` |
| Storage? | SQLite + periodic Turso replication of the user tables (interactions, profiles, clusters, onboarding, impressions, exposures, follows, library links), the monthly trend reports and the paid-for caches. |
| Deployment? | Hugging Face Spaces (Docker SDK, 16GB RAM, 2 vCPUs). Render abandoned (512MB too small for BGE-M3). |
| Forbidden in v1? | Redis, React SPA, real-time streaming, custom embedding fine-tuning, cross-encoder in recommendation hot path, DPPs, generative retrieval. |

---

*Last updated: 2026-12-30. Update this date when CLAUDE.md changes.*
