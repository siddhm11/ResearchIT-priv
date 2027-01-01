# ResearchIT architecture: verdict, evidence, and phased plan

**Bottom line up front.** The pure-behavioral position in Doc 03/05 is directionally right but structurally incomplete — the empirical record from every ablation I could find (Rashid 2002, Zhou 2011, Sun 2017, Nguyen 2024, Spotify 2025, Scholar Inbox 2025) says **item-level seeds + adaptive refinement beats both fixed-category questionnaires and pure-behavior-from-zero**, and onboarding cues remain a 4–37% lift even once behavioral data exists. The correct architecture for ResearchIT is a **three-layer hybrid**: a coarse arXiv-category multiselect for *filtering and prior*, seed-paper/ORCID import for the *initial behavioral profile*, and Ward clustering + medoid retrieval taking over as soon as the user crosses ~10 saved papers. Doc 05's "centroid-in-nowhere" argument is well-founded but overstated; the right takeaway is *never average across distant clusters*, not *never use subject vectors at all*. Doc 03's multi-medoid retrieval with RRF fusion has a real architectural fault — RRF lets the dominant cluster swamp minor interests, which is the exact failure mode Amin flagged — and should be replaced with **importance-weighted quota allocation with a minimum floor**, which is what Pinterest (PinnerSage "sample 3 medoids by importance"), Taobao (ULIM, RecSys 2025), and Pinterest again (Bucketized-ANN, SIGIR 2023) actually deploy. Below I resolve each contradiction across the five docs, flag the specific faults in Doc 03, give a worked example, and propose a restructured phase plan in which Phase 1 (zero-ML recommender) and Phase 2 (hybrid search) are repositioned as load-bearing infrastructure for the endgame rather than disposable scaffolding.

## The core verdict: hybrid, with behavioral doing the heavy lifting

Among the serious *persistent* academic recommenders, behavioral onboarding dominates: Semantic Scholar's Research Feeds require 5 library saves before recs appear, Google Scholar seeds from authored papers, arxiv-sanity-lite fits per-tag linear SVMs on TF-IDF once you start tagging, and Scholar Inbox (ACL 2025 Demos, Flicke et al.) — the closest direct analog to ResearchIT, also arXiv-scoped, also ~3M papers — uses a hybrid of author-name search, Scholar Maps for exploration, and active-learning rating prompts. **Zero of them use a fixed arXiv-category checkbox as the primary signal**. But zero of them are pure-behavioral either. Scholar Inbox explicitly frames its category-labeled map as *cold-start tooling*; ResearchGate uses free-text interests plus behavior; Spotify's onboarding artist-picker is seed-*items* not genres; Netflix's three-title onboarding is also items, not genres.

The empirical pattern is consistent. Rashid et al. (IUI 2002, "Getting to Know You", IUI Most Impactful Paper 2020) showed popularity × entropy item selection beats both pure popularity (users know it, but it's not diagnostic) and pure entropy (diagnostic, but users don't recognize the item); McNee et al. (UM 2003) found user-chosen seeds produce **higher retention than system-chosen seeds despite taking longer** — a direct retention argument for letting researchers pick their own seed papers. Zhou, Yang, Zha (SIGIR 2011, Functional Matrix Factorization) showed adaptive interview trees beat static elicitation by several RMSE points; Nguyen et al. (arXiv:2406.00973, 2024) confirmed adaptive two-phase elicitation still beats Rashid-style static popularity×entropy on MovieLens/Netflix in 2024. Sanner, Balog, Radlinski et al. (RecSys 2023, arXiv:2307.14225) found LLM-consumed **language-based preferences** ("I study mechanistic interpretability of transformers") are competitive with item-based CF in near-cold-start — suggesting a free-text interests box is worth more than category checkboxes. Spotify's own 2025 ablation ("Generalized User Representations", atspotify.com, Sept 2025) reports nDCG@50 drops 37.1% on favorite-artist clusters when modality encoders are removed but demographic and onboarding features stay — i.e. **behavioral dominates, but onboarding still contributes 4–12% even when behavior is rich**.

So Doc 05's pivot away from pure subject vectors was correct in direction but wrong in absoluteness. Fixed category centroids are a bad *primary* user model; they remain a useful *prior* for pool filtering, for cold-start days 1–3, and as categorical features for LightGBM reranking. The ISLE system (arXiv:2512.12760, 2025) — 1.73M arXiv+OpenAlex papers, BM25+MiniLM+RRF, uses OpenAlex topic tags as filters — is the most direct production-scale validation of "hybrid with taxonomy as filter, embeddings as signal."

## Is the centroid-in-nowhere argument actually correct?

Partially. The canonical demonstration is PinnerSage Figure 2 (Pal et al., KDD 2020): averaging embeddings for painting + shoes + sci-fi produces a vector closest to "energy-boosting breakfast," a topic related to none of the inputs. PinnerSage Table 1 quantifies this: on cosine ≥ 0.8 next-action prediction, a single decay-averaged vector achieves +25% over last-pin baseline, while an oracle 3-cluster representation achieves +98% — a ~4× gap that almost exactly matches Doc 05's folklore. The Weller et al. 2025 LIMIT benchmark (arXiv:2508.21038, Google DeepMind) formalizes this as a theoretical limit: a single dense vector cannot represent arbitrary top-k subsets, and state-of-the-art embedders including Gemini-Embedding and NV-Embed fail on constructed multi-topic queries. MIND/ComiRec/SINE/kNN-Embed ablations on Amazon Books and Taobao consistently show **15–30% Recall gains from multi-vector over single-averaged-vector**, with diminishing returns after K≈4.

**But the argument is overstated when applied generically**. Wieczorek et al. ("On the Unreasonable Effectiveness of Centroids in Image Retrieval", arXiv:2104.13643) show centroids work fine for *within-class* averaging (ReID, fashion). ColBERT token-pooling experiments (Clavié/Answer.AI, 2024) show pooling *similar* tokens at factor 2 retains 100.6% of retrieval performance, only dropping to 97% at factor 4. Brokos et al. (BioNLP 2016) used centroid-of-word-embeddings successfully for single-topic biomedical QA. The correct nuanced statement is: **averaging across distant semantic clusters drifts to unrelated regions; averaging within a coherent cluster is approximately lossless, sometimes beneficial**. This is exactly why PinnerSage clusters *first*, then uses medoids within clusters — the within-cluster representation collapse is fine, the across-cluster collapse is what kills you.

Practical implication: arXiv category tags (cs.CV, cs.CL, stat.ML) as features, filters, or auxiliary signals are empirically safe and validated (ISLE 2025; BioWordVec for MeSH in Scientific Data 2019; MedGraph 2022 showing hybrid > pure-embedding in biomedical IR). Using them as *primary user vectors to be averaged* is what's broken — which is exactly the thing Doc 01/02/04 proposed and Doc 05 correctly killed.

## Pinterest is moving away from Ward + medoids, but their reasons don't apply to you

Pinterest's lineage is well-documented through six papers: PinnerSage (KDD 2020, multi-embedding via Ward) → PinnerFormer/PinnerSAGE V3 (KDD 2022, **single 256-d embedding** via transformer + Dense All Action loss) → TransAct (KDD 2023, transformer on last 100 actions *inside* the ranker) → TransAct V2 (CIKM 2025, lifelong 16K-action sequences) → PinRec (arXiv:2504.10507, 2025, generative GPT-2-style retrieval) → PinFM (RecSys 2025, 20B-parameter foundation model with Deduplicated Cross-Attention Transformer). **Yes, Pinterest moved from multi-medoid retrieval to a single dense user vector**, and PinnerFormer beats PinnerSage-oracle R@10 0.229 vs 0.046 with a fraction of the storage. But **the reason is infrastructure, not quality**: PinnerFormer paper explicitly states multi-embedding scales poorly as a *downstream feature* — "storing 20+ 256-d float16 embeddings per row across billions of training rows is expensive" — because Pinterest has tens of ranking models consuming the embedding. ResearchIT has one ranking model and ~thousands of users; the multi-embedding storage cost is trivial. **Pinterest's motivation to abandon Ward+medoids does not apply to you**; PinnerSage's architecture remains the right reference design for a CPU-only, small-scale, multi-interest system.

PinnerSage's exact specification, which Doc 03 loosely follows, is: Ward hierarchical agglomerative clustering on pre-trained (frozen) PinSage pin embeddings over the last 90 days; medoid = arg min over cluster members of Σ ‖p_m − p_j‖²; cluster importance = Σ e^{−λ(T_now − T_i)} with **λ = 0.01** (λ = 0 pure frequency underperforms, λ = 0.1 too recent also underperforms); daily MapReduce batch + lightweight online inference on last 20 actions; **light user: 3–5 clusters, heavy user: 75–100 clusters** (no fixed K, dendrogram cut); at serve time sample **3 medoids proportional to importance**; candidates from each medoid flow to the downstream ranker (no RRF). This gives you exact numerical anchors: Doc 03's α_long=0.10 corresponds roughly to PinnerSage's λ=0.1 which they *rejected* as too recent-biased; if you're matching PinnerSage empirically, **α_long should be closer to 0.01–0.03, not 0.10**. This is a concrete parameter correction from the literature.

## The fusion fault in Doc 03: RRF lets the dominant cluster dominate

This is the most important engineering flaw to fix. Doc 03's plan is to issue K medoid queries and RRF-fuse the result lists. **RRF is the wrong fusion for this**. Cormack, Clarke, Büttcher's original SIGIR 2009 RRF paper designed it to fuse *different retrievers answering the same query* (BM25 + vector + Condorcet), where consensus is a strong signal. Across K *different* interest queries, consensus means "items near the centroid of your interests" — the exact thing multi-interest models exist to avoid. Bruch et al. (*An Analysis of Fusion Functions for Hybrid Retrieval*, SIGIR 2022) further show RRF improves Recall@K more than nDCG and loses to tuned convex combination when any labels exist.

PinnerSage itself does not use RRF. Per §5 of the paper, they sample 3 medoids proportional to importance, retrieve per medoid, and concatenate into the downstream ranker. Taobao's **ULIM** (Meng et al., RecSys 2025, arXiv:2507.10097) explicitly uses pointer-enhanced cascaded category-to-item retrieval with per-category parallel retrieval — the productionized quota approach, with reported +5.54% clicks and +11.01% orders. Pinterest's **Bucketized ANN Representation Learning** (SIGIR 2023, "Representation Online Matters") directly quotes the logic: bucketized retrieval ensures "minority-representation items are not dropped in the latter stages." ComiRec (KDD 2020) uses a controllable λ to merge K lists and still shows Recall gains over MIND — but with an *aggregation module*, not with RRF. Twitter's kNN-Embed (arXiv:2205.06205) draws candidates per cluster proportional to mixture weight — again quota, not RRF.

The correct fusion for ResearchIT, which I recommend replacing Doc 03's RRF plan with: normalize medoid importance scores to weights w_k = s_k / Σs_k; allocate F=30 feed slots as slot_k = max(⌊F·w_k⌋, F_min=3) with the remainder distributed by largest fractional part; deduplicate across lists by assigning each item to its highest-ranked list; LightGBM-rerank within each C_k and take top slot_k; merge; apply MMR (λ=0.6) over the union on BGE-M3 embeddings for fine-grained redundancy control; then apply the negative-profile penalty. This gives **importance-weighted quota with a floor** — a small NLP cluster can't be starved to zero slots even if a user's ML interest is 3× larger.

## Clustering specifics: Ward stays, with three corrections

Ward hierarchical clustering remains the right default for N=50–500 saved papers in 1024-d BGE-M3 space. At N=500, fastcluster takes under 50 ms and is deterministic. Alternatives: HDBSCAN handles noise (the −1 label is valuable for one-off saves) but degrades above ~50–100 dimensions and needs UMAP preprocessing — the Milvus HDBSCAN+BGE-M3 tutorial explicitly uses this pattern. Affinity propagation picks exemplars (medoids) automatically but is O(N²T) with convergence instability at damping/preference corners; Ward + k-medoids-per-cluster dominates it. K-means needs K and doesn't produce noise labels; GMM is ill-conditioned at 1024-d with N=500; spectral is overkill.

Three corrections to Doc 03. **First**, Ward in sklearn is Euclidean-only mathematically (Murtagh & Legendre, J. Classification 2014, require squared Euclidean); since BGE-M3 dense vectors should be L2-normalized, Euclidean and cosine are monotonically related via ‖a−b‖² = 2(1 − cos(a,b)), so *L2-normalize first, then Ward with Euclidean* gives the intended cosine behavior. If Doc 03's code does cosine Ward directly, it's silently wrong. **Second**, no fixed K; use a distance-threshold cut on the dendrogram with a cap at K_max = 20 for safety, sample top-3 by importance at retrieval — matching PinnerSage's production recipe where heavy users genuinely have 75–100 clusters. **Third**, cluster *assignment stability* is the real operational risk, not compute cost; persist cluster→medoid-paper-id mapping across reclusterings and use Hungarian matching against previous medoids on each recluster to maintain cluster IDs. At K ≤ 20 this is trivial and prevents UI churn where a user's "NLP cluster" suddenly gets renamed to cluster_7 tomorrow. Recompute nightly on the full 90-day window, patch online for the last 20 interactions — the PinnerSage two-pronged recipe.

Medoid vs centroid is empirically validated in production (PinnerSage online A/B: +4% Homefeed engagement, +2% propensity, −75% serving cost via medoid caching). Medoids are the right choice; Doc 03 is correct on this point.

## Reranking, diversity, evaluation: concrete recommendations

**LightGBM lambdarank is still correct for 2025–2026.** Semantic Scholar's production stack explicitly uses it: per Kinney et al. (arXiv:2301.10140, 2023), "Results are limited to 1000 matches, which are reranked using a trained LightGBM model." LightGBM with ~30–50 features on 500 candidates inferences in tens of microseconds per item on CPU — well under 1 ms total — leaving your entire 30ms budget for retrieval and diversity. The ACM RecSys Challenge 2024 (Ekstra Bladet news) was won with LightGBM lambdarank + feature ensembles. Doc 03's 2–5 ms estimate is actually pessimistic; real cost is sub-millisecond.

Training signal with no real users: bootstrap with citation-graph pseudo-labels exactly as SPECTER (Cohan et al., ACL 2020), SciNCL (Ostendorff et al., EMNLP 2022), and SciRepEval (Singh et al., EMNLP 2023) do — treat each paper as a query user, its cited papers = relevance 2, co-cited = relevance 1, random = 0. Supplement with author-as-user simulation: each author's first N papers form their profile, their next M papers' citations are held-out positives. These are established protocols, not hacks.

**Cross-encoder reranking on CPU is not viable in the hot path** at your latency target. Consolidated numbers from FlagEmbedding docs and multiple 2024–2026 benchmarks: `bge-reranker-v2-m3` (278M params) runs ~8 ms per pair on CPU fp32, meaning 50 pairs ≈ 400 ms, 100 pairs ≈ 800 ms — far over the 30ms budget. `ms-marco-MiniLM-L-6-v2` at ~2–4 ms per pair still costs 100–150 ms for 50 pairs. Only `ms-marco-TinyBERT-L-2-v2` (~0.3 ms/pair, ~15 ms for 50) or `jina-reranker-v1-turbo-en` fit. Doc 03's Phase 5 plan to add `BGE-reranker-v2` to the hot path is the second concrete architectural fault; if you want a cross-encoder signal, distill BGE-reranker-v2 offline into a TinyBERT student and use it as a LightGBM feature on top-20 only. Use the full BGE-reranker only for generating pseudo-labels in training, never at serving time. FlashRank uses this distillation recipe and keeps ~95% of teacher nDCG@10 at ~1/10 the latency.

**MMR λ=0.6 is a reasonable default** but the evidence across summarization, e-commerce, and search puts the sweet spot anywhere from 0.3 to 0.7 depending on the precision/discovery trade. For an academic feed, high-intent users value precision, so 0.5–0.7 is defensible — tune on offline nDCG@10. DPPs (Chen, Zhang, Zhou, NeurIPS 2018; pass Culture, arXiv:2509.10392, RecSys 2025) deliver 2–5% engagement lifts over MMR but require a learned kernel and more data; defer to v2. Pinterest replaced DPP with Sliding Spectrum Decomposition in early 2025 — DPP is no longer state-of-the-art even at Pinterest — so don't over-commit to it. Category-quota (which you already have from the fusion change above) plus MMR over the union is the right stack.

**Evaluation**. Report nDCG@10 as primary, Recall@50 as secondary, HR@10 as a sanity check, plus ILS (intra-list similarity), category entropy, and a "novel-in-top-10" count for diversity/discovery. This matches the SciDocs (Cohan et al., ACL 2020) and SciRepEval (Singh et al., EMNLP 2023) conventions. For benchmarks, use **unarXive 2022** (Saier et al., arXiv:2303.14957) — all arXiv with structured citations, best match for your 1.6M corpus — plus S2ORC (Lo et al., ACL 2020) and the Konstanz citation-recommendation benchmark (Maharjan, arXiv:2412.07713, 2024) for time-split protocols. Skip CiteULike (obsolete). Note Bruch et al.'s SIGIR 2022 caveat: RRF tuning optimizes Recall more than nDCG, so if you evaluate fusion choices use nDCG@10 as the tie-breaker — another reason the RRF → quota switch is well-founded.

**Negative signals**. Doc 03's EWMA negative profile with α=0.15 is a reasonable engineering pattern but is **not a named academic method**; the closest published analogs are eVSM (Musto 2011) and Pone-GNN's disinterest embeddings (TORS 2024). The definitive industrial reference is YouTube's 2023 paper (Xia et al., arXiv:2308.12256): using dislikes only as *input features* reduces similar recs by 22%; using them as *both input features and training labels* (negative loss target) reduces similar-content rate by **60.8%** and creator-similarity by 64.1% — a 3× gain from the richer treatment. Spotify's 2024 work (Wilm et al., arXiv:2406.04488) and Park et al.'s Pone-GNN (TORS 2024) confirm dual positive/negative embeddings beat single-encoder negative sampling. Recommended three-layer design: session-level hard filter (never re-show dismissed items in the same session); short-term item penalty at rerank `score -= α · exp(−Δt/τ_neg)` with τ_neg = 7–14 days; long-term EWMA "negative medoid" per user with MMR-style subtraction `final_score = λ·sim(cand, pos_medoid) − (1−λ)·sim(cand, neg_medoid)`. Generalize to category-level: if ≥3 dismissals hit the same arXiv category within a week, suppress that category for 2 weeks. Once you have ≥10K dismissals, retrain LightGBM with dismissals as negative labels (YouTube's 22% → 60% gain).

## Worked example: a user saves 5 papers

Suppose a new user signs up, ticks cs.LG and cs.CL on the category onboarding, pastes their ORCID so the system ingests their 4 authored papers (frozen BGE-M3 embeddings), and saves 5 papers manually: three on retrieval-augmented LLMs, two on diffusion models for image generation.

Day 1 at signup: the 9-paper profile (4 authored + 5 saved) triggers Ward clustering with L2-normalized BGE-M3 vectors. The dendrogram cut at cosine-distance threshold 0.35 produces two clusters — RAG/NLP (5 papers) and diffusion (2 papers); the remaining 2 authored papers on older topics become a third small cluster. Medoids are the three papers minimizing sum-of-squared-distances within each cluster, stored as paper IDs only (cacheable across users). Importance scores use EWMA with α_long=0.03 — correcting Doc 03's 0.10, which PinnerSage empirically rejected as too recent-biased — producing weights roughly 0.55 / 0.30 / 0.15.

Feed request: the system issues three independent ANN queries against Qdrant (dense) + Zilliz (sparse), one per medoid, retrieving top 200 each. For a 30-item feed, slot allocation gives 16 / 9 / 5 but the floor F_min=3 is respected (already satisfied). LightGBM lambdarank scores each candidate with features: max/mean/top-3 BGE-M3 cosine to medoid, sparse score, log-citation-count, age-decayed citation velocity, arXiv primary-category match to medoid, author-overlap count with saves, citation-graph overlap with saves (second-order). Per-cluster top-16/9/5 are picked, items appearing in multiple lists are assigned to their highest-ranked cluster (dedup). MMR with λ=0.6 runs over the merged 30-item set on BGE-M3 embeddings to smooth any within-quota redundancy (e.g., three near-duplicate RAG surveys get diversified). A negative-medoid penalty subtracts a fraction of similarity to the user's dismissed-items EWMA centroid. Final 30-item feed is served. End-to-end CPU latency on a modest instance: Qdrant+Zilliz queries ~10 ms combined (3 parallel), LightGBM rerank ~1 ms, MMR ~2 ms, quota + dedup ~0.5 ms, negative-profile penalty ~0.5 ms — comfortably under the 30 ms budget.

Day 30: the user has saved 80 papers and dismissed 25. Ward recluster produces 4–5 stable clusters; Hungarian matching against yesterday's medoids preserves cluster IDs for UX consistency. The onboarding category filter is now only used as a LightGBM categorical feature and a pool-prefilter when a cluster is small; the user's behavioral signal dominates. Category-level negatives suppress `cs.IR` for two weeks after the user dismisses 4 retrieval-systems papers in a row. This is the pure-behavioral regime Doc 03/05 describes, reached cleanly because the first-session experience was bootstrapped by the explicit filter rather than requiring 5 saves before any rec appears (the Semantic Scholar drop-off trap).

## Restructured phases

Amin's question 2 was whether Phase 1 (zero-ML) and Phase 2 (hybrid search, done) serve the endgame. They do, but the sequencing should change.

**Phase 0 — already complete**: hybrid BGE-M3 dense + sparse + RRF on Qdrant + Zilliz, 1.6M papers. Keep RRF *for search* (it's correct for fusing different retrievers over the *same* query); replace it with quota *for recommendations* (different queries over the same user).

**Phase 1 reframed — cold-start scaffolding, not throwaway**. Build the onboarding pipeline that will still be used at month 12: (a) arXiv category multi-select (5-second coarse filter and LightGBM feature), (b) ORCID / Semantic Scholar ID / Google Scholar author-name import that ingests authored paper embeddings as initial seeds, (c) "add 5 seed papers" library seeder, (d) a simple popularity-per-selected-category feed for the first session if users skip all three. This replaces Doc 03's implied "start empty, wait for saves" plan and addresses the Semantic Scholar empty-library trap. Infrastructure: SQLite is fine initially; migrate to Supabase when you cross 10 concurrent writes/sec. Stick with Render.

**Phase 2 reframed — behavioral profile and Ward clustering, the core recommender**. Implement the full PinnerSage-style profile: Ward + L2-normalized Euclidean clustering with dendrogram-threshold cut (cap K_max=20), medoid selection, importance scoring with α_long=0.03 (not 0.10), α_short=0.40, α_neg=0.15; Hungarian-matched stable cluster IDs; nightly batch + online patches. Retrieval: 3 medoids sampled by importance, K separate Qdrant+Zilliz queries, **importance-weighted quota fusion with F_min=3, not RRF**. Reranking: LightGBM lambdarank with ~30 features including arXiv category match, citation-graph overlap, author overlap, recency; trained initially on SPECTER/SciNCL-style citation-graph pseudo-labels + author-as-user simulation on unarXive 2022. Diversity: MMR λ=0.6 over the union. Negatives: session hard-filter + short-term item penalty + long-term EWMA negative medoid with MMR-style subtraction + category-level suppression.

**Phase 3 — evaluation and tuning before users scale**. Time-split citation-prediction evaluation on unarXive 2022 and S2ORC; author-as-user simulation for personalization metrics; nDCG@10 primary, Recall@50 secondary, HR@10 sanity; ILS + category entropy + novel-in-top-10 for diversity. Tune MMR λ, cluster cut threshold, and EWMA alphas against nDCG@10. Use SciDocs and SciRepEval as published benchmarks for comparison against SPECTER2 baselines.

**Phase 4 — Claude-generated interest summaries and distilled cross-encoder rerank**. Claude API generates human-readable per-cluster summaries ("You're reading about retrieval-augmented generation, particularly evaluation and hallucination") stored with medoids for UI. Offline, distill `BAAI/bge-reranker-v2-m3` into a TinyBERT-L2 student (FlashRank recipe); deploy on top-20 post-LightGBM as a feature, keeping hot-path latency under 30 ms. Do **not** put full BGE-reranker-v2 in the hot path.

**Phase 5 — exploration and collaborative filtering**. Epsilon-greedy exploration (5–10% of slots) against a budget of novel-category items — mirrors Spotify's BaRT (McInerney et al., RecSys 2018) and Pinterest's Warmer-for-Less (arXiv:2512.17277, 2025). LightFM / collaborative filtering when you cross the 500-user threshold Doc 03 mentions. At that scale, retrain LightGBM with dismissals as negative labels (YouTube's 3× gain).

**Phase 6 — optional upgrades, only if warranted**. Semantic IDs / TIGER-style generative retrieval (Rajput et al., NeurIPS 2023; ActionPiece, arXiv:2502.13581, Feb 2025) becomes interesting at ≥10⁵ users with rich sequence data; PinnerFormer-style single-vector transformer user models become relevant only if you ship many downstream models consuming user embeddings; DPPs with learned kernels over MMR become worth the complexity only with substantial engagement data. None of these belong in the first 12 months.

## Contradictions across Docs 01–05, resolved

Doc 01/02/04 advocate explicit subject vectors as primary user models; Doc 05 pivots to pure behavioral citing four problems (taxonomy limits, granular specificity, drift, centroid-in-nowhere); Doc 03 commits to pure behavioral with Ward + medoids + RRF. **Resolution**: all four Doc-05 objections are valid *against subject vectors as the primary vector*; none are valid against subject labels as *filters, features, and cold-start priors*. Use subject taxonomy for the first three things, use behavioral medoids for the primary user representation. This gives both 01/02/04's first-session usability and 03/05's long-run personalization.

Doc 03's α_long=0.10 contradicts PinnerSage's empirical λ=0.01 optimum with λ=0.1 explicitly rejected as too recent-biased; **resolution**: α_long=0.03 (split the difference toward PinnerSage's finding); keep α_short=0.40 and α_neg=0.15 as reasonable. Doc 03's RRF fusion contradicts PinnerSage's importance-weighted sampling, ComiRec's controllable aggregation, Taobao ULIM's quota, and Pinterest Bucketized-ANN's quota — every production multi-interest system uses quota, not RRF; **resolution**: importance-weighted quota with floor F_min=3. Doc 03's BGE-reranker-v2 in the hot path contradicts CPU latency reality (~800 ms for 100 pairs); **resolution**: distill offline, use TinyBERT student as LightGBM feature. Doc 03's LightFM deferral is correct (≥500 users is the right threshold). Doc 03's MMR λ=0.6 is a defensible default; tune on nDCG@10.

## Flagged architectural faults in Doc 03

Four concrete faults, in order of impact. First, **RRF fusion across K medoid queries** lets dominant clusters dominate — replace with importance-weighted quota + F_min floor + MMR smoothing. Second, **α_long=0.10 is empirically too aggressive** — PinnerSage's rejected value — drop to 0.03. Third, **BGE-reranker-v2 in the serving path is infeasible on CPU at 30ms** — distill offline or drop. Fourth, **cosine Ward is not mathematically Ward** if run directly; always L2-normalize first and use Euclidean Ward, or explicitly use `linkage='average', metric='cosine'` and accept the small cluster-size-regularity loss. Minor: no Hungarian-matching for cluster ID stability will cause UI churn as users save new papers.

## What changes if this verdict is right

The implementation surface looks almost identical to Doc 03 from 50 feet away — Ward clustering, medoid representatives, EWMA dynamics, LightGBM rerank, MMR diversity, Supabase/Render infra — but three subsystems differ in ways that determine whether the system actually works for multi-interest users: the fusion step switches from RRF to importance-weighted quota with a floor, the onboarding gains a coarse category filter + ORCID/seed-paper import that make the first session functional without contradicting the long-run behavioral vision, and the reranking stack uses LightGBM as the terminal CPU-path reranker with any cross-encoder signal distilled offline rather than at serving time. The system Amin built so far (hybrid search on Qdrant + Zilliz) is load-bearing infrastructure for Phase 2, not scaffolding, because the *search* RRF fusion is correct even though the *recommendation* RRF fusion is not — these are different problems with different correct answers. The strongest evidence for this architecture is that it's what Pinterest (with 1000× more users), Scholar Inbox (with the same arXiv domain and 3M papers), Taobao ULIM (with the same quota pattern at billion-scale), Semantic Scholar (with the same LightGBM terminal reranker), and the empirical onboarding literature since Rashid 2002 all converge on — hybrid, quota-merged, behaviorally-dominated, with explicit signals as priors not primary vectors.

## Changelog

### 2026-07-30 — Corpus freshness becomes a first-class constraint
**Decision:** The corpus is no longer treated as a fixed snapshot. arXiv ingestion is a standing requirement, and corpus recency ranks above further ranking-model work in priority.
**Supersedes:** Nothing explicitly, but it reorders the Phase 7-9 roadmap: Phase 8 (reranker retrain) is now gated behind Phase 7 (freshness + persistence).
**Rationale:** Measured 2026-07-30, the newest paper in the index was published 2025-05 while live arXiv holds 290,672 papers in our configured categories that we lack. For cs.AI, arXiv published nearly half again as many papers in that window as the entire index contains. No ranking improvement can surface a paper that is absent, so the ceiling on recommendation quality is currently the data, not the model.
**Action items:**
- `scripts/ingest_arxiv.py` + `scripts/ingest_backends.py` — fetch, encode, upsert to all three stores.
- New embeddings must reuse the original text construction (`title[:256] + abstract[:1024]`, `max_length=512`) so they share the existing vectors' distribution.
- Stored abstracts are no longer truncated. The 500-char cap left 90.0% of rows cut off, discarding ~60% of each abstract from the cross-encoder's input.
- Full plan and capacity analysis in `docs/phases/PHASE7-Data-Freshness-And-Capacity.md`.

### 2026-07-30 — Do not evict pre-2010 papers to reclaim disk
**Decision:** Rejected as a capacity remedy. Disk pressure is addressed by narrowing ingest scope, not by deleting history.
**Rationale:** Removing all 180,197 pre-2010 papers frees only 0.46 GB against the 0.75 GB the ingest needs, so it does not even net out. It is also expensive and irreversible: 86% of those papers have citations, 17,776 have 100+, and the damage concentrates in quant-ph (35,763), astro-ph (30,329), hep-th and mathematics — fields whose literature ages slowly and which our onboarding taxonomy offers as first-class choices. Those users would lose the foundations of their field while ML users lose nothing.
**Action items:**
- If disk is genuinely constrained, narrow ingest to the 8 core CS/ML categories (170,668 papers, 0.44 GB) instead.
- Settle the disk-usage measurement discrepancy in PHASE7 §4.2 before any deletion is considered again.

### 2026-05-29 — Direct BGE Cross-Encoder Search Reranker Integration
**Decision:** BAAI/bge-reranker-v2-m3 (cross-encoder) is integrated into the Search hot path.
**Supersedes:** Section "Reranking" (above) which strictly forbade BGE-reranker on serving path due to latency.
**Rationale:** The user explicitly requested to bypass the latency restrictions for high-relevance search. To minimize CPU latency impact on the HF Spaces free tier (2 vCPUs), BGE Cross-Encoder reranking is constrained strictly to the top-20 candidates fetched by RRF. This limits the extra latency to ~150-250ms while delivering premium-tier semantic relevance.
**Action items:**
- Implemented `app/reranker_bge_svc.py` to lazily manage and execute FlagReranker.
- Eagerly warmed up BGE Reranker in `app/main.py` lifespan alongside BGE-M3.
- Integrated BGE reranking stage in `app/hybrid_search_svc.py` after RRF and scaled its logit scores into RRF-compatible probabilities using a sigmoid function.
- Updated `app/templates/partials/search_results.html` to display "BGE Rerank" timing in the search pipeline breakdown view.
### 2026-08-12 — Keep RRF for search, but stop calling it settled
**Decision:** Search continues to use RRF. Section 3.1's rule stands, with its
justification narrowed: RRF is retained for robustness, not because it is the
higher-relevance choice. Revisit once the sparse arm is live and an evaluation
harness exists.
**Supersedes:** Nothing yet. This records a contradiction rather than resolving
it, per CLAUDE.md §6.3.
**Rationale:** OpenSearch's published BEIR comparison has rank-based RRF scoring
**3.86% lower NDCG@10 on average** than tuned score normalization, and **4.81%
lower on SciDocs** — the dataset closest to this corpus (RRF 0.1525, min-max/L2
normalization 0.1602). On SciDocs plain BM25 (0.155) also beat RRF hybrid. The
usual defence, that RRF is cheaper, does not hold either: the same benchmark
puts it 1.62% ahead at p50 and −0.033% on CPU, so the relevance cost buys
essentially nothing in latency.

Against that: the measurement is someone else's corpus and someone else's
retrievers, and normalization only wins *tuned* — untuned weights can lose to
RRF outright. This project currently has no ground truth to tune against beyond
a 60-query known-item set, so switching now would mean fitting fusion weights to
60 queries, which overfits more reliably than it improves.

Note the sharper implication of the same table: search today runs the dense arm
alone, and dense-only scores **0.1075** on SciDocs — 33% below the best hybrid.
The fusion strategy is not the biggest lever; the missing sparse arm is.
**Action items:**
- Land the `[PENDING]` lexical arm (Zilliz sparse → FTS5) from PHASE8 §1 first.
- Build the evaluation harness before touching fusion. Scholar Inbox's released
  ratings and SciRepEval are both candidate ground truth (both unverified —
  confirm before building on them).
- Only then A/B RRF against weighted score normalization on this corpus, and
  sweep `SEARCH_RRF_K` (currently 60) rather than leaving it at the copied
  default.
- If normalization wins on our own data, update section 3.1 and this changelog
  together.

### 2026-08-12 — Accept the 510-paper gap between the vector shards and the sidecar
**Decision:** Not fixing it now. Documented, not chased.
**Rationale:** `/healthz/shards` totals 1,798,838 vector points (899,456 +
697,131 + 202,251) against 1,799,348 rows in the metadata sidecar — a 510-paper
gap, 0.03% of the corpus. Those papers are reachable by lexical/FTS5 lookup and
invisible to vector search. At that scale it cannot move any retrieval metric,
and the diagnosis (which 510, and why) costs more than the outcome is worth
while the sparse arm is still unbuilt.
**Action items:**
- Fold a reconciliation check into whatever ingest work Phase 7 produces, rather
  than writing a one-off script for it now.
- Re-measure after the next ingest. A gap that *grows* is a broken ingest and is
  worth stopping for; a static 510 is not.

### 2026-08-12 — Cold-start feed churn: impression memory + epsilon-greedy Tier 0
**Decision:** Tier 0 (zero-interaction cold start) drops papers it has already
shown the user, then fills slots epsilon-greedily at eps=0.25, logging the true
selection probability. Tiers 1-3 record impressions but do not yet use them.
**Supersedes:** The Tier 0 branch of the Phase 5 cold-start design, which sorted
deterministically with `explore: []` and logged `propensity=1.0`.
**Rationale:** Measured on the deployed pipeline: a new cs.LG+cs.CL user
refreshing the feed received byte-identical papers in identical order,
indefinitely. `seen` tracks only saves and dismissals, so a reader who refreshes
without clicking anything is remembered as having done nothing. Separately,
`propensity=1.0` is a policy with no support over unchosen actions, so none of
that data could ever support the IPS/SNIPS/DR analysis §3.11 exists to enable.

Refresh for a triage feed should mean "what else have you got", not "shuffle" --
reordering the same ten papers is more disorienting than leaving them still --
so the churn comes from progressive discovery (impression memory), with only a
light stochastic component on top.

epsilon-greedy rather than Plackett-Luce/softmax specifically because its
propensities are exactly computable, in the form §3.11 already documents
("n_explore/pool_size for exploration"). A stochastic ranking policy needs
approximated top-k marginals, and an approximate propensity is a silently biased
estimate later.

**Scope note:** §4 lists epsilon-greedy under Phase 9 (gated on 500+ users).
Only the exposure-randomisation half is implemented; there is no bandit and
nothing learns from outcomes, which is the part that genuinely needs users. What
is borrowed early is what fixes a feed that never changed.

**Measured after the change:** 5 refreshes x 10 papers = 50 distinct papers,
zero repeats (was: 10 papers, repeated forever).
**Action items:**
- Extend impression memory to Tiers 1-3, which are also deterministic given an
  unchanged profile. Data is already being recorded for them.
- Revisit eps once real engagement exists; §4's 0.05 for established users is
  the intended second value.
- feed_impressions is deliberately not replicated to Turso; if restart-repeats
  become a complaint, that is the knob.

### 2026-08-12 — Turso trending fallback was missing its recency filter
**Decision:** Fixed. The Turso path now applies TRENDING_RECENCY_MONTHS, with an
unwindowed fallback in the same round trip for thin categories.
**Rationale:** `local_meta.fetch_trending` (sidecar) windowed correctly, but the
Turso SQL fallback had no date predicate at all -- it was a pure all-time
citation sort, which is exactly what the comment on TRENDING_RECENCY_MONTHS
forbids ("the same canonical papers to every user forever"). Reproduced: a new
user was served Attention Is All You Need, BERT, GPT-3, word2vec x2, Bahdanau,
RoBERTa, GRU, T5 and Seq2Seq -- nothing newer than 2020 -- labelled "trending".

Production was unaffected because the sidecar is present, which is what made
this dangerous: the Dockerfile treats a failed sidecar download as non-fatal and
falls back here, so the trigger is silent. Nothing errors; the feed just
regresses to a museum.
**Action items:**
- `update_date` is the last-revision date, not the publication date the sidecar
  derives from the arxiv id, so the two paths window slightly differently.
  Acceptable for a fallback; worth unifying if the fallback ever becomes primary.

### 2026-08-16 — Quota binds the served order, not just the candidate pool
**Decision:** The importance-weighted quota of §3.1 is now enforced at two points, not one. `merge_quota_results` interleaves clusters on a proportional stride schedule instead of concatenating their blocks, and a new terminal stage, `fusion.enforce_quota_on_ranking`, re-derives the cross-cluster arrangement of the final feed from importance after rerank and MMR have run. Order *within* a cluster remains entirely the ranker's; only the arrangement *across* clusters is quota's to decide.
**Supersedes:** Nothing in the quota formula itself — allocation is unchanged. It corrects the implicit assumption that bounding the pool's composition also bounds the page's.
**Rationale:** Quota held in the pool and then dissolved before the screen. Two mechanisms destroyed it, and neither was visible from any single stage's tests:

  1. The merge emitted all of cluster 0, then all of cluster 1. `reranker.compute_features` sets feature 1 (`candidate_position`) from the index in that merged list and feature 35 (`position_inverse`) from `1/(pos+1)`, which `heuristic_score` — the live scorer, since `RERANKER_MODE` defaults to `heuristic` — weights at 0.10. Fusion order was therefore laundered into a relevance signal: the merge decided position, position inflated the score, the score decided the feed.
  2. Even with a correct merge, `rerank_candidates` sorts globally and `mmr_rerank` selects greedily. Both are blind to clusters and both reward the high similarity the dominant cluster produces, so a long-term EWMA profile leaning one way dragged every score with it.

Measured on a synthetic two-interest user, first page of ten, before → after: importances `[0.75, 0.25]` gave `{0:10}` → `{0:8, 1:2}`; `[0.6, 0.3, 0.1]` gave `{0:10}` → `{0:6, 1:3, 2:1}`; `[0.5, 0.5]` — two *equally* important interests — gave `{0:10}` → `{0:5, 1:5}`. Verified against the live pipeline, which now serves the computed importance ratio exactly (85/15 importance → 8/1 cards).

Interleaving is proportional rather than strict round-robin on purpose: one-each alternation would hand a 25% interest half the head of the list, over-serving it as badly as block ordering under-served it.
**Action items:**
  - `_RANKER_VERSION` bumped to `v9.0_served_quota`. Tier 1 orderings before and after are not comparable; any A/B or IPS analysis must partition on it.
  - `mmr_rerank` was vectorised in the same pass — 7-9 ms → 0.20 ms for the n=100, k=60 pool it is actually called with, bringing the stage inside the §3.8 budget it had been violating. Verified identical output to the previous implementation over 60 randomised trials.
  - **Open, deferred to Phase 7:** cluster importance is `sum(1/(i+1))` over save *position* (`clustering.py`), which is steeply top-heavy — an even five-and-five save split yields 78/22, and the ratio is decided by save order rather than elapsed time. The serving quota now faithfully transmits whatever that formula produces, which makes its bias directly visible in the feed for the first time. Candidates if it needs softening: `1/sqrt(i+1)` (even split → 64/36) or true time decay. Left unchanged deliberately — it is a documented hyperparameter and there is no ground truth to tune it against until the eval harness exists.

### 2026-08-21 — MMR runs WITHIN each interest, not across them
**Decision:** MMR is applied per cluster against that cluster's own slot budget, and the per-cluster selections are then interleaved on the stride schedule. The single global `mmr_rerank` over the merged pool is gone for multi-cluster users; the single-cluster path is unchanged. `enforce_quota_on_ranking` stays as a final correction for rounding and exhausted groups.
**Supersedes:** Nothing in §3.5's parameters — λ stays 0.6. It corrects an implementation that contradicted §3.5's own division of labour: *"Quota (3.1) handles cross-cluster diversity. MMR handles within-quota redundancy."*
**Rationale:** A global MMR is cluster-blind **and it truncates**, which together made it the last stage to destroy quota. Measured on a live two-interest user: the merge handed MMR a correct 61/39 pool; MMR selected 39 papers from the dominant interest and exactly **1** from the other, dumping the remaining 60 minority papers into the exploration pool. The 2026-08-16 serving-order fix could not repair that — by the time it ran there was a single minority paper left to arrange. This is the same defect as the concatenating merge, one stage further down: quota honoured in the pool, then discarded before it reached the reader.

After the change, the same user's ranked pool went from `{minority: 1, dominant: 39}` to `{minority: 34, dominant: 22}`, and the first ten served went from 1/7 to **6/4** against an importance entitlement of 6.1/3.9. Verified live end-to-end: a user whose persisted importances were 85/15 is served 8/2.
**Action items:**
  - `_RANKER_VERSION` → `v9.1_per_cluster_mmr`. Not comparable with v9.0 or earlier.
  - Exploration is now drawn from a pool that is no longer a dump of one starved interest — worth revisiting whether uniform sampling over it is still the right choice.

### 2026-08-21 — Per-candidate cluster identity was silently broken (§3.10)
**Decision:** Cluster lookups go through a `{cluster_idx: cluster}` map. Indexing the `clusters` **list** by `cluster_idx` is a bug, and is now guarded by a test.
**Supersedes:** Nothing — this restores the §3.10 invariant that was already meant to hold.
**Rationale:** `compute_clusters` assigns `cluster_idx` from `enumerate(unique_labels)` (clustering.py:200) and then re-sorts the list by importance (clustering.py:208); `stabilize_cluster_ids` reassigns the ids outright to keep them stable across reclusterings. So the id and the list position diverge — measured as a mismatch on **every** cluster of a 3-cluster user. `recommendations.py` indexed the list by id in two places, so candidates were scored with another cluster's importance and medoid, corrupting LightGBM feature slots 23 and 24 exactly for the minority-interest papers §3.10 exists to protect.
**Action items:** Guarded by `test_cluster_idx_is_not_a_list_position` and `test_router_looks_up_clusters_by_id_not_position`.

### 2026-08-21 — The long-term profile was one paper, and most updates never landed
**Decision:** Three changes to `app/recommend/profiles.py`, none of which touches α.
  1. **Running-mean warmup.** `α_effective = max(α, 1/(count+1))`, converging to the documented α at 33 saves.
  2. **The stored accumulator keeps its magnitude.** `load_profile` normalises on read; `load_profile_raw` feeds the update path.
  3. **Per-user serialisation** of the read-modify-write, via a `WeakValueDictionary` of `asyncio.Lock`.
**Supersedes:** Nothing in §3.2 — `ALPHA_LONG_TERM` remains 0.03, and the steady state is bit-for-bit the documented EWMA. What changed is the startup transient and the concurrency behaviour.
**Rationale:** The long-term profile is the largest term in `heuristic_score` (0.40), the relevance axis MMR selects against, and the entirety of Tier 2. The UI calls it "the overall profile built from your saved papers". It was neither built from them nor overall.

*Startup.* A plain EWMA seeded with its first observation never escapes it. Because the profile was L2-normalised after every step it always had unit magnitude, so each new paper got a fixed 3% pull against a full-strength incumbent. Measured with the real function over near-orthogonal saves, `cos(profile, first_save)` was 0.996 after ten saves and **still 0.982 after forty**.

*Normalisation.* The magnitude of a running mean of unit vectors encodes how much those vectors agree — measured 0.989 for one tight interest, 0.565 for three, 0.214 for an incoherent library. Rescaling to 1 after every step destroyed that and re-inflated the incumbent. For a three-interest user over twenty saves, `cos(profile, centroid)` was 0.726 normalising each step against 1.000 accumulating. No consumer needed the unit form — the reranker, MMR and Qdrant all normalise defensively — so only the stored accumulator changed.

*Concurrency.* Every update is a read-modify-write across two awaits, unserialised. Ten concurrent saves for one user left `interaction_count` at **1**. The live database carried exactly that signature: users with 10 saves holding profile counts of 2, 4 and 6. Saving several papers quickly is the normal way to use this product, so most of what a new user told the system was discarded. Separately, the background task was passed to `asyncio.create_task` with no reference retained, which asyncio documents as collectable mid-flight; it is now held in a set until done.

Combined effect, three interests over twenty saves: `cos(profile, centroid)` 0.446 → 1.000, `cos(profile, first_save)` ~0.99 → 0.61 (≈1/√3, the correct value for one of three equal clusters).
**Action items:** Existing profiles self-heal — a stored unit vector is a valid accumulator and its `interaction_count` feeds the warmup, so no migration is needed.

### 2026-08-21 — Exploration draws from the far half of the leftovers
**Decision:** The exploration pool keeps the half furthest from the long-term profile before shuffling.
**Rationale:** The pool is by construction "everything the ranker just rejected" — the next-best matches to the user's own clusters — and the card labels those "Something different". Sampling uniformly served slightly-worse versions of what the reader already sees under a label claiming the opposite. Restricting to the far half costs nothing, since the embeddings and profile are already in hand, and keeps the draw random so §3.11's propensity arithmetic stays exact.
**Action items:** This is not true serendipity: every candidate was retrieved by one of the user's own medoids, so the pool contains nothing from outside their neighbourhoods. That needs a retrieval the pipeline does not currently make.

### 2026-08-21 — Signal integrity and resource fixes (batch)
**Decision:** Five independent corrections, each verified by reproduction before the change.

**1. Un-saving is not disliking.** "Remove" on a saved card posted to `/not-interested` because that was the only unwind path that existed, so correcting a misclick was logged as `not_interested`, added to the negative deque, and folded into the negative EWMA profile the ranker subtracts at 0.15. New `POST /api/papers/{id}/unsave` with its own `event_type`, so an undo stays distinguishable from a dislike in any future training data. The already-mixed positive contribution is not reversible — an EWMA cannot un-mix a term — so the profile washes it out at the normal rate.

**2. The vector cache cost 8× its documented ceiling.** `qdrant_svc` documents "1024 floats = 4KB each. A 25K cap = ~100MB". True of a packed buffer, false of a Python list, which boxes every element: measured, one such list is **32,824 bytes**, making the real ceiling 0.82 GB on a 16 GB box already shared with BGE-M3, a cross-encoder and a 2.7 GB sidecar. Now float32 arrays at 4,096 bytes. The hazard introduced is that `if not vec` raises on an array; two call sites did that and now test `is None`, guarded by an `ast`-based test rather than a grep, so prose mentioning the pattern is not flagged.

**3. Sidecar I/O blocked the event loop.** `local_meta` is synchronous sqlite3 over 2.7 GB and three coroutines called it directly. Measured on a 300k-row stand-in, a 72 ms query held the loop for **78 ms** — every concurrent request waits, including ones that never touch the sidecar, and this runs as a single uvicorn worker on 2 vCPUs. Moved to `asyncio.to_thread`; safe by construction because the connection is already opened read-only with `check_same_thread=False`. Note `fts_svc.search_sparse` was **already** correct — the original claim overstated the blast radius.

**4. Loading indicators never appeared.** htmx adds `htmx-request` to the element named by `hx-indicator` — the indicator itself, not an ancestor — and every use here points at a separate element, so those nodes carry both classes. Only the descendant form `.htmx-request .htmx-indicator` was defined, which cannot match one element holding both. Search and the onboarding seed step ran with no loading state at all, on requests that take seconds.

**5. No theme toggle on mobile.** `.nav` is `display:none` below 720px and the toggle lived inside it. Moved into the top bar, since the bottom nav is a four-item grid a fifth would unbalance.
**Action items:** None outstanding; all five are covered by regression tests.

### 2026-08-21 — The site gets an owned destination for a paper
**Decision:** New `GET /p/{arxiv_id}` (`app/routers/paper.py`, `app/templates/paper.html`). The card title now links there instead of to arxiv.org; the arXiv id in the card foot still goes straight to the source.
**Supersedes:** Nothing. It fills a gap doc 01 assumes exists.
**Rationale:** No URL on this site was ABOUT a paper — every card was an exit. Three structural consequences, none cosmetic: nothing was shareable (the Open Graph tags could only ever describe the feed, so a pasted link never carried a paper's title); there was nowhere to put comprehension work, since a card in an infinite feed is not a reading surface; and every session ended at arxiv.org.

The page carries full metadata, the abstract unclamped, per-paper `og:title`/`og:description`/`og:type=article`, links to the PDF and the 3D map, and a "What sits near this" section drawn from the paper's OWN embedding rather than the reader's profile — a property of the paper, identical for every visitor, which is a different and more honest claim than "more like this for you".
**Action items:**
  - The page deliberately writes NO §3.11 ranking instrumentation. A save from here genuinely has no `query_id`, `propensity` or `policy_id`, and fabricating them would corrupt the IPS/SNIPS analysis those fields exist for.
  - This is the surface Phase 8's LLM summaries and any difficulty signal should land on.

### 2026-08-21 — The click-through, and rank 0
**Decision:** Opening a paper from a ranked surface logs `event_type="click"` with the feed provenance it was served with. The card title carries `qid/pos/src/prop/pol`, and `/p/{id}` records them. A bare visit — shared link, bookmark, crawler — logs nothing.
**Rationale:** `app/db.py` has declared `click` as a valid `event_type` since the schema was written and nothing ever wrote one. The system knew which papers were saved and which were dismissed, but not which were **opened** — the difference between "scrolled past" and "read", and the densest engagement signal a feed produces. Phase 7 cannot compute per-feed CTR without it.

Only logging when a `query_id` is present is the §3.11-honouring choice: a direct visit genuinely has no propensity and no policy, and recording one as though it did would corrupt the analysis those fields exist for rather than serve it.
**Action items:**
  - **`position or None` was discarding rank 0.** Position 0 is the top of the feed — the most-clicked slot and the one CTR-by-rank most depends on — and it was stored as NULL, indistinguishable from "no position at all". All four handlers (save, not_interested, unsave, click) now use a `-1` sentinel via `events._position`. Any analysis of interactions logged before this date is missing rank 0 entirely.

### 2026-08-21 — Comprehension lands on the paper page
**Decision:** Two surfaces, one LLM-free and one generated.

**Reading density** (`app/readability.py`) — a three-band badge from notation rate, acronym rate, long-word share and sentence length. No model, no network, microseconds.

It deliberately does **not** claim to measure how hard a paper is to UNDERSTAND. doc 01 names difficulty ratings as an unfilled gap and also says why the obvious approach fails: Flesch-Kincaid and FORCAST are calibrated on general prose and mislead badly on academic writing. A paper can be conceptually simple and score unreadable. What is honestly computable from text is how dense the abstract is to READ, so the wording is "Dense with notation", never "hard".

Thresholds are the **terciles of the real corpus** (n=525), not round numbers. My first guess of 0.34/0.50 put **82.5% of papers in a single band** — a label that never discriminates costs the reader attention and returns nothing. Terciles give 33/34/33. The blurbs are comparative for the same reason: terciles support only a claim relative to this corpus. `scripts/calibrate_readability.py` re-derives them.

**"In plain terms"** (`groq_svc.explain_paper`, `GET /api/papers/{id}/explain`) — three plain sentences for a capable reader from an adjacent field, per doc 07 §A. Content-addressed cache keyed on `(arxiv_id, abstract, prompt_version, model)`, so a backfilled full abstract is a different entry and repairing the corpus cannot keep serving explanations generated from 500-char stumps. Shared across users; the corpus warms itself.

Loaded by htmx **after paint**, never inline: generation is a network call with an 8s ceiling and the abstract must not wait behind it. When there is no honest summary — truncated input, no API key, a timeout, or the model's own `INSUFFICIENT` refusal — the endpoint returns empty and the section simply does not appear. An empty slot is quieter than an apology the reader cannot act on. The output is labelled "Generated from the abstract" and never presented as the paper's own words.
**Action items:**
  - Verified live: the badge separates *Attention Is All You Need* (accessible) from a convergence-theory paper (specialist).
  - `groq` is absent from the local venv by design, so the degradation path is what runs in development — which is a useful default, since it is also what runs whenever the API is down.

### 2026-08-21 — Corpus health, and the one defect it has
**Measured against live Turso:**

| | |
|---|---|
| total papers | 1,799,348 |
| newest `update_date` | **2026-07-30** |
| abstracts at the 500 cap | **1,630,273 (90.6%)** |
| abstracts missing | 0 |
| titles missing | 0 | 
| `citation_count` NULL | 0 |

**The corpus is NOT stale.** PHASE7 and the 2026-08-16 audit both assumed the newest paper was 2025-05; ingestion has clearly run since, and the index is three weeks behind live arXiv. That removes freshness from the problem list.

**Truncation is the corpus's one real defect**, and it degrades four things simultaneously: the card and paper page show a stump; `groq_svc.explain_paper` summarises that stump; `readability` scores it; and the search cross-encoder reranks on it.

Sampling 20 truncated rows against the arXiv API: **median full abstract 976 chars against the 500 stored, 17/20 materially longer, mean gain +451 chars.** So the repair roughly doubles the text, and the premise is confirmed rather than assumed.

`scripts/backfill_abstracts.py` does the repair — dry-run by default, resumable (selection is driven by the defect, so repaired rows drop out), and ordered by usefulness rather than id, so the first hour delivers most of the user-visible benefit. Full sweep is ~16,303 arXiv requests at 3s ≈ **13.6 hours**. It is a script and not a background job deliberately: a bulk mutation of the production metadata store is a decision for a person, not something a request handler starts.

### 2026-08-21 — Swallowed exceptions are now diagnosable
**Decision:** `app/errors.py`; `errors.report(module, message, exc)` prints the exception type, the failing file and line, a trimmed traceback of OUR frames, and any chained cause. Wired into the Tier-1 catch-all and the qdrant, turso and events handlers.
**Rationale:** `grep -rn "traceback|exc_info" app/` returned **zero** hits against 95 `except Exception` handlers. Every production failure was one line with no traceback — and the handler for the feed sits at the bottom of a **473-line** try covering clustering, quota, retrieval, metadata, reranking, MMR and labelling, so `multi-interest preprocessing failed: KeyError('x')` narrowed the fault to "somewhere in the feed" while the user silently dropped to Tier 2.

Swallowing is the correct choice — a feed that degrades beats one that 500s, and those paths are deliberate. Swallowing *silently* was not. Output goes through `print` to keep the §5.3 convention and the existing `[module]` log filters.
**Action items:** 91 handlers still use a bare `print`. The four upgraded are the ones where a silent failure is genuinely hard to trace; the rest can follow opportunistically.

### 2026-08-21 — Old-style arXiv ids were collapsing onto their category
**Decision:** `arxiv_svc._normalise_id` rewritten. Prefix stripping and version stripping are separate steps rather than one regex.
**Rationale:** The old pattern was `[^\s/v]+`, which stops at a slash. Old-style ids carry a category prefix — `math/0309136v1`, `hep-ph/0512038v2`, `acc-phys/9502001` — and **115,604 papers in the corpus (6.4%)** use that form. Every one normalised to just its category: `math/0309136v1` and `math/0511124v2` both became `math`.

Two consequences, both silent. A lookup by the real id missed, so the arXiv fallback returned nothing for 6.4% of the corpus; and distinct papers collided on one key, so one paper's metadata could be returned for another. That is the same defect class the codebase already documents for Qdrant point ids. The character class also treated a literal `v` as a terminator.

Found while writing the backfill, which needed to key results by id. None of the existing `_normalise_id` cases covered an old-style id, which is why it survived.
**Action items:** Six old-style cases added to the parametrised test, plus a collision test and a §3.9 string-type test.

### 2026-08-21 — Backfill run 1, and two bugs it exposed
**Result:** 335 rows repaired before arXiv rate-limited the run; 9 of 20 batches lost to 429.

**The truncation predicate was wrong.** `length(abstract_preview) >= 500` matches a repaired 976-character abstract just as well as a truncated 500-character one, so the script would have re-selected its own completed work forever — it was **not resumable**, despite a test asserting that it was. It also counted the 193,689 legitimately-long abstracts as damaged, overstating the job by 13%. The correct predicate is `= 500` exactly, and the true figure is **1,436,584 truncated (79.8%)**, not 1,630,273 (90.6%).

**The rate limiting was wrong.** Reusing `arxiv_svc.fetch_metadata_batch` was the mistake: it is tuned for small interactive lookups and fans any input into 20-id sub-requests at ~3/s, so a "batch of 100" was a burst of five requests and the 3s pause sat between bursts rather than between requests. The script now issues exactly one request per batch, at 200 ids, with exponential backoff on 429.

Corrected estimate for a full sweep: **~7,183 requests, ~10 hours** — better than both earlier figures, and for the first time counting both the arXiv leg and the write leg.

### 2026-08-24 — Repairing Turso does not reach production by itself
**Finding:** `turso_svc.fetch_metadata_batch` reads in this order: in-process LRU → **local sidecar** → Turso. The sidecar (`/app/data/metadata.sqlite`, 2.7 GB) carries `abstract_preview` for **all 1,799,348 rows**, so in production Turso is essentially never consulted for metadata. It is opened `mode=ro` and baked into the image at build time from a **pinned** HF dataset revision (`d241ff1c…`, Dockerfile:49).

So a Turso backfill is **invisible to users** until the sidecar is rebuilt. The full publish path is four steps, and only the first is a code/data operation:

1. Backfill Turso — ~15.5 hours, resumable.
2. `scripts/build_metadata_sidecar.py` — rebuild the 2.7 GB file from Turso.
3. Upload to the `siddhm11/researchit-metadata` HF dataset.
4. Repoint `METADATA_SIDECAR_URL` and rebuild the Space.

Worth stating plainly because the obvious mental model — "fix the database, the app shows the fix" — is wrong here, and acting on it would have meant a long job with no visible result.

**Safety note:** the repair is an in-place overwrite with no backup, but the old truncated value is a strict PREFIX of the new one, so a repair can only ever add text. There is no state in which it loses information.
**Action items:** Steps 2-4 require the HF account and a Space redeploy, so they are the developer's. Step 1 is running.

### 2026-08-24 — Backfill estimate, finally measured
**Decision:** `SECONDS_PER_BATCH = 7.75`, taken from real batches, replaces the modelled arithmetic.
**Rationale:** Four estimates, three of them wrong: 13.6h counted only the arXiv pause and ignored the writes; 22.6h added a guessed write cost but still used the inflated 90.6% truncation figure; 10h fixed the count but kept the guess. Timing real batches (400 rows in 15s, 200 in 8s) gives ~7.75s per batch of 200 and **~15.5 hours** for the remaining 1,436,005 rows. Validated before launch: 400/400 fetched, zero missing, zero 429s, and the truncated count fell by exactly the number written on each run — so it is genuinely resumable, which the earlier version was not.


### 2026-09-24 — Fresh discovery, explicit interests, and recoverable reading journeys
**Decision:** Refresh should offer mostly fresh relevant papers while recent
papers remain accessible. Apply seven-day impression exclusion before personalized
retrieval, retaining cluster quotas/MMR. Retry once without that exclusion only
when no ranked candidates remain, and label repeats. Cold-start recycling keeps
fresh candidates first and no longer deletes history. Bind feed cursors to users
and serialize generation/impression writes per user in the serving process.
**Supersedes:** The Tier-0-only impression policy from 2026-08-12. The user
explicitly selected mostly-fresh refresh with recent items accessible.
**Rationale:** Unchanged user vectors should not imply identical feed refreshes.
Passive exposure is temporary eligibility state, not negative preference. A
history view lets readers recover papers without keeping discovery static.
**Action items implemented locally:** editable category preferences, suggested
seed papers, recently opened/discovered views, feedback-state recovery fixes,
and regression coverage. Keyword retrieval is independent of encoding success.
An open never changes a save/dismissal decision or updates the EWMA profile.

**Implementation reconciliation:** FTS5 is already implemented and preferred;
older “dense-only”/“sparse pending” statements above are historical. The heuristic
is the recommendation default, with optional LightGBM. Four core user tables
replicate to Turso, not every table. Collection follows and exposure logs remain
outside that backup contract. Search/recommendation evaluation scripts exist,
but production relevance, freshness, and recovery need separate validation.
**Not changed:** fusion formulas, EWMA parameters, Ward hyperparameters, MMR
lambda, search reranker depth, and model training. YouTube linking and a verified
live-trending signal are deferred. See CURRENT-STATE.md and DISCOVERY-PLAN.md.

### 2026-09-25 — Separate source candidates from relevance evidence
**Decision:** Add a read-only Hugging Face Daily Papers adapter and a reproducible
recommendation audit outside the serving path. Source votes are attention signals,
not personalized relevance labels. Report synthetic mechanics, real source
observations, model-file inspection and blocked semantic checks separately.
**Supersedes:** No ranking invariants or production defaults.
**Rationale:** The user requested a serious recommendation/embedding test suite
and a readable HTML dashboard. A passing mechanical suite cannot establish that
readers receive useful emerging research. A learned ranker cannot replace ongoing
external discovery of future papers.
**Action items:** Adapter and audit implemented locally; staged ingestion,
independent relevance judgments, shadow comparison and live validation remain
before promoting Hugging Face candidates into the feed.

### 2026-09-25 — Implement the first HF shadow integration milestone
**Decision:** The user approved implementing the visual plan. Add separate local
SQLite source storage, a serialized scheduled worker, compatible local candidate
preparation, and source-capped comparison against a scratch-profile baseline.
**Supersedes:** “Collection and readiness proposed” status for the local shadow
milestone only. Production serving and existing algorithm constants are unchanged.
**Rationale:** Dated, recoverable source evidence and inspectable comparisons are
needed before HF candidates can enter the live feed. Bound retries, invalidate
changed-text embeddings, and reject stale/future candidates. Report source failures.
**Action items:** Implemented locally with pipeline regressions. Deploy a durable
worker and establish real-model/relevance evidence before an opt-in serving pilot.

### 2026-09-30 — Multi-interest from two saves, finer interest cap, grounded exploration
**Decision:** The user approved four changes after a trace of their own interests
(NLP, CV, ML, AI, Robotics, Software Engineering) with production vectors:
1. The multi-interest path (quota + per-cluster MMR) starts at 2 saves. Below 5,
   each save is its own interest (`per_save_clusters`); Ward still starts at 5.
2. `AVG_CLUSTER_SIZE_FLOOR` 4 → 2, so K ≤ ceil(N/2) (still ≤ `K_max = 7`), and
   `compute_clusters` takes the finest dendrogram cut at or below K that leaves
   no singleton before the existing singleton merge.
3. Exploration draws from ticked interests that no cluster medoid lists in its
   categories. Otherwise it keeps the far-half-of-own-candidates pool.
4. Tier 0 balances per ticked interest instead of per arXiv code. It ranks by
   citations per month since publication and gives every third slot per
   interest to a paper from the corpus's last three months.
**Supersedes:** Tier 2 EWMA single-vector search as the 3–4-save tier (it remains
the fallback); the soft cap of ceil(N/4); exploration drawn only from the reader's
own retrieval neighbourhoods; Tier 0 per-code round-robin by raw citations.
**Rationale:** Measured: averaging Llama 3 + π0 + OpenHands returned generic
"LLM agents" surveys matching none of them. Seven saves across five interests
allowed only 2 clusters, and 12 across six allowed only 3 (5 at the new floor),
while single-interest readers are unchanged. Lowering the floor alone collapsed
a noisy 3 + 2 reader into one cluster (the singleton merge folded the split
pair into the majority), which the singleton-free cut fixes. Tier 0 held 0 of
200 papers from 2026 and gave Computer Vision 22 of 200. Replay method and
figures are in the 2026-09-30 feed trace. There is no judged relevance set yet,
so these rest on the replay and on the invariants, not on an offline metric.
**Action items:** Implemented with regression tests. Refresh citation counts
(zero for every paper since 2025-06) and ingest papers after 2026-07-30, or
Tier 0's fresh lane has no quality signal. Build a small judged set before
tuning further; multi-medoid retrieval for loose clusters is deferred until then.

### 2026-10-04 — Groq models are an ordered, monitored failover chain
**Decision:** `groq_svc` no longer names a model. It walks `GROQ_MODELS`
(default `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, `openai/gpt-oss-120b`),
benching a model Groq reports as retired (1 h) or rate-limited (Retry-After).
Output cut off at the token cap is never served as if complete. `/healthz/deep`
reports model availability as `services.llm`, and the keepalive workflow fails
once the primary model is gone, even while a fallback answers.
**Supersedes:** the single hard-coded `llama-3.3-70b-versatile` (PHASE3 doc,
historical).
**Rationale:** Groq shut Llama 3.3 70B down on 2026-08-16. Query rewrite, the
search overview and explanations all degrade silently by design, so they were
off for seven weeks with no symptom. Qwen 3.8 leads on measured latency (rewrite
p50 114 ms vs ~450–490 ms for gpt-oss, inside the 285–642 ms encode it overlaps)
and on grounding read side by side, despite Groq's Preview label. The chain and
the alert are what make a Preview primary acceptable.
**Action items:** Done in code. Re-run `scripts/eval_groq_models.py` whenever
Groq announces a deprecation. Pending: `_looks_academic` matches every word as an
"acronym" under IGNORECASE, so queries of more than 6 words are never rewritten.
That is a search-behaviour change, so it is left for a separate decision.

### 2026-10-09 — Paper age is measured from first publication, not last revision
**Decision:** Every age-derived reranker feature (5 age, 6 recency, 9 year
difference, 13 is-newer, 17 citations per year) is computed from the month of
first submission, decoded from the arXiv ID (`local_meta.pub_year_month`, mid-
month). The metadata date is only the fallback for IDs that do not parse.
**Supersedes:** ageing from `published`, which `turso_svc._to_paper_dict` fills
with `update_date`, the date of the paper's latest arXiv version. The Phase 6
handoff already documented feature 5 as "days since publication"; the source
was wrong, not the intent.
**Rationale:** Revised classics were scored as new papers: "Attention Is All You
Need" (2017, revised 2023-08-03) collected recency 0.098 instead of 0.001. At
least 69,399 papers first posted 2007–2022 carry a 2023-or-later revision date.
Measured before shipping (`scripts/embedding_eval/validate_steps.py`, 272
simulated readers built from citation links): held-out right answers reached the
top 10 for 3.3 points more readers (95% CI +1.5 to +5.5; 9 better, 0 worse), and
the share of recent papers in the top 10 did not fall (43.0% → 43.8%). On 526
real readers' votes (Scholar Inbox ratings) it was neutral (−0.002 AUC, CI spans
zero). After implementation the installed code reproduced the reference top 10
for 100% of readers at pool sizes 30, 60 and 100.
**Action items:** Done in `app/recommend/reranker.py` with tests. LightGBM mode
(off by default) now receives the corrected age inputs. The model was trained on
the old source, so re-check it before switching `RERANKER_MODE`. Card display
(`year` in `turso_svc`) still shows the revision year; that is a separate UI fix.
Step 2 of the upgrade plan (similarity rescaling) was measured but not shipped:
as written it cuts the share of last-12-month papers in the top 10 from 43% to
10%, so the recency weight needs a product decision first
(`scripts/embedding_eval/step2_tradeoff.py`).

### 2026-10-09 — Personalised scoring: rescaled similarities, recency weight 0.45
**Decision:** In `heuristic_score`, readers with a profile get their long- and
short-term similarities rescaled across the candidate set (as the cold-start
branch already did with the Qdrant cosine), and recency is weighted 0.45
instead of 0.15. The cold-start branch keeps 0.15. Chosen by the project owner
as option C of a measured relevance/freshness frontier.
**Supersedes:** the CLAUDE.md §3.4 weight budget `0.40*lt + 0.25*st + 0.15*recency
+ 0.10*position - 0.15*neg` for the personalised branch (updated there).
**Rationale:** Raw profile similarities barely vary across a reader's candidates
(weighted spreads: 0.006 long-term, 0.005 short-term, against 0.026 recency and
0.012 position), so recency and position decided the order. Rescaling alone
lifted the held-out right answer's top-10 rate from 55% to 74% but cut
last-12-month papers in the top 10 from 43% to 10% (they are 6% of the candidate
pool: today's freshness came from promoting less relevant new papers). The
frontier (`scripts/embedding_eval/step2_tradeoff.py`, 272 simulated readers +
526 real readers' Scholar Inbox votes):

| Variant | Top-10 hit | Recent in top 10 | Real-reader AUC |
|---|---|---|---|
| Old formula | 55.1% | 43.0% | 0.684 |
| Rescaled, recency 0.15 | 73.5% | 9.8% | 0.715 |
| Rescaled, recency 0.30 | 72.4% | 17.9% | 0.712 |
| **Rescaled, recency 0.45 (chosen)** | **68.4%** | **28.3%** | **0.703** |
| Rescaled, recency 0.60 | 66.9% | 35.2% | 0.692 |

The chosen variant's AUC gain is +0.019 (95% CI +0.011 to +0.027; 251 readers
better, 185 worse). More recency weight does not find relevant new papers: the
hit rate for newer right answers stays ~60% in every variant. Two independent
scripts reproduce the reference numbers to the last digit, and the installed
code matches the reference at pool sizes 30, 60 and 100 (top 10 identical for
769 of 770 reader-pools; the one difference is a 1.5e-6 score tie).
**Action items:** Done in `app/recommend/reranker.py` with tests. The negative
penalty is still on the raw cosine scale; measure before rescaling it. The
freshness numbers come from readers built from random corpus papers; re-run
`step2_tradeoff.py` on real ResearchIT readers once impression logs allow.

### 2026-10-14 — Search reranker mxbai-rerank-xsmall; load-aware depth; filler-free FTS; split thread pools
**Decision:** The search cross-encoder is `mixedbread-ai/mxbai-rerank-xsmall-v1`
(70M, Apache-2.0) reading 256 tokens, always returning logits
(`activation_fn=Identity`). It scores the top 20 fused candidates when no other
inference job is queued or running (`SEARCH_RERANK_TOP_N_IDLE`), otherwise the
top 10 (`SEARCH_RERANK_TOP_N`). FTS5 drops filler words before matching and
gives up after `SEARCH_FTS_BUDGET_MS` (1.5 s), leaving the dense arm to answer.
Retrieval for the original query starts as soon as it is encoded instead of
after the Groq rewrite returns. Model inference runs on its own pool sized from
the container's usable CPUs, with torch threads set to match; blocking Qdrant
calls run on a separate io pool. `/healthz/runtime` reports memory, CPUs, pools
and recent stage timings.
**Supersedes:** CLAUDE.md §3.4 "ms-marco-MiniLM-L-6-v2 for the top-10
candidates"; PHASE8 §1 stage 5 and its depth rule, which was measured on MiniLM.
**Rationale:** On 847 known-item queries (LitSearch + synthetic) over the
production sidecar, MRR@10 rose 0.554 → 0.611 at depth 10 and 0.618 at depth 20;
blind LLM-judged nDCG@10 on 160 queries 0.665 → 0.684 / 0.706. Unlike MiniLM,
mxbai improves with depth. It returns probabilities by default, and the
pipeline's own sigmoid on top of them squeezed scores into 0.5–0.73, where the
title/citation boosts took over; that double sigmoid made it measure worse than
MiniLM until fixed. 128 tokens loses most of the gain. int8 dynamic quantisation
cost 1–2% MRR and was 3× slower on Apple silicon; untested on the Space's x86,
not adopted. The FTS filler fix kept MRR and recall while the word-match median
fell 2.0 s → 0.6 s and the max 14.7 s → 1.4 s; production's 20.7 s search
("how do transformers handle long context") was this OR fallback. On 9 of 14
timed production searches "encode" equalled "rewrite" to the millisecond: the
rewrite wait, not the model, was on the critical path. A feed load issues up to
~24 blocking Qdrant calls; on the shared default executor they could occupy
every thread while a search waited with both CPUs idle.
**Action items:** Done in code with tests (`tests/test_search_speed.py`,
`tests/test_fts_sparse.py`). Rollback without a rebuild:
`RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2 RERANKER_MAX_LENGTH=512
SEARCH_RERANK_TOP_N_IDLE=10`. After deploy, read `/healthz/runtime` for real
memory, CPU count and stage timings before sizing anything else (a GTE-large
vector file or index). Eval scripts: `scripts/embedding_eval/search/`.

### 2026-10-15 — Correction: reranker gain measured on production text; idle depth back to 10
**Decision:** `SEARCH_RERANK_TOP_N_IDLE` defaults to 10, not 20. The reranker
swap stands.
**Supersedes:** the depth and gain figures in the 2026-10-14 entry above.
**Rationale:** The 2026-10-14 search evaluation gave the reranker full abstracts
(Kaggle CSV, mean 1,171 chars), but production serves the sidecar's
`abstract_preview`, cut at ~500 chars for ~78% of rows. Re-scored on production
text, on the same 847 queries, MiniLM-L6 @10 gives MRR@10 0.523 (production
today) and mxbai-rerank-xsmall @10 gives 0.563: **+0.040 (+7.7%, 95% CI +0.023 to
+0.057)**. Depth 20 adds nothing on truncated text (0.563), so it would cost ~2×
reranker CPU for no gain. With full abstracts mxbai @20 reaches 0.618 (+18% over
production today), so more than half of the available search gain waits on the
abstract backfill (PHASE7 §7.3). The 160-query LLM-judged figures in the entry
above were also scored on full text and overstate today's gain the same way.
**Action items:** Done in `config.py`. Backfill full abstracts (from the local
Kaggle CSV where it covers a paper, arXiv otherwise) into the reranker's input,
then re-run `rerank.py` with and without the `_sc` suffix and raise the idle
depth to 20 if the full-text result holds. Also done: reranker weights pinned to
exact Hugging Face commits (`config.RERANKER_PINS`, mirrored in the Dockerfile
and checked by a test) so a rebuild cannot drift from the evaluated model; the
Qdrant io pool capped at 12 threads, because the free clusters lose throughput
past ~4 concurrent 3-shard searches (8.8/s at 4, 3.8/s at 16, p95 8.6 s). The
local Kaggle CSV holds the full text of every truncated abstract sampled
(2,397/2,397, same opening 200 chars), so the backfill needs no arXiv requests.
BGE-M3 is now pinned too (`config.BGE_M3_PINS`, commit 5617a9f6, the repo's main
since 2024-07-03, so production's weights are unchanged) in the app, the
Dockerfile and the ingest encoder, so query vectors cannot drift from the stored
corpus vectors on a rebuild.

### 2026-10-16 — Word match ranks inside FTS before reading `papers`; feed policy v11
**Decision:** The FTS5 query sorts and limits inside the FTS virtual table and
joins `papers` only for the `limit` winners (`fts_svc._SQL`). The sidecar is read
once into the page cache at startup (`SIDECAR_WARMUP=0` disables it). Feed
`policy_id` / `_RANKER_VERSION` is `v11_rescaled_pubdate`.
**Supersedes:** the join-then-sort query in place since the FTS arm landed, and
the "1.5 s only trips on genuine outliers" premise of the 2026-10-14 budget.
**Rationale:** A read-only flight test of production after the 2026-10-16 deploy
found the lexical arm dropped by the 1.5 s budget on ~40% of searches (19 log
lines, "LLM" on 3 consecutive tries; locally the same query took 83 ms). The old
query fetched the `papers` row of every match before sorting: 56k random reads
into a 1.7 GB table for "LLM", 280k for "learning". On 865 queries (847 eval +
18 probes) the new query returns identical rows in identical order on all 1,509
AND/OR attempts; per-search time (4 processes in parallel on a laptop) median
877 -> 288 ms, max 4.6 -> 0.9 s, over 1.5 s 51 -> 0, total CPU -66%. The
2026-10-14 "same quality with the budget" result was measured where the budget
never fired, so production search quality was below it until this lands. The
feed ordering changed on 2026-10-16 (rescaled similarities, recency 0.45, first
publication age) but kept the v10 label; rows logged from 2026-10-16 19:27 UTC
until this deploy need a time split, not a policy split.
**Action items:** Done. `/healthz/runtime` now reports `timings.fts`
(`and_ms`, `or_ms`, `fts_ms`), `counters.fts_*` (and_hit, or_hit, empty,
budget_skip, error) and `sidecar_warmup` (MB/s of the Space's disk). Re-run the
flight test after deploy; if budget skips persist, the disk itself is the limit.

### 2026-10-19 — Redesign foundations: paper source layer, full abstracts, figure licences
**Decision:** Each paper's arXiv HTML page is read once, in the background, by
`app/paper_source_svc.py` (switch `PAPER_SOURCES`), and figures, sections and
paragraphs are served only from what it saved; no reader-facing request waits on
arXiv. Cut abstracts are replaced by full ones fetched from the arXiv API on first
open (`app/abstract_svc.py`, switch `FULL_ABSTRACTS`). `paper_explanations`,
`paper_abstracts` and `paper_sources` replicate to Turso on an AUTOINCREMENT `id`
watermark and restore in pages. Figures show for every licence (`FIGURE_LICENCES`
defaults to `all`), the owner's decision on 2026-10-19 while ResearchIT is a
personal project; every figure carries a credit and licence line.
**Supersedes:** nothing in the ranking design. The plan's proposal to show figures
only for Creative Commons papers (docs/redesign/02-implementation-plan.md) is
replaced by the owner's choice above.
**Rationale:** Readers need more than a 500-character abstract to understand a
paper, and arXiv publishes HTML for most papers (54 of 60 sampled new papers).
Fetching once and caching keeps arXiv load at one request per paper and keeps the
feed's latency unchanged. A timestamp watermark skips rows in a burst, and one
unpaged SELECT of a large table times out at boot, hence the id watermark and
paged restore. arXiv's default licence grants distribution rights to arXiv only:
narrow `FIGURE_LICENCES` (for example to `CC-BY-4.0,CC-BY-SA-4.0,CC0-1.0`) before
the project is offered more widely.
**Action items:** Done on branch `feat/paper-source-svc` and the branches below
it. Switch `PAPER_SOURCES` to `shadow` first and watch `/healthz/sources` for
three days. Display-only throughout: no ranking, quota, MMR or scoring change.

### 2026-10-19 — Paper briefing: model-written, code-checked, display-only
**Decision:** The redesigned paper page shows a briefing ("Three things to
know", "How it works", "Where you'd use this") written by the configured model
(the `GROQ_MODELS` chain, the owner's choice on 2026-10-19) from the paper's own
passages, behind switch `BRIEFING` (off, shadow, preview, on). Code, not the
prompt, decides what is shown: each point must cite a passage that was sent and
contain only numbers found in it; fewer than two surviving points means no
briefing. Every model call goes through `app/llm.py`, is logged to the
replicated `llm_calls` table, and stops for the day at `LLM_DAILY_CALLS` or
`LLM_DAILY_USD_CAP`. Briefing calls run one at a time, 8 s apart, with prompts
capped at 16,000 characters.
**Supersedes:** "Claude/Groq-generated cluster summaries (Phase 8)" stays out of
scope; this is per-paper text on the paper page, not interest summaries, and it
never touches ranking.
**Rationale:** Readers asked to understand a paper without leaving. Prompt-only
grounding (doc 07 §A.6) can't stop an invented number; checking numbers and
anchors in code can. Measured 2026-10-19: a SatNav briefing took 1.8 s and
passed every check; four large prompts back to back benched every Groq model,
so briefings are paced and a saturated chain is retried rather than cached.
**Action items:** Run `scripts/eval_briefings.py` on `scripts/eval_papers.txt`,
rate the 50 results, and switch `BRIEFING` past shadow only at 45 or more good.

### 2026-10-19 — Ask this paper: model-drafted, code-checked answers
**Decision:** The redesigned paper page has an "Ask this paper" panel behind
switch `ASK` (off, preview, on). Passages are picked without a model (abstract,
named figures and their citing paragraphs, BM25 top 8 in plain Python); the
`GROQ_MODELS` chain drafts JSON; code shows only quotes found word for word in
their cited paragraph (in the paper's own words), only cites that were sent,
and replaces any answer with an unfound number or no valid cite by a
no-support message. Suggested questions are cached per paper with server-side
question text; free-form questions are not cached. Per-reader daily cap
(`ASK_DAILY_CAP`, 30), rate limit, and the shared model budget. Ask writes no
`interactions` row and logs counts only, never question text.
**Supersedes:** the plan's BGE-M3 section retrieval for Ask
(docs/redesign/02-implementation-plan.md, data model): the Space runs one
inference worker, so embedding paragraphs at question time would queue
searches behind it.
**Rationale:** Readers want to question a paper without leaving, and the risk
is a confident wrong answer. Grounding is enforced in code so a wrong or
injected draft fails a check instead of reaching the page.
**Action items:** Run `scripts/eval_ask.py` on 20 papers, rate the answers, and
switch `ASK` past preview only at the gate in docs/redesign/07-pr-8-ask-this-paper.md.

### 2026-10-19 — Two-column feed keeps served order; interactions record their layout
**Decision:** The redesigned feed card (`FEED_CARD_V2`) and a wide feed
(`FEED_WIDE`) with a rail and, from 1180 px, two columns. The two columns show
the feed as ONE list in served order: a CSS grid of 4 px rows with each card
spanning rows to its measured height, `grid-auto-flow: row` and never `dense`,
so no card sits above the card served before it. CSS multi-columns, `dense`
packing and separate column containers are ruled out: each reorders the feed
or breaks infinite scroll. Every save, pass and click from a card records
`layout` (`list` or `grid2`) in `interactions`; feed-control use goes to a
local `ui_events` table.
**Supersedes:** nothing; extends §3.1 ("quota binds the SERVED order") to the
page layout and §3.11 instrumentation with one field.
**Rationale:** Quota decides the order across interests (2026-08-16), and a
masonry layout that fills the left column first would undo it on screen while
the logs still claimed it. In two columns position no longer maps to attention
the same way, so any CTR or position analysis must split by layout or it mixes
two exposure models.
**Action items:** Split evaluation and `scripts/baseline_metrics.py` output by
`layout` once `grid2` rows exist. Keep the card's enrichment local and after
the exposure write. Turn `FEED_WIDE` on only after `FEED_CARD_V2` has been on
for a week.

### 2026-10-20 — Vector figures are served as cleaned SVG
**Decision:** Paper pages and feed cards show SVG figures too: files an
`<object>` points to, and drawings LaTeXML renders inline in the arXiv page.
Each is rebuilt by `app/svg_clean.py` from an allow-list of SVG, HTML and
MathML elements (no scripts, no `on*` attributes, no links or `url(...)` outside
the document, no CSS escapes, no entity declarations), served from `/fig/...svg`
with `Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline';
img-src data:; sandbox`, and shown only through `<img>`. Saved figures go from 8
to 24 per paper, and the `/fig` rate limit from 240 to 600 a minute per address.
**Supersedes:** the picture-only figure handling in the 2026-10-19 source-layer
entry, and its cap of 8 figures.
**Rationale:** In 50 papers from September 2026, 118 of 333 figure images were
SVG, 11 papers showed no figure at all, and 27 of 44 were missing at least one.
Rasterising would need a new native dependency (cairo); serving cleaned SVG
needs none, stays sharp in the lightbox, and three layers keep script out.
Some inline drawings are incomplete on arXiv's own page (2201.11903 Figure 2
shows one of its bars); ours match arXiv's page, and the PDF stays linked.
**Action items:** Watch `figure_failed` in `/healthz/runtime` after deploy. If a
class of real figures fails cleaning, widen the allow-list with a test for it,
never by relaxing the attribute checks.

### 2026-10-20 — arXiv access: a readers' lane and a 15-second background lane
**Decision:** Requests to arxiv.org are split by who is waiting. Fetches a
reader triggers (opening a paper, viewing its figures) keep the shared pacer of
one per 2 s in bursts of 3: each replaces what that reader's own browser would
have downloaded from arXiv, and is cached for everyone. Work nobody is waiting
for (the figure warm-up, which now also reads papers people were shown in the
feed and the top 5 search results) additionally waits 15 s after the previous
background request, at most 800 papers a day, and gives way to any reader
fetching the same paper. Search shows a small figure beside each result
(`SEARCH_FIGURES`).
**Supersedes:** the figure warm-up's shared pacer and batch of 1,500
(2026-10-19, two-column feed entry).
**Rationale:** arxiv.org/robots.txt sets `Crawl-delay: 15` for all automated
clients and says indiscriminate automated downloads are not permitted;
info.arxiv.org/help/bulk_data says arXiv's "first priority is to support
interactive use by human users" and points bulk work to S3 and export.arxiv.org
(whose robots.txt disallows everything; its API terms ask one request per 3 s).
Background reading at one request per 15 s stays inside the rule even at full
volume. Thumbnails in results helped people find the wanted result faster
without changing how they scan, in Google's eye-tracking and a 2025 IJHCI study.
**Open risk, owner's call:** arXiv's API terms say e-print content may be
retrieved and stored for personal or research use, but redistributing it needs
the copyright holder's permission. Figures are shown for every licence by the
owner's choice (2026-10-18); the arXiv default licence (about 41% of one day's
cs papers) grants no reuse rights. `FIGURE_LICENCES` restricts figures to
Creative Commons licences without a deploy.
**Action items:** Watch `queued`, `read_today` and `soft_blocks_last_hour` in
`/healthz/sources` after turning `FIGURE_PREWARM` on. Revisit the licence
policy before the audience grows.

### 2026-10-20 — Every model call is measured; caching flaws found
**Decision:** All five AI features log each model call with its tokens, the
answering model's place in the chain, truncation, status and Groq's
rate-limit window (`llm_calls`), plus daily counts of cache use and answer
quality (`ai_daily`), shown at `/healthz/ai`. `LLM_DAILY_CALLS` keeps covering
only the briefing and Ask.
**Supersedes:** nothing; before this only the briefing and Ask logged calls, in
characters.
**Rationale:** Groq's per-model limits are 8,000 tokens a minute and 200,000 a
day. A briefing is about 3,700 tokens and a search about 1,850 (rewrite plus
overview), so two briefings fill a model's minute. The response headers report
requests left today and tokens left this minute, but nothing reports tokens
used today, so only our own count can say how close a day comes.
**Findings to act on** (production, 2026-10-19, one day of data):
1. The briefing cache key includes `PARSER_VERSION` and the configured model.
   The figure-only parser bump of 2026-10-19 invalidated every briefing;
   1706.03762 was regenerated, and 2608.11967 went from ok to insufficient.
   Key on the passages actually sent, and never replace an ok briefing with a
   worse result.
2. Search rewrites and overviews are not cached; an identical search asks the
   model again. Cache the rewrite by normalised query and the overview by
   query plus its top five papers.
3. A plain summary can be written twice, from the cut abstract and then the
   full one (1 of 10 papers).
**Action items:** Build the dashboard on `/healthz/ai`'s data; fix 1 and 2 and
measure the saving in `ai_daily` cache counts.

### 2026-10-20 — Reader and search analytics, with search queries kept 90 days and unlinked
**Decision:** Searches are logged (`search_log`), each AI call records its paper
or search query, and each reader cookie gets one row per day of what it did
(`reader_days`), all replicated and shown on owner-only dashboards. By the
owner's choice, search query text is kept 90 days and then cleared here and in
Turso. It is never stored against a reader; a search links to the clicks and
saves on its results only through its `query_id`, as before. The owner's own
browsers (holding the preview token) are flagged and left out by default. The
AI overview shown for a query over its top five papers is stored, which also
makes it the overview cache.
**Supersedes:** nothing; searches, visits and questions were not recorded before.
**Rationale:** Of 476 recorded actions since 2026-08-09, 321 of 335 saves came
from search results, yet no search had ever been recorded. 109 of 131 readers did
exactly one thing and 7 came back on another day; October's three active
readers were the owner. Without searches, visits and an owner filter, none of
that could be measured going forward.
**Action items:** Watch the share of searches that find nothing and that lead
to an opened or saved paper. Measure the readers who return within seven days
before and after each product change.


### 2026-10-20 — Daily papers through arXiv OAI-PMH; licences in their own table
**Decision:** The daily job (`scripts/daily_refresh.py`, `.github/workflows/daily-refresh.yml`)
harvests new papers through arXiv's OAI-PMH feed (`ingest_arxiv.py --source oai`), not the
per-category search API, which stays for backfills. A paper is "new" by its arXiv id (from the
month before the window), not OAI's `<created>`. Each harvested paper's licence is stored as a
short code (`app/licences.py`) in Turso `paper_licences`, written in the same pipeline as its
`papers` row, never as a column on `papers`. The job is on (`DAILY_REFRESH=on`) from 2026-10-21;
manual runs take `today`, `lookback_days` and `ingest_timeout_min` to catch up in windows.
**Supersedes:** the search-API daily ingest (never switched on).
**Rationale:** OAI-PMH is arXiv's interface for bulk harvesting: about 10 requests a day instead
of about 100 search requests, with no 10,000-result cap. `INSERT OR REPLACE INTO papers` rewrites
whole rows, so a licence column would vanish on any re-ingest (trap T5). Measured: a GitHub runner
encodes about 2,400–2,900 papers an hour, and the categories add about 770 (late September) to
1,140 (mid-October) new papers a day, so a 60-minute ingest limit holds a daily run but not a
three-week gap. The catch-up (2026-10-20/21) added 23,098 papers in four runs; Qdrant and Turso
grew by the same count every run, and every new paper got a licence row. Of the 44,516 records
the last three runs examined, 46% carry arXiv's default licence, 44% CC BY and 10% other CC.
**Action items:** Watch seven green daily runs and the licence share in each summary. Rebuild
and publish the metadata sidecar so keyword search and the starter feed see the new papers.
GitHub has been firing the 02:30 UTC schedule about five hours late; that is harmless.

### 2026-10-21 — A paper's local text is fetched again; briefings keyed on paper version and prompt
**Decision:** `paper_sources` is replicated but a paper's full text and paragraphs are local, so
after a deploy (or a prune) the row says "ok" while the text is gone. `paper_source_svc.has_text()`
says whether the text is here, and `ensure(need_text=True)` fetches it again: opening a paper, the
briefing and Ask ask for it. A briefing never stores "too few passages" when the source records
three or more paragraphs (nothing is stored and a later visit retries), and such stored rows are
ignored. Ask does not cache an answer written from the abstract alone for a paper that has
paragraphs. The briefing cache key is paper + arXiv version + prompt version; rows stored under
the older key are still found, and a worse attempt never replaces a good briefing of that version.
**Supersedes:** finding 1 of "2026-10-20 — Every model call is measured", which proposed keying on
the passages sent. Those passages come from the local paragraphs, which a deploy drops, so
computing that key would mean fetching arXiv again just to check the cache.
**Rationale:** Production had 2 of 6 failed briefings stored as "too few passages" for papers with
61 and 43 stored paragraphs (2508.16989, 2410.17725), reproduced in a test against the live code.
Briefing citations link to arXiv's own anchors on a fixed paper version (`Source.html_url`), so the
parser version and model don't change what a stored briefing says; keying on them threw good
briefings away (2608.11967 went from ok to insufficient after the parser bump).
**Action items:** Ask's answer cache key still holds the parser version and model; give it the
same treatment. Check that the two broken briefings repair on their next visit.

### 2026-10-21 — Back to a search: whole pages, a true back link, and recent results kept in memory
**Decision:** Every non-static response carries `Vary: HX-Request`, htmx fragments are sent
`Cache-Control: no-store`, and an htmx history restore gets the whole search page. The paper
page's back link returns to the page the reader came from (same-origin Referer; a search keeps
only its `q`), else to the click's surface. Search results are kept in memory
(`app/search_cache.py`): 600 s for a hybrid search, 120 s when a retrieval arm was missing, keyed
by the query with case and spacing ignored, at most 256 queries, copies only. A reader coming back
to the same cached results keeps the `query_id` they were shown under and is not logged to
`search_log` or counted in `reader_days` again; that reader-to-query link lives only in memory and
dies with the entry.
**Supersedes:** §3.11's "one query_id per request" for this case: a return to identical results
is the same search, so its clicks stay tied to it. Also supersedes finding 2 of "2026-10-20 —
Every model call is measured" for the rewrite: a repeated search now skips the whole pipeline,
rewrite included, so no separate rewrite cache is built.
**Rationale:** Reported 2026-10-21: after search → open a paper → Back, readers landed on the
feed. Two causes, both reproduced in Chromium on the sealed world: the paper page linked "← Your
feed" whenever a click carried a `query_id`, which search clicks do; and `/search?q=` answered the
browser and htmx with different bodies and no `Vary`, so Back could show the cached fragment as
the page. Going back also re-ran the pipeline (1–5 s on the Space, a Groq call) and logged a second
search. With the cache, a two-reader session of search, Back, back link and reload ran the
pipeline once per first search and logged one search per reader.
**Not done:** clearing `search_log.query_id` after 30 days. At one to three readers a day,
timestamps alone re-link a search to the save that follows it, and `reader_days` holds each
cookie's searches per day; the 90-day deletion of the query text is the real protection.
**Action items:** Watch `search_cache_hit` / `search_cache_miss` in `/healthz/runtime`.

### 2026-10-22 — Briefing passages are picked by place in the paper, and the model declines only when it must
**Decision:** `briefing_svc.select_passages` no longer chooses sections by title. It picks in
rounds: the abstract; the introduction's first 4 paragraphs and the conclusion's first 2; the
first paragraph of every body section and subsection; figure and table captions; then each body
section's next paragraph in turn; the appendix last. Related work, background, acknowledgements
and references are never sent, nor is front matter before the first section (affiliations,
dates, keywords). Passages go to the model in page order, still capped at 16,000 characters.
The prompt (`PROMPT_VERSION` b2) drops `"insufficient": false` from the reply shape, asks for the
paper's numbers only when the passages state them, counts a theory, survey or design paper's
main claims as its findings, and allows `{"insufficient": true}` only when the passages do not
say what the paper does. Rows stored under the pre-2026-10-21 key are matched as prompt b1, the
only prompt they were written under.
**Supersedes:** steps 3 (passage selection) and 4 (the "too thin" rule) of
`docs/redesign/06-pr-6-7-paper-page-briefing.md`.
**Rationale:** In production the model declined 5 of the 15 papers it wrote for, replying exactly
`{"insufficient": true}` (qwen/qwen3.8-27b, reasoning off) for papers with 16–85 paragraphs; 4 of
the 5 reproduced. Two causes. Title matching sent papers that name sections by topic ("Backbone",
"Iterative Attention", "Cognitive Prompting") only their introduction, and the 3-paragraph cap per
top-level section sent 2608.11967 its experimental setup but not "Main Result Analysis". And the
rule to give "the paper's numbers", behind a reply that opens on `"insufficient"`, let the model
decline whenever no results were sent. Measured on 10 papers (the 5 production declines, the 2
declines of the 19 Oct evaluation, 3 good controls): the new prompt on the old passages gave 8 of
8 ok; both changes gave 10 of 10, and on the five papers run both ways the points cite 21 of the
papers' numbers instead of 7 (2608.11967: F1 46.15 and 49.21, +12.6 over the strongest baseline).
The number check still dropped 2 unsupported points.
**Action items:** Every briefing is written again on its next visit; the b1 one is served if the
new one comes out worse. More papers now fill the 16,000-character cap, so one briefing is about
2,400–6,700 prompt tokens plus ~560 out: with 200,000 tokens a day per Groq model, about 35–40 new
briefings per model per day. Re-run `scripts/eval_briefings.py` on the 50 papers before rating.

### 2026-10-23 — Onboarding takes a sentence, and every area is drawn
**Decision:** Step 1 of onboarding opens with "In a sentence": the reader describes their work, the
sentence is searched (hybrid search, no LLM rewrite, not stored), and the areas its top papers sit
in are picked for the reader to check: a paper's primary category counts 1, a cross-list ½, and an
area needs 35% of the leader's weight and 1.5 in all (at most 3). Step 2 then opens on papers
for the sentence instead of popular ones. Areas stay a filter and a ranking feature, never the user
vector (§3.6), and the reader still chooses every seed. Each area card also shows a drawing of the
field (a detector's box for Computer Vision, a fitted line for Machine Learning).
**Supersedes:** nothing; it adds the free-text layer this doc's verdict argued for.
**Rationale:** Sanner et al. (RecSys 2023) found language-based preferences competitive with
item-based ones near cold start, and the owner reported that area names alone ("Machine Learning")
mean little to a newcomer. Probed on 12 descriptions with word-match search only (no BGE-M3
locally), 11 got sensible areas; "I like space stuff" matched COCO-Stuff and suggested Computer
Vision. The half weight exists because cs.LG is cross-listed on so much that, counted fully,
Machine Learning would be suggested for most descriptions.
**Action items:** After deploy, re-run the probe on the Space, where dense retrieval should place
vague descriptions better; watch `/api/onboarding/describe` latency (one hybrid search).

### 2026-10-23 — Trending in your interests: a shelf, not feed slots
**Decision:** Readers in the clustered tier get a shelf of up to 6 papers from Hugging Face Daily
Papers (last 7 days, refreshed every 3 hours) after the fourth card of the feed's first page,
loaded after the page arrives. A paper qualifies when its closeness to its nearest interest medoid
reaches the 25th percentile of the reader's own saves' closeness to their medoids (clamped to
0.55–0.70; 0.60 below four measurable saves); the order is closeness + 0.07·log10(upvotes); each
interest gets max(2, ⌈6/K⌉) places first; fewer than 3 qualifying papers means no shelf. Shelf
cards carry their own query_id, propensity 1.0 and policy `trending_shelf_v1` (§3.11), and what
the shelf shows counts as shown for the feed and for the next shelf. Switch `TRENDING_SHELF`.
**Supersedes:** "app/hf_papers_svc.py is a shadow-only source adapter" in CLAUDE.md §5.4 for this
surface; the shadow swap policy (`discovery_shadow.compare_feed`) stays offline.
**Rationale:** On the owner's profile 147 of HF's 383 Daily Papers from 16–23 Oct were on-topic
and the feed's 60-paper pool held 1; 379 of the 383 were already in the corpus with vectors. Swaps
inside the feed would have traded slots the reader's interests are entitled to (closeness
0.757–0.763 out, 0.628–0.690 in) for popularity, against §3.1. A separate shelf adds the same
papers and leaves the quota, the MMR and the served order of the feed untouched.
**Action items:** Turn on as `preview`, then `on`. Read shelf saves and clicks per policy id in
`feed_exposures`. Readers outside machine learning get no shelf until trending in every field
(citation history, recorded from 2026-10-24) supplies a second source.

### 2026-10-23 — A rewritten question searches keywords in the rewrite's words only
**Decision:** When the LLM rewriter changes a query and no paper contains every word of the
original (keyword search fell back to matching any word), the original's keyword list is left
out of RRF; its dense list and the exact-title boost stay. Switch `SEARCH_REWRITE_KEYWORDS`.
**Supersedes:** nothing; refines §3.1 "RRF fuses actual available result lists".
**Rationale:** After the rewriter fix (2026-10-23) long questions are rewritten, but their own
literal words still steered keyword search: "how do I stop a RAG system from making things up"
kept two "stop" papers from the original's keyword list. Blind-graded on the 12 of 79 logged
searches it changes: 124 → 138 points (6 better, 1 worse, 5 equal). The guard is what keeps
titles safe: dropping the list whenever a rewrite happened lost "Direct Preference Optimization:
Your Language Model is Secretly a Reward Model" from the top 10, because the rewriter shortened it;
every known title tested matches at least one paper word for word, and all 9 stay first.
Also measured and rejected the same day: requiring the rarest words instead of falling back to
any word (keyword top-10 hit rate on 487 LitSearch questions 33.9% → 11.1%), phrases for
hyphenated terms (neutral), and topping up a short every-word list with any-word matches (+1.4
points keyword-only, but its extra RRF votes pushed the DPO paper out of the top 10).
**Action items:** Set `SEARCH_REWRITE_KEYWORDS=on` on the Space; watch search_log for rewritten
queries.

### 2026-10-24 — Trending v2: why a paper trends, rising topics, a few days' step-up in search
**Decision:** Three additions to Hugging Face Daily Papers, each behind its own switch.
(1) Every trending card says why in counts from the lists only: its place on its day ("#1 of 92
papers on 30 Sep") and, when in the top quarter of a week of 20 or more, its place in the week
("top 1% of this week's 404"); Hugging Face's one-line summary is shown labelled as theirs;
comment counts are never shown. (2) Topics (switch `TRENDING_PAGE`, page `/trending`): once a day
the last 26 weeks of stored lists (`hf_daily_papers`) are clustered as §3.3 clusters a reader's
saves (Ward on L2-normalised vectors, K = 24, medoids, Hungarian-matched ids). A topic is rising or
cooling only when the slope of its weekly *share* beats the same slope with every paper's week
shuffled 2,000 times, Benjamini–Hochberg q < 0.05, and it is shown only under a phrase from its
papers' titles, keywords and summaries that at least 30% of them carry; no model names topics.
(3) Search (switch `SEARCH_TRENDING`, off / shadow / on): a top-quarter paper of this week that
retrieval already found in its first 50 may take one of 2 extra cross-encoder places; if it scores
at least half the best, it gains up to 0.25 × the best score, full for 3 days on the list and gone
at 7, at most 2 papers per search, and the moved result is tagged "Trending on Hugging Face".
**Supersedes:** nothing; the 2026-10-23 shelf entry stands, and the feed's quota and served order
are untouched (the step-up applies to search only).
**Rationale:** Measured on 26 weeks (5,198 papers, 24 Oct): lists ran from 101 to 404 papers a
week and upvotes are heavy-tailed (median 13, p99 271), so only relative places mean the same thing
every week; comments carry no signal (median 2, nearly every paper has one); stars track upvotes
weakly (rank correlation 0.27). "Last 4 weeks against before" is near chance (5 topics past two
standard errors at K = 40 where shuffled weeks give 1.7, up to 4), while the 26-week slope test
holds at K = 24 and 40. Hugging Face's own keywords name a topic badly (top three cover a median
21% of it). Social explanations raise trying but not liking (Sharma & Cosley, WWW 2013), so
trending stays a labelled extra and is judged by saves and reads. After the 24 Oct re-harvest,
99–100% of the lists' papers have vectors in the corpus.
**Action items:** `TRENDING_PAGE=preview`, then `on`. `SEARCH_TRENDING=shadow` for 7 days, compare
`search_meta.trending_shadow` moves with graded relevance, then `on` only if relevance holds.
After 7 days of `hf_upvote_history`, add momentum facts ("+120 upvotes since yesterday").

### 2026-10-24 — Trending v2 deployed; the search step-up goes straight to on
**Decision:** Deployed a572e3d with `TRENDING_PAGE=on` and `SEARCH_TRENDING=on`, skipping the planned
week of shadow. The tag also marks a trending paper the step-up applies to that already ranked where
it is: it states a fact about the result, not that the result moved.
**Supersedes:** the 2026-10-24 action item "`SEARCH_TRENDING=shadow` for 7 days".
**Rationale:** Replayed in shadow on the production stores and keyword index: all 84 distinct logged
searches (20–24 Oct) and 15 written on this week's trending subjects. No result changed order in any
of the 99. Four results would carry the tag, each already at #1 to #3 and on topic (StreamEval for
"evaluating streaming video generation"); the two trending papers that auditioned into the
cross-encoder both stayed out, below half the best score. Shadow mode records nothing that on mode
does not (one counter, `search_trend_<mode>`), so a week of it would not have taught more.
**Action items:** Watch `search_trend_on` in /healthz/runtime against searches. If the step-up proves
too timid to ever move a paper (likely, on this evidence), measure looser settings (3 auditions, half →
0.4 of the best score) on the replay before changing them.

### 2026-10-25 — The trending shelf is always there: chosen areas count, shown papers repeat last
**Decision:** The "Trending in your interests" shelf shows on every feed tier, not only the
clustered one. A Daily Paper qualifies by closeness to a saved interest (unchanged bar) or, failing
that, by being listed in one of the reader's chosen areas (onboarding, /interests), scored at 0.50
plus the upvote term, so saves lead and areas fill. Places go round the interests and areas, best
first. Papers shown before (impressions, 7 days) no longer leave the shelf; they come after every
unseen one. The papers of the feed page below stay excluded, as do saved and dismissed ones. When
nothing qualifies, the shelf shows the week's most upvoted under "Trending this week". /trending adds,
per chosen area, its count of the week's papers and its 3 most upvoted.
**Supersedes:** the 2026-10-23 shelf rules "Tier 1 only", "no shelf below 3 on-topic papers" and
"shown is shown".
**Rationale:** On 25 Oct the owner, re-onboarded after the Turso switch with 2 saves and 6 areas, lost
the shelf: 7 of the week's 312 papers fitted the two saves, the first shelf showed 6, the next had
1 and hid, and it was a weekend, so no list arrived to refill it. The same week held 38 robotics, 118
vision, 137 AI and 102 language papers by category: the areas a reader picks are enough to show what
is trending in them, with no saves at all. The shelf is a separate block (it takes no feed slot), so
the quota rules of §3.1 are untouched.
**Action items:** Watch shelf saves against feed saves; if repeats draw no clicks, lower their share.

### 2026-10-25 — Trending becomes a main tab; new readers see trending in their areas first
**Decision:** With `TRENDING_PAGE` visible, the top and bottom bars read Feed · Trending · Search ·
Library, and Collections moves inside Library (Saved · Collections · Recent). /trending names the
lists it shows, leads with chips for moving topics and the reader's areas, gives shares in plain
numbers as well as percentages, and lists named topics that fail the trend test as "Steady" with their
current share, never as moving. Each named topic has a page (/trending/topics/<id>) with its line,
this week's papers, its most upvoted, recent arXiv papers nearest its middle paper (vector search on
the recent shard, labelled as not from the lists) and its nearest topics. A reader with fewer than 5
saves sees the trending shelf above the first feed card, titled for their areas; later it stays after
the fourth card. New visitors still start at onboarding.
**Supersedes:** the shelf placement in the 2026-10-23 entry for readers with fewer than 5 saves.
**Rationale:** The owner's call after the Trending Tab Plan (claude.ai/artifact/GLTUJffFW1UBejaypZYhHq):
onboarding explains the areas and stays first; trending in those areas is the first thing the feed
shows, then the feed itself. YouTube closed its single global Trending page in July 2025 after five
years of falling use; trending cut by topic and woven into personal pages is what lasts. Showing the
10 steady topics beside the 5 tested ones triples what there is to explore without claiming a trend.
The shelf and topic pages take no feed slot, so §3.1 is untouched.
**Action items:** Following a topic is not built. The topic page's "recent arXiv papers like this" is
the retrieval a followed topic would use; judge it there first. The proposed follow seeds the feed
the way following a collection already does, by saving a few of the topic's papers through the
ordinary save path, which needs no quota change (to be decided).

### 2026-10-25 — Trending cards show the paper's first figure; /trending puts papers before topics
**Decision:** Trending cards (shelf, /trending, topic pages) open on the paper's first figure from our
own reader (`paper_source_svc` + `/fig`, with its credit line), never Hugging Face's media or
thumbnails. Each refresh of the lists queues the week's unread papers for that reader, most upvoted
first (`trending_shelf.warm_figures`, at most 200 per refresh), and the moving topics' top papers too.
A paper with no figure yet shows its name or its upvotes on a cover the same shape. /trending runs
68 rem wide and orders: your interests, the week's most upvoted (the top one wide, then 9),
rising/cooling topics with labelled lines and small figures, your areas, steady topics as table rows,
and the method folded.
**Supersedes:** the /trending layout in the 2026-10-25 "Trending becomes a main tab" entry (topics
first); the page's top grows from 9 to 10.
**Rationale:** Of the week's 312 Daily Papers on 25 Oct, 112 (36%) had any Hugging Face media and 73
of those were MP4; their thumbnail is the PDF's first page. Our reader had a figure for 179 of 187
papers it had read, served from our origin with licence credit. Logged out, the first paper card sat
about 3,300 px down the live page behind 16 topic boxes. The shelf still takes no feed slot (§3.1).
**Action items:** Reading runs at about one paper a minute (arXiv's crawl delay); the first deploy
queued 211 never-read papers, after which about 60 a day join. `paper_sources` is replicated, so a
deploy keeps what was read, but thumbnail files are not: queue read papers whose file is gone so the
first viewer after a deploy doesn't wait. Prefer a wide figure over a logo. Compare save rates per
trending policy id over two weeks.

### 2026-10-26 — Qwen-first Groq credential failover (opt-in, off by default)

**Decision:** Preserve model preference while failing over credentials: attempt
eligible keys on Qwen before the next configured model. Scope failures to the
credential, shared quota/permission group, model, or provider rather than blindly
sweeping every key. One total generation deadline and disabled SDK retries bound
latency. Rewrites preserve the original query on exhaustion; summaries and
explanations remain optional and honor abstention.

**Implementation:** `app/llm_router.py`, opt-in service wrappers, task-scoped
rollout flags, cancellation and concurrency bounds, actual-model explanation
cache attribution, and a sanitized access-check CLI. Default-off preserves the
legacy route. Cache identity is abstract, prompt and actual model; for the head
of the chain it is the old key, so cached explanations and feed cards keep
working. A key takes concurrent requests; only a recovering scope is held to
one probe. Retrieval, EWMA, quotas, and scoring are unchanged.

**Integration:** Built on the stack the Space runs (`456f47b`), preserving the
October 4 model comparison and default Qwen -> GPT-OSS 20B preference (the
first two `GROQ_MODELS`), and the rewriter's reply guard. AI usage logging,
full-abstract repair, and redesigned paper rendering remain in place. The old
working branch's 120B-first proposal is superseded by that recorded evidence.

**Limits:** The historical ranking has not been remeasured. Qwen's preview
status must be watched. A live check with the one local key passed on both
models (Qwen 192 ms, GPT-OSS 20B 474 ms). Keys in one Groq organization share
its limits, so rotation adds quota only across organizations. Token pre-reservation,
aggregated health counters, distributed coordination, and quality evaluation
remain pending. [The failover plan](../LLM-FAILOVER-PLAN.md) contains the
implementation checkpoint and release sequence.

### 2026-10-30 — Search models run without holding the GIL (opt-in, off by default)

**Decision:** Trace BGE-M3's transformer and the search cross-encoder with
`torch.jit` at load, check the traced copy against the eager model on probe
inputs, and serve with it (switch `SEARCH_MODEL_TRACE`: off, shadow, on).
Shorten Python's GIL switch interval (`GIL_SWITCH_INTERVAL_MS`, 0 = Python's
5 ms default; 0.5 recommended).

**Rationale:** Every torch op called from Python retakes the GIL. While any
other thread runs pure Python, each retake waits up to the switch interval,
so a search stalled for seconds with the CPU idle (Space, 26 Oct: "bert
paper" 9.3 s, encode 3.4 s, cross-encoder 4.8 s). Measured on the app's own
search path with an arXiv HTML parse looping in the background: median
11.0 s per search today, 0.37 s with both settings, 0.35-0.39 s with no
background work; top-10 lists identical (20/20), traced outputs bit-identical
(0.0 difference on 400 search pairs and 40 encodes). Compared on the same
harness: the switch interval alone (0.1 ms: encode 2.5x, cross-encoder 1.7x
slower than idle), parsing in a separate process (fixes only that one source;
the Space's actual contender was never identified), and the models in their
own process (equally fast, far more moving parts).

**Supersedes:** nothing; scores, ranking and models are unchanged.

**Action items:** `app/model_trace.py`; `compute_pool.configure_gil()` at
startup; `/healthz/runtime` reports `models.traced` and
`cpu.gil_switch_interval_ms`. Roll out with `SEARCH_MODEL_TRACE=shadow` first
(confirms tracing passes on the Space), then `on` with
`GIL_SWITCH_INTERVAL_MS=0.5`, and compare encode and cross-encoder p50/p95 on
`/healthz/runtime` before and after. A trace that fails or differs falls back
to the eager model.

### 2026-10-30 — A short search that names a paper shows that paper first (opt-in, off by default)

**Decision:** For searches of up to 4 words, ask the primary Groq model
(only the first of `GROQ_MODELS`) for the exact title of the paper the search
names, in a call of its own alongside the rewrite. If that title matches a
corpus title almost exactly (difflib >= 0.92; most cited on a tie), put the
paper first and label it. Switch `SEARCH_NAMED_PAPER`: off, shadow (record
in search meta, change nothing), on.

**Rationale:** Famous papers are found by nickname ("resnet", "lora", "gpt-3
paper"), but their titles rarely contain it and later papers that do fill
every retrieval list: today 2 of 30 such originals reach page 1, and most are
in none of the four top-60 lists. Measured 2026-10-30 against rule-built sets
(Papers with Code method and dataset names by usage, LitSearch, a held-out
tier never inspected while building):

| | today #1 | with pin | another paper pinned | topic searches pinned |
|---|---|---|---|---|
| 302 named searches | 60 | 132 | 7 | — |
| 140 held-out names | 47 | 64 | 6 (2 displaced a correct #1) | — |
| 238 topic searches | — | — | — | 7, all the field's canonical paper |

Alternatives on the same sets: a title-alias table without an LLM (+2 on the
held-out names), folding the title into the rewrite call (no more papers
found, but it changed a quarter of the rewrites), looser title matching (+3
papers, 4 topic searches pinned to minor papers), and gpt-oss-20b as the
answering model (pins a paper on 25% of topic searches, Qwen on 6%).

The pre-registered limits (another paper pinned on at most 3% of named
searches, topic searches pinned at most 5%) were missed narrowly: 4.3% on
the held-out names and 5.0% on the topics. Most of those pins are a sibling
paper (Llama 2 for "llama"); clearly wrong ones were "trpo" -> PPO and
"deepmind control suite" -> DreamerV2. Shipping it is the owner's call on
that trade.

**Supersedes:** nothing; retrieval, fusion and reranking are unchanged. The
pinned paper is added after them.

**Action items:** `app/named_paper.py`, `groq_svc.name_paper` (feature
`search_paper` in AI usage; query text expires with the other search
features). One extra Qwen call per search of up to 4 words, ~60 tokens. Roll
out `shadow`, watch `named_paper_*` counters and `named_paper_wait_ms` on
`/healthz/runtime`, then `on`.

### 2026-11-03 — Hacker News as a second signal: a paper-page block, a Lasting list, and HN lately on /trending

**Decision:** Count every Hacker News comment and story that links an arXiv
paper (via the HN Search API by Algolia; `scripts/hn_harvest.py`, a stage of
the daily job) and show the counts on three surfaces, each behind its own
switch, none of them in the feed:

* `HN_PAPER`: an "On Hacker News" block on the paper page (v2): how many people
  linked it, in how many separate months, a strip of people per year, and its
  three main threads, linked.
* `HN_LASTING`: `/trending/lasting`, the papers HN keeps coming back to. A paper
  is listed when at least 3 people linked it in at least 3 separate months,
  where a month counts only when someone who had not linked it before did
  ("new-voice months"). The page offers the controls DAIR.AI's Hacker Papers
  does, one list per page: views "Closest to you" (`trending_shelf.rank`
  with people on HN as the popularity term, `votes_key="people"`), "Most
  lasting", "Longest running", "Hidden gems", "Recently mentioned" and
  "Saved"; sorts by newest, oldest, most people, most threads; filters by
  the year a paper appeared and by five broad fields. A hidden gem is a
  lasting paper cited 1 to 49 times and at least 2 years old (346 of 1,843;
  a count of 0 is left out, since NeRF, DeepSeek-V3 and Gemini all read 0).
  Each row carries a bar per year since 2007 and its eight most relevant
  threads in date order.
* `HN_FRESH`: "On Hacker News lately" on `/trending`: papers linked by at least
  2 people in the last 30 days, or submitted as a story that reached 20 points.

The words are "linked" and "brought up", never "recommended".

**Rationale:** Karpathy's HackerTube (31 Oct 2026) and DAIR.AI's "Hacker Papers"
showed that persistence across months filters HN's one-day spikes. Measured
on every HN link to arXiv up to 3 Nov 2026 (49,639 links to 28,447 papers,
1,309 requests, 5 minutes):

* Karpathy's rule passes 2,080 papers; for 214 of them one account wrote half
  or more of the links, and one passed because one user linked it 14 times.
  The new-voice rule passes 2,023, and 86 of the top 100 are the same.
* Most links are citations in an argument, not recommendations: 8 of 10
  sampled comments on "Markets are efficient if and only if P = NP" (4th on the
  list) used it as a rebuttal. So no surface claims approval.
* HN is a second source where Hugging Face's lists are thin: of 145 papers HN
  discussed between August and November, 33 were on Daily Papers, and HN covers
  maths, theory and physics, which those lists barely touch (the gap the
  2026-10-23 trending entry left open for readers outside ML).
* 1,843 of the 2,023 are in the corpus; the rest are mostly categories never
  ingested (gr-qc, physics.pop-ph, cs.PL, hep-th, math.HO). Lists count them
  but show only papers that open.

Personal ranking reuses the shelf's ranker unchanged apart from the
popularity key. For a reader with five saves in quantum computing and
cosmology, the closest lasting papers were Preskill's NISQ paper, Boixo et
al. on quantum supremacy and the surface-code papers; nothing cleared the bar
for cosmology.

**Supersedes:** nothing. No feed slot, retrieval, fusion or reranking changes
(§3.1, §3.4 untouched); the lists are separate ranked surfaces with their own
§3.11 policy ids (`hn_lasting_for_you_v1`, `hn_lasting_list_v1`,
`hn_lasting_{running,gems,recent,saved}_v1`, `hn_fresh_page_v1`, candidate
sources `hn_lasting`, `hn_fresh`). No LLM.

**Action items:** Turso tables `hn_mentions`, `hn_comments`, `hn_threads`,
`hn_state` (daily job; one-off backfill `daily_refresh.py --hn-only --hn-since
2007-01-01 --hn-workers 6`). `app/hn_svc.py` loads them in pages of 5,000 by
rowid when `hn_state.loaded_at` changes (~90,000 rows a day and at each start,
under 2% of the free plan's monthly reads), and holds the counts in memory, so
no request reads Turso. Roll out each switch `preview` then `on`. Next, not
built: HN lately as a second source for the feed's trending shelf (its own
policy id), labelling how each comment uses a paper (stored in `hn_comments`
for that), and ingesting the 180 missing lasting papers (writes the vector
store; needs the owner's OK and a shard decision, since the ingest writes
only the recent shard).

### 2026-11-07 — Audit follow-through: full abstracts, author search, rewriter gate, sync fixes
**Decision:** Five behaviour changes from the 4 Nov code audit, each with a test
that failed first.
* The sidecar serves full abstracts. `scripts/sidecar_full_abstracts.py` fills
  `papers.abstract_full` from the local Kaggle CSV for 1,439,872 of the 1,440,395
  abstracts cut at 500 characters (73% of the corpus, all before June 2025),
  matched on their first 120 characters. `abstract_preview` stays the opening,
  so the keyword index keeps its size (88 logged queries: median 14 ms vs
  19 ms). `papers_fts` now indexes authors.
* A query that is only an arXiv id or a link to one paper opens `/p/<id>`.
* The query rewriter skips technical phrases (three or more words joined by a
  preposition, no question or casual wording). Live log: 6 of 25 rewrites only
  removed "for"/"with"; on the 88 logged queries the LLM gets 40 instead of 49
  and all 14 meaning-changing rewrites are still sent.
* Interest ids for unmatched clusters start above every old id (F6), and the
  Turso push replaces a reader's clusters as a set, so dropped clusters no
  longer return on restore.
* Text-watermark tables are pushed with `>=` plus a per-second content set
  (F11), so a row written in the same second as the last push is not skipped.
**Supersedes:** the 2026-10-15 action item "backfill full abstracts" (done from
the CSV; no arXiv requests).
**Rationale:** Full text raises the reranker's MRR@10 from 0.563 to 0.611 at
depth 10 on the 847 known-item queries (2026-10-15 entry). The other changes fix
measured defects; none changes fusion, quota or scoring (§3.1, §3.4).
**Action items:** Watch `/healthz/runtime` `search.bge_rerank_time_ms` after the
deploy: full abstracts fill the 256-token reranker window, so pairs are longer.
If the median rises past ~1.6 s, set `RERANKER_MAX_LENGTH=192` as a Space
variable. Then re-run `scripts/embedding_eval/search/rerank.py` on the new
sidecar and decide on depth 20.

### 2026-11-08 — Interests from what readers do; Pass no longer hides a field
**Decision:** (owner's decision, 8 Nov.)
* Interests are clustered from a reader's taste history: saves (weight 1.0),
  papers asked about (0.6) and papers opened (0.3), the last two from the past
  30 days, at most 60. Importance is recency × weight. A paper since passed on
  or un-saved is excluded; opened and asked papers are excluded from candidates.
* Asking a question writes an `ask` interaction (paper id, never the text).
* Category suppression is removed. Pass means "not this paper" or "wrong match"
  and updates the negative profile only.
* Next, not built: scale each interest's quota share by the reader's engagement
  with it (opens + saves against impressions), clamped 0.5×–1.5×, keeping the
  `F_min = 3` floor, so a skipped topic shrinks but never reaches zero. Needs
  per-reader exposure history that survives deploys.
**Supersedes:** CLAUDE.md §3.7 item 4 (category-level suppression); the Phase
4.3 suppression design; the "saves only" input to §3.3 clustering.
**Rationale:** The owner's feed: 7 saves, all on attention, gave 2 interests,
both attention, while 38 opened papers spanned LLM reasoning, vision, robotics
and economics. Replayed on the owner's current history, the new input gives 5
interests (attention 68%, vision 12%, ML for economics 8.5%, RL for LLMs 5.7%,
robotics 5.6%). Readers open far more than they save, so saves alone starve the
clusterer. Three Passes in cs.LG removed cs.LG from a multi-interest reader's
feed (tests/test_taste_signals.py reproduces it).
**Action items:** Done: `db.get_taste_history`, `compute_clusters` /
`per_save_clusters` take weights, `ask` events, suppression removed. Watch the
number of interests per reader and per-interest click/save rates; the 0.6/0.3
weights are a starting point, not measured.

### 2026-11-08 — The search rewriter measured on and off (audit F22)
**Decision:** Keep the LLM rewriter as it is. Add no word cap below the
existing 12-word reply guard. A rewrite that only changes case, spacing or
hyphen characters now counts as no rewrite, so it no longer pays a second
encode and two more retrievals.
**Supersedes:** The audit's (4 Nov) proposals to cap rewrites at 8 words and
to gate on "looks conversational". Both are measured here and change nothing.
**Rationale:** 200 queries with known answers. 50 each from LitSearch inline,
LitSearch manual, synthetic keyword and synthetic question, all sent to the
rewriter by today's gate. Each ran through the real `hybrid_search_svc.search`,
with rewrite off, on, and on with `SEARCH_REWRITE_KEYWORDS=on`; the named-paper
pin was off.
* **Rewrite on vs off:** MRR@10 0.289 vs 0.286, hit@10 52% vs 50%. 14 queries
  better, 18 worse, 128 the same (sign test p = 0.60). No effect on precise
  research questions or keyword queries.
* **Rewrite length:** only 3 of 160 rewrites ran past 8 words, all faithful
  ("Sgr B 6.4 keV Fe I line cosmic ray electrons"). An 8-word cap scores the
  same as no cap, and none of the 23 live rewrites in search_log runs past 6
  words.
* **Echoes:** 7 of 160 "rewrites" were the query with ASCII hyphens or
  different case.
* **`SEARCH_REWRITE_KEYWORDS`:** MRR@10 0.301 but hit@10 45%. The known paper
  left the top 10 in 15 queries and entered it in 1. LitSearch manual fell from
  40% to 26%, synthetic questions from 72% to 62%. The 2026-10-23 entry
  measured it on 12 casual logged questions. On researcher-style questions it
  costs recall.
* The rewriter's measured gain is on casual, vague queries (2026-10-30: nDCG@10
  0.729 → 0.799 over 10 logged rewrites). This set has few of those, so the
  result supports keeping it, not dropping it.
**Action items:** Done: `groq_svc._settle`. For the owner: check whether
`SEARCH_REWRITE_KEYWORDS` is on in the Space variables, and decide whether to
turn it off given the recall loss above.

### 2026-11-13 — The feed's Qdrant searches: seen papers filtered inside Qdrant, oversampling 2, a shard deadline (audit P2, P4)
**Decision:** The feed's interest, session and fallback searches send the
reader's seen papers to Qdrant as a `must_not` filter on `arxiv_id` and ask for
exactly their limit, not twice it (sets over 5,000 ids keep the old way). They
rescore at `FEED_OVERSAMPLING = 2` instead of search's 8, and give each shard
`FEED_SHARD_DEADLINE_S = 2.5` s: a shard that has not answered is left out of
that page, as a failed shard already was; if none has answered, the first
answer is waited for. Every fan-out records each shard's time
(`/healthz/runtime` `shard:<label>`), and late shards are counted
(`shard_late_<shard>`). Search keeps `SEARCH_OVERSAMPLING = 8` and no deadline.
**Supersedes:** The audit's (4 Nov) P2, one batched request per shard. Measured,
it is no faster: the time is Qdrant's work, not the number of requests.
**Rationale:** On the Space, 14 Tier 1 builds since 8 Nov took 3.3 s at the
median and 11.9 s at p95, and 2.6 s / 10.7 s of that was the per-interest
searches. Rescoring reads each candidate's stored vector from disk, and the
feed read about 1,600 per query per shard (limit up to 100, doubled for the
seen filter, times oversampling 8). Cold, against the live shards, with fresh
paper vectors each run:
* One call per search vs one batch per shard: 9.2 s vs 9.3 s (3 interests),
  14.2 s vs 14.1 s (6 interests).
* The real code, today vs this change: 8.9 s → 1.9 s (3 interests),
  14.2 s → 1.9 s (6 interests). No shard missed the deadline.
* Each interest's top 30 against today's lists: 97–99% the same papers at 2x,
  98–100% at 4x (4x costs 3.4–3.6 s). Recall of the 200 nearest against exact
  search on a single shard: 0.93 at 2x, 0.98 at 4x, 0.99 at 8x.
* Each shard applies the filter itself: the two nearest papers, excluded, never
  came back from a, b or recent.
The feed's candidates are rescored, quota-arranged and diversified afterwards,
so a 2–3% change at the edge of each interest's pool is not what a reader
sees; a 9–14 s first page is.
**Action items:** Done: `qdrant_svc` (`_exclude_filter`, `_search_params`,
`_fanout(deadline_s)`), `recommendations._feed_query`, PHASE8 Tier 1 list. After
deploy: read `shard:search_by_vector_with_scores` and `shard_late_*` in
`/healthz/runtime`, and set `FEED_OVERSAMPLING=4` in the Space if a reader's
feed looks thinner (no rebuild needed).

### 2026-11-13 — What the feed showed and who follows what survive a deploy (audit F23)
**Decision:** `feed_exposures` (append-only, id watermark, paged restore),
`feed_impressions` (upserted, `shown_at` watermark) and `collection_follows`
(`updated_at` watermark) are replicated to Turso with the existing
`turso_sync` machinery. An unfollow keeps its row with `active = 0`, so the
change replicates; `get_followed_slugs` reads `active = 1`. `/admin/feed`
shows cards shown per day, what readers did with them (same paper, same
`query_id`), rates by position, tier and source, and the feed's and each
shard's speed.
**Supersedes:** CLAUDE.md §3.4b "`feed_impressions` is not replicated" and the
`feed_exposures` schema comment's "not replicated, highest-volume table". The
audit's proposed daily roll-up table: replicating the log itself keeps every
analysis possible, where a roll-up fixes the questions in advance.
**Rationale:** On a free Space the local database starts empty on every
deploy, and these three tables were never restored: a returning reader's
seven-day "already shown" memory, their follows, and the only record of what
the feed showed (the denominator for click and save rates, propensities for
§3.11, and the input the planned engagement-scaled quota needs). The volume
argument was made before there was traffic to measure: 1–3 readers a day now
write a few hundred rows, against a free Turso allowance in the millions.
`collections_svc.py` and `db.py` already said follows were replicated; they
were not.
**Action items:** Done: `turso_sync.TABLES` + `REMOTE_DDL`, the follows
migration, `analytics.feed_report`, `/admin/feed`. Not replicated, on purpose:
`cluster_snapshots` (4 KB per interest per build; rebuilt from history),
`ui_events`, `ask_log` (local, pruned at 30 days). Revisit volume if exposures
pass ~100k rows a month.

### 2026-11-13 — Zilliz removed; audit clean-up (F26, X1–X7, F14)
**Decision:** The Zilliz sparse arm is removed: `zilliz_svc`, its `/healthz/deep`
ping, the ingest writer (already off by default), `pymilvus`, and the `ZILLIZ_*`
settings. Search fuses Qdrant dense and FTS5 keyword lists; without an FTS index
it is dense-only. Also removed: the RRF-over-interests helper
(`multi_interest_search`, forbidden by §3.1, used only by the benchmark, which
now runs the real per-interest quota path), the point-ID mapping
(`lookup_qdrant_ids`, `paper_qdrant_map`, unsafe under sharding), the HF
discovery shadow pipeline (never served, superseded by the trending shelf),
dead helpers and settings, and two stale diagnostic scripts built on Zilliz.
Test packages move to `requirements-dev.txt`. Cookie lifetime uses
`COOKIE_MAX_AGE` everywhere.
**Supersedes:** CLAUDE.md §3.1 "Zilliz is the fallback when FTS is unavailable"
and its Zilliz schema rule; the 2026-08-12 decision to keep a sparse fallback.
**Rationale:** The image always ships the sidecar with FTS, so production never
used Zilliz, and it indexed only the pre-2025-06 snapshot. Its token is in git
history; removing the service is what retires it. Each removed helper had no
production caller (checked with grep across app, tests, scripts, templates).
**Action items:** Done in code. For the owner: revoke the Zilliz token in the
Zilliz console (or delete the cluster), then delete the `ZILLIZ_*` secrets from
the Space. Kept on purpose: the uint8 path (X8, verified a no-op on all three
float16 shards but tied to `/healthz/ab` and two eval scripts) and the MiniLM /
LightGBM rollbacks (X9, documented options in §3.4).

### 2026-11-13 — Search: boosts sized for the cross-encoder, title auditions, landmark queries, more results and filters, a nightly check (audit F15, F16, F18, F24)
**Decision:**
* After the cross-encoder, the title boost (except an exact title, which keeps
  2.0) and the citation boost are scaled by 0.3 (`_BOOST_SCALE_AFTER_CE`).
  Without a cross-encoder pass they stay at full strength.
* A query with "seminal", "popular", "most cited" and the like multiplies the
  citation boost by 5, and those words are no longer required FTS terms.
* Up to two papers from fused ranks 11–50 whose title the query names (exact
  title, or a query of 3+ words found whole in the title) take the last places
  in the cross-encoder's window, so they can be shown at all.
* A search keeps its fused top 50 (`more_ids`). "More results" pages through
  it and the year/area filters narrow it, with no new search; pages after the
  first are in fused order. Positions continue across pages (§3.11).
  (2026-11-20: also re-sorted by citations or date, with counted menus; see that entry.)
* `.github/workflows/search-check.yml` runs 100 fixed known-answer searches
  against the live Space nightly and fails below floor hit@10 / MRR@10.
**Supersedes:** The boost calibration "against max_rrf" for the post-cross-
encoder ranking; the boosts were sized for RRF scores, which have no meaning
of their own.
**Rationale:** Replayed on 847 known-answer queries (LitSearch + synthetic)
with the production cross-encoder's cached scores (mxbai-xsmall, 256 tokens,
full abstracts) and the app's own `_title_match_rerank`:
* Boosts ×0.3 after the cross-encoder: MRR@10 0.584 → 0.612 (95% CI of the gain
  +0.018 to +0.038), top-1 50.5% → 55.3%, 83 queries better and 39 worse; every
  query set gains (broad 0.381 → 0.409, specific 0.506 → 0.513, keyword
  0.656 → 0.712, question 0.813 → 0.855). ×0.2 scores the same, ×0 is noisier.
* Citations ×5 for landmark queries, every query read as asking for landmarks:
  MRR@10 0.425 → 0.459 where the known paper has 500+ citations, 0.634 → 0.603
  where it has fewer; ×8 gains nothing more.
* Title auditions change nothing on this set (research questions, not titles);
  they are for the known-item case the audit reproduced (an exact title at
  fused rank 11 never shown). A cross-encoder window of 20 instead of 10 scores
  the same MRR at twice the cost and is not done.
**Action items:** Done in code. For the owner: add the Space's owner token as
the GitHub secret `PREVIEW_TOKEN`, so the nightly check's searches stay out of
the dashboards, and read the first run's numbers to set real floors.

### 2026-11-13 — Feed repairs: session share, one-save interests, interest count; Ask, plain terms, ops digest (audit F4, F19, F27, F20, F21, F25)
**Decision:**
* **F4** Interests and the short-term supplement share one scale
  (`fusion.group_weights`), in the per-interest MMR budgets and in
  `enforce_quota_on_ranking`: the supplement keeps its pool share, the
  interests split the rest by importance. 60 slots for importances 4.0/2.0 and
  a 10-paper session: [39, 19, 2] → [33, 17, 10]; the first session paper moves
  from card 30 to the first page.
* **F19** `MIN_SAVES_FOR_INTERESTS = 1`: one save runs the interest path
  (scoring, recency, MMR, exploration); Tiers 2 and 3 are fallbacks only.
* **F27** The number of interests is the Ward cut with the best mean
  silhouette, one interest below `SILHOUETTE_MIN = 0.12`; the no-singleton
  descent and singleton merge stay. Replaces the largest-gap cut.
* **F20** Ask prompt `a2`: limitations are the paper's own, anchors never in
  the answer; leaked LaTeXML ids are removed from answers.
* **F21** `app/plain_prewarm.py` writes "In plain terms" ahead for each area's
  starter first page and the week's trending papers, at most
  `PLAIN_PREWARM_DAILY = 150` a day, stopping after 3 failed calls.
* **F25** `ops_daily` (replicated): errors per module, boots, search/feed p50
  and p95, late shards, per UTC day; `/healthz/runtime` `errors` shows counts
  since the restart and the last 20; `/admin/feed` shows the last 7 days.
**Supersedes:** CLAUDE.md §3.3 "adaptive gap-based threshold" and "From 2
saves"; the 2026-09-30 entry's gap cut (its no-singleton rule stays).
**Rationale:**
* F27 measured on real paper neighbourhoods from the live shards (14 fields,
  a seed paper and its 60 nearest each; same-interest cosine 0.63–0.76), 13
  reader shapes × 20 readers: exactly the right number of interests 30% → 67%,
  mean miscount 1.59 → 0.58. Single-topic readers: 20 papers → 5.2 interests
  today, 1.8 now; 40 papers → 4.2, now 1.0. Main field plus side interests
  (25/4/3/3/2): 2.9 → 3.4 of 5. On the owner's real history (26 papers) both
  cuts give the same five interests.
* F19 from the audit's pipeline run on 15 one-save readers: mean paper age
  4.32 → 2.07 years, exploration 0 → 2 papers a page.
* F4 is the comment's own intent ("neither promoted nor demoted") made true.
**Action items:** Done in code. S7 (the interleave before
`enforce_quota_on_ranking`) kept: it orders the backfilled tail, so removing
it is not output-neutral. Engagement-scaled quota waits for exposure data from
real readers (replicated since this date).

### 2026-11-17 — The front door: a front page, library links, weak-match notice, search-engine basics
**Decision:**
* `/` shows a front page to any visitor without a finished onboarding and
  without a save, un-save or pass (`app/routers/welcome.py`): what ResearchIT
  is, a search box, example searches, "Personalise your feed" (the unchanged
  onboarding), "How the feed works", and the week's 7 most upvoted Daily
  Papers as trending cards with Save and Pass. It replaces the redirect to
  `/onboarding`. A save there marks onboarding done on the next visit, as
  any decision always did. The cards are a ranked surface: `query_id`,
  position, `propensity = 1.0` and `policy_id = welcome_top_v1` ride on each
  and go to `feed_exposures` (§3.11).
* A reader's library opens in another browser from one private link,
  `/l/<token>` (128 random bits, not the user id): Library > Other devices
  makes, replaces or turns it off. A browser with no saves of its own
  switches at once; one with saves is asked, then its saves (where the
  library has no decision on the paper) and follows are added. Switching
  POSTs must come from this site (Sec-Fetch-Site / Origin). `library_links`
  replicates to Turso. Rate limits: `/l` 20 and `/api/library-link` 10 a
  minute per address.
* A search whose best cross-encoded match is below `SEARCH_WEAK_MATCH = 0.15`
  says "None of these is a close match", keeps the results, and skips the AI
  overview. Not shown when a named paper was pinned.
* `/robots.txt` (keeps crawlers off search, `/api/`, personal pages and
  library links) and `/sitemap.xml` (public pages, collections, this week's
  papers, Hacker News lasting papers, collection papers and papers with a
  plain-language summary; at most 5,000). Links that leave the site use
  `PUBLIC_URL` (https) for `og:url` and the canonical link; every page has a
  preview picture, the paper's first raster figure or `static/og.png`;
  personal pages and search results are `noindex`. Paper pages have Share.
* Onboarding cards for High Energy Physics, Astrophysics, Condensed Matter,
  Physics (general) and Mathematics say how much of their pre-mid-2025
  literature the corpus holds (`AREA_COVERAGE_NOTES`).
**Supersedes:** the Phase 5 rule "redirect new users to onboarding".
**Rationale:**
* Of the first 18 outside readers (24 Oct – 16 Nov), 8 never reached a feed,
  15 came only once. The form was the whole first impression; the feed,
  which 6 of them used heavily (25 saves), was behind it.
* A reader is a cookie; a new device or cleared cookies lost everything, and
  there are no accounts or email to fall back on.
* Weak-match threshold from the top cross-encoder probability over the dense
  top 10 (production text format, mxbai-xsmall, 256 tokens): below 0.15 are
  10 of 30 everyday web searches ("recipe for butter chicken", "Paytm product
  manager questions"), 1 of 100 known-answer research queries and none of 30
  short real queries ("lora", "mamba", "black massive holes"). Short
  everyday searches with real papers behind them ("bitcoin price today",
  0.76) are not flagged, and should not be.
* Coverage notes from the sidecar: papers from 2024 against the 12 months
  from 2025-07 by primary category (hep 18%, cond-mat 32%, astro-ph 40%,
  physics.* 49%, the five maths categories 57% with algebraic geometry and
  PDE analysis near 25%); these fields grow a few percent a year, so the
  ratio is close to the share held.
**Action items:** Done in code (branch `feat/front-door`). Next: email
digest and sign-in by email link (needs a sending address), then invite
readers and read `/admin/feed`.

### 2026-11-17 — Lasting, redesigned: the chart, this week, comebacks, quotes and the story
**Decision:** `/trending/lasting` (switch `HN_LASTING`) leads with what changes
and shows why people link a paper. Same counting rule, same list order.
* **The chart:** every listed lasting paper as one line from its first HN link
  to its latest, a dot per month someone new linked it, stacked by first link.
  `hn_svc.strata` builds it once a load; `static/lasting.js` fetches
  `/trending/lasting/strata.json` (77 KB gzipped for 1,815 papers) after the
  page has drawn. Hover, tap or keyboard names a paper; opening one is a plain
  `/p/<id>` visit with no ranking fields, so §3.11 click attribution is not
  invented. Shown on page 1 of Most lasting / Closest to you, unfiltered.
* **Back on HN this week:** lasting papers linked in the last 7 days (up to 8):
  comebacks first, then new to the list, then by people this week. Policy
  `hn_lasting_week_v1`, own query_id, exposures recorded with the list's.
* **Two views:** Comebacks (linked in the last 30 days after 365+ days with no
  link: 18 of 2,034 on 17 Nov) and Just joined (third new-voice month within
  92 days: 79). Policies `hn_lasting_comebacks_v1`, `hn_lasting_joined_v1`.
* **The lifeline:** a tick per new-voice month on one shared axis (January 2007
  to now) and one height scale (sqrt of new people, full at 6, the 99th
  percentile month), never the paper's own maximum: rows compare only when
  their scales agree.
* **The quote:** at most one passage per paper, cut word for word from a
  comment that links it, links removed, linking back to the comment. Shown only
  when it praises or explains the paper; never a question, a quotation of
  someone else, a bibliography line, a reading list (2+ links or 3+ papers), a
  rude comment, or a sentence the removed link was part of. On the top 100,
  17 get a quote. A plain "sentence around the link" rule gave a weak or
  off-topic quote for about 10 of the top 30, including #1, which is why
  coverage was traded for quality. Comment text is read at load, used and
  dropped.
* **The story:** first link, busiest year (5+ people), the largest thread it
  came up in (labelled as that thread's points, never the paper's) and its
  latest link.
* Filters are three menus on one line; Save on these rows is outlined, not solid.
**Supersedes:** The 2026-11-03 entry's row design (bar per year, chips in three
rows). The counting rule, the list order and the other views are unchanged.
**Rationale:** The page had the right data and showed the least interesting
part of it. The ranking barely moves day to day; "this week" and comebacks
change weekly, which is a reason to return (the 17 Nov plan named retention as
the problem). DAIR.AI's Hacker Papers shows counts and dated threads but no
voice; the quote is what this page adds.
**Action items:** Done in `app/hn_svc.py`, `app/routers/trending.py`,
`lasting.html`, `partials/hn_row.html`, `partials/hn_week_card.html`,
`static/lasting.js`; tests `tests/test_hn_lasting_v2.py`,
`tests/test_e2e_lasting.py` (needs a server with HN data). Next: have the Groq
chain pick a quote from the candidates (no rewriting) and store picks in a new
Turso table, for coverage beyond 17%. That needs the owner's OK.

### 2026-11-20 — Search: sort by citations or date, menus that count, the real publication year
**Decision:** The search's kept top 50 can be re-sorted (Relevance, Most cited,
Newest) as well as narrowed, with no new search:
* Sorting re-orders only papers the search matched, so "Most cited" never
  surfaces a famous paper that merely shares a word. Ties keep the search's
  order; a paper without a count sorts as 0.
* A re-sorted list is a different ranking: its cards carry `policy_id`
  `search_v2_sort_cited` or `search_v2_sort_newest` (§3.11). Relevance keeps
  `search_v2_independent_lexical`. Positions are in the shown order.
* Published offers this year, last year, three and six years back, and
  "Before" the oldest (`since=pre<year>`). Area lists the subject codes the 50
  actually have (up to 8, most common first, named as in
  `app/recommend/labels.py`); the old archive keys (`area=cs`) still work.
  Each choice shows how many of the 50 it keeps, given the other menu's
  choice; an empty year is disabled.
* A narrowed or re-sorted view shows no AI overview (it would ask the model
  again for a list the reader is only rearranging) and says what it is, with
  Clear. The result count is the number of matches kept, not the page size.
* The year on a paper (`turso_svc._to_paper_dict`) is its publication year from
  the arXiv id; `update_date` is the last revision and is only the fallback.
  "Attention Is All You Need" showed 2023 on every card.
**Supersedes:** The 2026-11-13 entry's fixed year list (2025, 2023, 2020) and
eight archive-level areas.
**Rationale:** Checked on production 20 Nov: the filters worked, but "Computer
science" kept 10 of 10 for both test searches, nothing said how many a choice
would keep, and there was no way to rank by citations. On the kept 50, "Most
cited" puts I-JEPA (1,318 citations) first for "jepa", which relevance ranks
outside the top 10. Citation coverage in the sidecar is 74–91% of papers
for 2018–2025 and 37% for 2026. Reading the 40 extra rows for the counts costs
2–6 ms warm on a laptop.
**Action items:** Done in `app/routers/search.py`, `partials/search_results.html`,
`partials/search_more_button.html`, `app/turso_svc.py`; tests in
`tests/test_search_router.py`, `tests/test_paper_year.py`.

### 2026-11-24 — Crawlers leave no trace in reader data; first visits to public pages get a reader id
**Decision:** Every request is classed by `app/bots.py` (search, user_fetch,
training, preview, other; or a person). Bots get the same HTML a person gets
(no cloaking) but no cookie, no reader state, no click, view or exposure row,
no reader-day count and no model call; they are counted only as
`bot:<class>:<name>:<page>` in `ops_daily`. A person arriving without a cookie
at /trending, Lasting or a topic page now gets a reader id on that response, so
the page's exposures are written and their first click matches one. Visits from
AI answers are counted as `ai_ref:<engine>:<page>`. The working plan for search
and answer-engine visibility is `docs/AEO-PLAN.md`.
**Supersedes:** The paper page's "a crawler would only mint a one-row phantom
user" note, which held for views but not clicks: any crawler following a
tracked link (/p/{id}?qid=...) logged a click, and every crawl of / wrote seven
exposure rows. The 2026-11-17 analytics note that cookie-less requests are not
counted.
**Rationale:** Public pages carry 129 tracked paper links across /, /trending,
a topic page and Lasting. Without this, the first crawler visits after
indexing would have outnumbered the 18 outside readers in the log the reranker
will train on (§3.11), and a visit from an AI answer was invisible.
**Action items:** Done on branch `feat/aeo` (`app/bots.py`, `analytics.observe`,
`routers/paper.py`, `main.home`, `routers/welcome.py`, `routers/trending.py`,
`routers/collections.py`, `tests/test_bots.py`; test clients now send a browser
User-Agent, `tests/conftest.py`). Reader counts and CTR from before the deploy
may include crawlers.

### 2026-11-24 — Monthly trend reports are frozen; topic pages live at a slug

**Decision:** Each daily topic computation (`trending_topics.refresh`) is also
stored as the current month's trend report in `trend_snapshots` (replicated to
Turso), served at `/trending/<yyyy-mm>` and `.csv`. A month's row is never
written once the month is over. Topic pages live at `/trending/topics/<slug>`,
the slug made from the topic's name; the numeric address 301s to it. The trend
test itself is unchanged: when no topic passes it, the report says so and names
the largest change as not passing, never as a trend.
**Supersedes:** Topic addresses by numeric id (2026-10-25), which changed on
every restart because ids are matched only against the previous in-memory run.
**Rationale:** A page meant to be cited needs an address and content that do
not change under the citation (docs/AEO-PLAN.md phase 3). On 24 Nov no topic
passed the test on the live 26 weeks (best named q = 0.29); loosening it to
produce a headline would break "never claim more than the data shows".
**Action items:** Done on `feat/aeo` (`app/trend_reports.py`,
`app/routers/reports.py`, `trending_topics.assign_slugs/by_slug/path`,
`tests/test_aeo_reports.py`).

### 2026-11-27 — Weekly digest, catch-up box and daily pages

**Decision:** A reader's weekly digest (`app/digest_svc.py`, `/digest`) lists papers first published in the last 7 days, found per stored interest (`user_clusters` medoids) in the recent shard at depth 1000, cut to the window's arXiv months before metadata is read. Slots are split by `allocate_quotas` (importance-weighted quota with a floor, F = 10, floor = min(3, F // K) and at least 1), never RRF; order within an interest is nearness to its medoid. Readers without interests get the week's most upvoted Hugging Face papers in their areas, labelled as such. Delivery: a private link (`/digest/<token>`, 128-bit, not the user id), RSS, and email through Resend's HTTPS API with double opt-in and RFC 8058 one-click unsubscribe, sent by an external weekly cron (`POST /digest/send`, `DIGEST_CRON_KEY`). The feed shows a "since your last visit" box built the same way over the days since the last visit. `/day/<date>` lists one day's Daily Papers from lists already in memory. All are ranked surfaces: `digest_v1`, `daily_page_v1`, exposures logged, propensity 1.0.
**Supersedes:** nothing.
**Rationale:** Retention, not ranking, is the problem (~1 reader a day). Every comparable product people return to sends a scheduled list (Scholar Inbox: the digest was its users' favourite feature). Depth 80 found 1, 0 and 0 papers from the last week for a real three-interest reader; depth 1000 found 11, 12 and 18.
**Action items:** email needs a domain verified with Resend (hf.space can't be) plus `RESEND_API_KEY`, `DIGEST_FROM`, `DIGEST_CRON_KEY` and a weekly scheduler; until then the link and RSS work alone.

### 2026-11-30 — The dashboard counts people, not browsers

**Decision:** A reader-day counts as a person only when the page's beacon (`POST /api/v`, app/static/app.js) reports in: the page was in view 1.5 s or touched, and `navigator.webdriver` was not true. The beacon adds pages-in-view, seconds in view (capped 30 min a page), and, once a day, the traffic source group (search:google, ai:chatgpt, social:hackernews, direct, other; never the address) and the landing page type to `reader_days` (new replicated columns human, automated, active_s, source, landing). Requests from our own scripts (User-Agent `researchit-…`) are never readers and their searches are logged as the owner's. /admin/readers leads with People, Engaged, Came back, sources, landing pages, the new features, and a reconciliation of everything left out; the raw browser counts stay below.
**Supersedes:** counting every cookie-holding browser as a reader.
**Rationale:** On 30 Nov, of 45 "readers" in 30 days, 18 were the owner's automated test browsers and one was the nightly search check (≈500 of 634 searches). `navigator.webdriver` is set by Playwright, Puppeteer and Selenium unless deliberately hidden; a stealth bot can hide it, so it is a floor, not a guarantee.
**Action items:** none; past days cannot be re-verified and show 0 people before 2026-11-30.

### 2026-12-04 — One page frame: the feed's rail + cards on Search and Library, rail + one column on Trending

**Decision:** Every page uses the wide frame (`--wide`, 84rem): the top bar and footer always, so the logo and links never move between pages. Feed, Search and Library (Saved, Reading lists, Recent, Weekly digest, Other devices) use the feed's `.fx` grid: a rail with that page's controls (interests; Sort/Published/Area; the library tabs) and two columns of cards packed by app.js (`[data-card-grid]`, same row-span packing and `grid-auto-flow: row` as the wide feed, so no card sits above one served before it; interactions log `layout=grid2`). Search's menus live in the rail and each search answer replaces them out of band (`#search-rail`). Trending pages (This week, Lasting, topics, days, reports) get a rail of Trending pages and topic chips beside one wide column. Text and form pages keep a readable measure inside the same frame, aligned to the same left edge.
**Supersedes:** per-page widths (feed 84rem, trending 68rem, search/library 46rem, top bar 64rem except on the feed).
**Rationale:** The owner found the jump between pages "kind of unusable": Search and Library were half the feed's width and the top bar changed size. Mockups of three options were compared (artifact KURpb5rev8sFjyNXRwtqWJ); the owner chose the feed layout for Feed, Search and Library and wide-one-column for Trending.
**Action items:** none beyond the templates; the §3.1 served-order rule now covers the Search and Library grids too.

### 2026-12-04 — "In plain terms" is for a general reader: 2–3 short sentences (prompt v2)

**Decision:** The plain-language summary (`groq_svc._EXPLAIN_SYSTEM`, `_EXPLAIN_PROMPT_VERSION = "v2"`) targets a curious 12-year-old: 2 or 3 short sentences, 45 words at most, everyday words, no jargon or acronyms (a familiar comparison where needed, never one that changes the facts), saying what problem, what was done and why it matters only as far as the title and abstract say. It may add no number, method, example, use or benefit the abstract does not state, and a hard subject is no reason to refuse; INSUFFICIENT stays for abstracts too vague to summarise. A reply that talks about its input or its limits ("The abstract is truncated before describing the results…") is treated as INSUFFICIENT on both the direct and failover paths (`groq_svc.leaks_pipeline`) and is never shown or cached. The paper page reads cached summaries only through the cache key (cut abstract, then the stored full abstract), no longer as "this paper's newest row", which would have kept serving v1 text.
**Supersedes:** v1 (three sentences "for capable readers who work in a different field"), whose output was barely simpler than the abstract.
**Rationale:** Measured on 25 papers across ML, vision, maths, physics, q-bio, astro and econ (full abstracts, qwen/qwen3.8-27b): v1 averaged 106 words at Flesch reading ease 14, copying 3.7 hard terms per summary; v2 averages 41 words at reading ease 69, 0.2 copied hard terms, 0 refusals. A hand check of 10 found 8 accurate, one loose (Ricci flow paper) and one with cause and effect reversed (random recurrent networks), against v1's 10 accurate. The guard exists because an audit found summaries ending "so the findings cannot be summarized".
**Action items:** Every cached v1 summary is retired by the key change: feed cards show the abstract until the paper page or `plain_prewarm` writes a v2 summary (the feed never calls the model per card). Watch prewarm's daily cap while the corpus refills.

**Tightened the same day (still v2, never deployed before):** a hand check of the first v2 prompt found a reversed cause and effect (random recurrent networks) and "computer brains". The prompt now pins every relationship as stated, names the real subject, falls back to "what they worked out" when a finding is too technical to simplify exactly, and carries one worked example (BERT). Six rounds on the same 25 papers: final 40.2 words on average, Flesch 59.5 (v1: 106 words, 13.6), 3 of 25 over 45 words, no reversed or invented findings in a full hand check (two loose). The prompt was cut to ~380 tokens, and `plain_prewarm` now waits 12 s between lines (`PLAIN_PREWARM_SPACING_S`; it was 2 s), because a line costs ~1k tokens against Groq's 8,000 tokens a minute, shared with searches.

### 2026-12-04 — Card figures survive deploys (private HF dataset)

**Decision:** Each thumbnail made is copied, in hourly batches, to a private Hugging Face dataset (`app/figure_store.py`, `FIG_STORE_REPO` + `FIG_STORE_TOKEN`; off when unset). A figure missing from `FIG_CACHE_DIR` is restored from the store before any arXiv request; only files the store is known to hold (listed once at start) are fetched, so a miss adds no request. The first two feed cards load their figures eagerly at high priority.
**Supersedes:** thumbnails living only in `/tmp/figcache`, wiped by every deploy.
**Rationale:** After a deploy a 10-card page waited ~14 s for its last figure, re-fetched from arXiv through the readers' pacer (one request per 2 s), while the rows pointing at the files had replicated. File size was not the bottleneck: cached figures already take ~1 s to first byte through the HF proxy.
**Action items:** owner creates the private dataset and a write token, and sets both as Space secrets; raises `FIGURE_PREWARM_DAILY` to 1,500 (arXiv's 15 s crawl delay allows ~2,880 papers a day).

### 2026-12-04 — The Library groups saves by interest and shows figures, status and search

**Decision:** /saved groups a reader's saved papers by their interest clusters (`user_clusters`, labelled with `label_clusters` like the feed; one list with no headers when there is only one group), most important first, newest save first inside each. Each card shows the saved figure, else a cover (field + the paper's own name), the cached plain summary (else the abstract's opening), "Saved N ago", and Not opened / Opened / Asked from the interactions log. Search, sort, quick filters (not opened, this week, asked, has a figure), the interest filter and a Cards/List switch run in the page; counts follow removals. `/saved.bib` exports arXiv-style BibTeX. The Library is not a ranked surface: its links carry no ranking fields, and Remove is an `unsave` (§3.6b).
**Supersedes:** a flat grid of abstract-only cards in save order.
**Rationale:** Research on bookmark and read-later use: most people never make folders (Abrams & Baecker 1997: 99% of users with under 35 bookmarks had none), re-finding is a major use (up to 40% of queries re-find; Teevan 2007), and a library that only stores gets abandoned. The clusters already exist, so readers get folders without filing.
**Action items:** "New papers like these" per interest is next; it is a ranked surface and needs query_id, propensity and policy_id.

### 2026-12-05 — Search spends a model call only on a person's search

**Decision:** `GET /search` checks `bots.is_bot` (CLAUDE.md §3.11). A crawler or script gets a search a person ran in the last few minutes, from memory, else the same page shell a browser gets first and an empty answer to the shell's fetch: no retrieval (no BGE-M3, no cross-encoder, no Groq rewrite), no cookie, no reader state, no `query_id`, no `search_log` row, no figure warm-up, no overview. `GET /api/search/summary` answers bots with nothing and writes a new overview only when its query and top ids match a search held in `search_cache` (`search.ran_here`), i.e. one this server just ran and showed; a saved overview is still served. `GET /api/onboarding/seed-search` answers bots with nothing.
**Supersedes:** the page-first shell as the only guard, which stopped crawlers that run no script and nothing else.
**Rationale:** An audit for the agent API found any client that sent `HX-Request` got a full search with two Groq calls, a reader cookie and a log row, and that the overview route spent a Groq completion on any query and ids it was sent, from a browser user agent too. `is_bot` reads only the user agent, so the overview's real guard is that it must describe a search that ran here; a person's page asks for it the moment the results load, inside the cache's 10 minutes.
**Action items:** none for readers. Still open, same class: `/api/space/search` while `SPACE_SERVICE_TOKEN` is unset, and `/api/papers/*/ask`, whose per-reader cap a script can sidestep with new cookies.

### 2026-12-05 — ResearchIT is a read-only research tool for AI agents (/v1, then /mcp)

**Decision:** An agent API (`app/agent_api.py`; JSON at `/v1`, MCP at `/mcp` in a later PR) offers six read-only tools: `search`, `fetch`, `similar_papers`, `topic_trends`, `hn_lasting`, `reading_list`. Free, no key, on unless `AGENT_API=off`. Owner-approved rule (5 Dec): **agents may run the local search models (BGE-M3, the cross-encoder) behind a gate that gives way to readers, but never cause a Groq call, never write reader tables, never get a cookie.** The gate allows one agent search at a time and none while a reader job is queued on the inference worker (`compute_pool.pending() > AGENT_MAX_PENDING`, default 0; waits up to 6 s, then answers "busy"). Agent searches run with the rewriter off and `kind="agent"`, so they are timed under `agent_search` and leave the cold-gap clock alone. They read the reader search cache (free, and those results had the rewrite) but never write to it; their own results live in a separate 10-minute cache. Budgets: per address 10 searches a minute and 500 a day, 120 other calls a minute; hosted brokers (Claude.ai's shared 160.79.104.0/21, `Claude-User`, ChatGPT) share one larger budget, 60 a minute and 5,000 a day; `/v1` and `/mcp` also have a 600-a-minute flood guard. Use is counted only in `ops_daily` (`agent:<surface>:<tool>:<outcome>`, `agent_client:<name>`), never query text or addresses. Result links carry no `qid`. Paper text is returned only in data fields with control, zero-width and bidi characters removed. No arXiv fallback or fetch scheduling for unknown ids.
**Supersedes:** AEO-PLAN Phase 5 waiting for the domain; the literal "bots never cause a model call" for this one surface (local inference only; Groq stays forbidden).
**Rationale:** Agents increasingly do literature search for people; the free, no-sign-up competitors are keyword-only or need an account. The binding limits are Groq tokens (so agents get none) and the single inference worker (so readers come first). Research notes: `reports/Agent tools step 1 build plan.md`.
**Action items:** MCP server (`mcp==2.3.0`, stateless JSON); `/llms.txt`, an "For agents" section on /about and /privacy; MCP Registry entry `io.github.siddhm11/researchit`. Measure safe agent searches a minute on the Space before raising the budgets. Later (owner OK'd a cheaper Groq model): keyed AI tools on a separate budget.

### 2026-12-07 — Reader-only work waits until the browser has run the page's script

**Decision:** A browser is *confirmed* once its page script has sent the reading beacon (`POST /api/v`), whose response sets the `rit_js` cookie (`app/visitor_check.py`). Until then a paper page still serves the same HTML (no cloaking) and still logs a ranked click (§3.11), but queues no arXiv fetch (full abstract, arXiv HTML) and writes no `view` row; the first beacon catches both up for that page (`paper.first_confirmed_view`, skipped when a click for the paper was logged in the last 10 minutes). A reader-day row is written only for a confirmed browser or the owner; an unconfirmed one's counts wait in memory `HOLD_S` (600 s) for a beacon, then are dropped and only tallied in `ops_daily` as `unconfirmed:{browsers,pages,opens,searches}`. `search_log.js` records whether the searcher was confirmed (NULL before this date); `/admin/searches` counts `js = 1` by default (`?all=1` shows every row), `/admin/readers` counts browsers that reported in (human or automated) from the first beacon day. `/admin/visibility` lists claimed browsers and networks (/24, /48) whose pages almost never send a beacon, tallied in memory only for 7 days and never stored. The nightly search check's 523 unmarked rows (19–24 Nov) are relabelled `owner = 1` at start, locally and in Turso.
**Supersedes:** counting a cookie as a reader (2026-11-30 added beacons for the people count only); paper pages queuing arXiv work for every non-bot visit.
**Rationale:** From 1 Dec a crawler sending an ordinary Chrome User-Agent and keeping cookies opened every paper once, about two a minute: 6 Dec, 655 "readers", 5,877 pages, 5,529 distinct papers, 51 browsers that ran JavaScript. Each view queued arXiv fetches and wrote history and reader rows; it also clicked the front page's example searches (LoRA ×27 in 8 minutes), so most of the 689 logged searches in 30 days were not people. Its pages carry no signal a user-agent rule can catch; running the page's script is the one thing it never does.
**Action items:** read `/admin/visibility` after a day of traffic; if one network sends most of the silent pages, rate-limit or block it. Cost: a person's first search in a new browser, made within the beacon's 1.5 s, counts as unconfirmed; browsers that block cookies in the Space's huggingface.co frame never confirm.

### 2026-12-13 — Search without a query is a place to start, and its suggested searches are kept ready

**Decision:** `/search` without a query is its own page (`app/search_start.py`, `search_start.html`): the box, eight fields with two searches each, the week's four most upvoted papers (with a link to the digest), and four reading lists. The week's papers are a ranked surface: `policy_id = search_start_v1`, exposures logged, the reader's saved and passed papers left out; crawlers get the same page with no cookie and no row. The sixteen suggested searches are run in the background about once a day, through the same `run_search()` as a reader's search, and held in `search_cache` for up to 26 h (`SEARCH_STARTERS_WARM`, default on). One runs at a time, only after 10 s without model work; a run that lost a retrieval arm is not held, and is tried again after 3 h. These runs are timed as `starter_search`, apart from readers' searches. The front page's four examples are now four of these. Results pages are unchanged, and there is no second search box in the top bar.
**Supersedes:** the empty results frame with four example links; "every search result lives at most 10 minutes" (2026-10-21), for these sixteen only. A reader's `query_id` is still reused for at most `SEARCH_CACHE_TTL_S`, so running a starter again hours later counts as a new search.
**Rationale:** The owner's "I don't know what to search": about two thirds of the page was blank, and three of the four examples opened on papers with 59, 45 and 18 citations. A search not in memory took 7.4–11.2 s on the live site (21 searches, median 9.3 s, 13 Dec), which a link the site itself suggests should not cost. Each starter was run on the live site and opens on papers about the thing named. Cost: 16 searches a day and at most 16 rewrites of Groq's 1,000 requests a day.
**Action items:** once people use it, read `search_log` for the starters' texts and drop the ones nobody runs. Suggestions while typing were prototyped and left for later.

### 2026-12-16 — The feed is one list of rows, and trending is three lines in it

**Decision:** Behind `FEED_LIST` (off, preview, on; needs `FEED_WIDE`), the feed is a single column in served order. Each row holds why it is there, the title, one sentence, authors and month, Abstract / Pass / Save, and the figure on the right when there is one. The sentence is the paper's own (`feed_rows.key_sentence`, no model): the one that says what the paper does. The reason names the reader's closest own paper in the same interest ("because you saved / asked about / opened ..."), only at cosine ≥ 0.55 (`_BECAUSE_MIN`), and never on an exploration pick. The trending shelf becomes three title lines, always after the fourth row, logged as `trending_lines_v1`. A first visit can pick fields on the feed itself (`POST /api/feed/areas`). `layout` gains the value `rows`.
**Supersedes:** for this layout only, the two-column grid (2026-10-19) and the shelf's six cards and its place above the first card for readers with under 5 saves (2026-10-23, 2026-10-25). With the switch off nothing changes.
**Rationale:** On a 1440×900 screen the two columns showed 2 whole papers and the list shows 4, for the same 12-save reader; the first paper moved from 125 px to 77 px, and on a first visit from 1,241 px to 221 px. Against Hugging Face's one-line summaries of 345 held-back papers, the chosen sentence scores 33.1 ROUGE-1 F1; the abstract's first sentence 20.5, the best possible single sentence 41.0. A live test in a news app found that showing reasons did not change how often people opened articles (ter Hoeve et al. 2017), so the reason is one small line. No test on this site's readers has been run: traffic is too low to measure a difference.
**Action items:** owner looks at it in `preview`, then turns it on. Retrieval, quota, MMR and the served order are untouched.

### 2026-12-16 (later) — Rows state the finding, figures can be read, and trending keeps its cards

**Decision:** In the list feed every row reads down one left edge in one order: interest and reason, title, month / code / up to three authors, one full sentence, Save / Pass / Abstract. The sentence is never clamped. The figure sits in a fixed 23rem column beside it (16rem on a tablet, full width under the sentence on a phone), in a frame of the figure's own shape, at most 15rem tall; its white paper is blended into the plate. The reason may take two lines. Each paper is its own card of one width, 1.75rem apart (1.1rem on a phone), not a row in one joined sheet; the owner asked for the gap on 16 December after seeing the joined version. The trending block has no box of its own. The sentence is a stored one-sentence takeaway (`app/takeaways.py`) when there is one, labelled "AI summary"; else the paper's own key sentence, without "We introduce NAME," when the title already has the name; else "In plain terms". Takeaways are written only in the background (`plain_prewarm`), for the next 20 papers of a pool a reader's feed just ranked and for each area's starter page, under the existing `PLAIN_PREWARM_DAILY = 150` that they now share with "In plain terms". They are stored in `paper_explanations` under `t1:<arxiv id>`; code that reads that table by paper must skip keys holding a colon. A reply with a number the abstract lacks, an opening such as "We" or "Researchers", or two sentences is dropped. Trending is the picture cards again, one row of three after the fourth paper (a sideways row on phones), in the feed's type and without the lab, topic line and Hugging Face summary, which stay on `/trending`, logged as `trending_shelf_v1`.
**Supersedes:** in the entry above, the model-free sentence, the two-line clamp, the small figure and the three trending lines. `trending_lines_v1` exists only in logs from 16 December 2026 until this ships.
**Rationale:** The owner preferred the trending cards, and asked for alphaXiv's clarity. On alphaXiv (16 Dec) every one of 50 popular papers carried a takeaway of about 21 words, never opening with "We" or the paper's name; our rows cut many sentences off, and many opened "We introduce". 49 takeaways for 47 real papers were read against their abstracts by the builder: with the first prompt 1 of 27 dropped a condition and 1 missed the main finding; with the final prompt none of the 19 shown for 20 new papers was wrong in substance (one was dropped for rounding a number), though one credits a speed-up to part of the method, and both earlier faults were gone. A first build held 3 whole papers on a 1440×900 screen (the first list held 4); the owner found that crowded. Five layouts of the same papers were then ranked blind by three AI judges (reader, designer, usability): small figure right 7.9, larger figure right 7.0, figure under the sentence in one sheet 6.6, the same in separate narrow cards (closest to alphaXiv) 5.6, figure left 5.2; all faulted the winner's unreadable figures. This version, between the first two with more air, was ranked first of three by two fresh blind judges (7.5 and 7.5, against 6.5 and 7.0 for the small figure and 5.5 twice for the figure underneath), before the last fixes they asked for. It shows about 2 illustrated papers and the start of a third. AI judges of screenshots are not readers. The literature search found no study that settles papers per screen for a paper feed.
**Action items:** watch Groq's daily tokens on `/admin/ai` ("Takeaway") for a week. No reader test has been run.

### 2026-12-17 — In the list feed, pictures share two edges and the reason is one line

**Decision:** The reason line runs across the whole card, above the title and the figure, on one line (two on a phone). Every figure frame is as wide as its column, starts level with the title, and takes its height from the figure's shape, between 7.5rem and 13.5rem (13rem on a phone). Below 900px "Edit interests" and "Recent papers" sit on the title's line; the date is left out on phones.
**Supersedes:** in the 2026-12-16 (later) entry, the frame of the figure's own shape and the reason's two lines on wide screens.
**Rationale:** The owner asked for the feed to be as easy to use as possible. Frames of different widths left a ragged right edge down the page, and the two-line reason pushed the title down. With this, the first paper of the 12-save test reader fits whole on a 390×844 phone screen, buttons included. No reader test has been run.
**Action items:** none.

### 2026-12-30 — A paper page never waits on the vector store

**Decision:** "What sits near this" is its own fragment (`GET /api/papers/<id>/near`), loaded by the page's script after it paints. `GET /p/<id>` makes no Qdrant call. At most two of these lookups run at once (`paper._NEAR_AT_ONCE`), so they can hold no more than six of the io pool's twelve workers. A declared bot gets an empty fragment. The page's HTML is the same for everyone (no cloaking).
**Supersedes:** the related papers rendered inside the page. Their links are therefore no longer in the HTML a crawler reads, and robots.txt keeps crawlers off `/api/`; papers are found through the sitemap, topic pages, reading lists and Lasting.
**Rationale:** Each page ran two fan-outs over three shards, for crawlers as for people. On 27–28 Dec crawlers opened about 430,000 paper pages a day; on 29 Dec the lookup took p50 13.3 s, a shard that answers in milliseconds was waited on for 7 s, and the reader search median had gone from 3.8 s (21 Dec) to 7.9 s because it shares the pool. A cache would not help: crawlers open each paper about once.
**Action items:** after deploying, compare `search.retrieval_time_ms`, `paper_page.total_ms` and `paper_near.total_ms` on `/healthz/runtime` with the numbers above. The cross-encoder (about 2 s a search) is then the largest part of a search.

### 2026-12-30 (later) — The AI allowance is for people, and running out of it is not an outage

**Decision:** (1) `/explain` and `/briefing` start a model call only for a browser whose script has reported in (`visitor_check.confirmed`) or the owner. Anyone else gets the stored text, or a slot that asks once more when the beacon has been answered (`static/app.js`), so a person's first paper still gets its summary, about 1.5 s later. The page is the same for everyone. (2) The nightly search check runs without the rewrite and the named-paper lookup, and its results are not cached. (3) `plain_prewarm` pauses while under half of the next model's daily requests are left (`groq_svc.room_for_background`). (4) `/healthz/deep`: `overall` no longer counts the `llm` block, and an allowance that is used up reads `status: ok, rate_limited: true`. A chain Groq no longer serves is still `status: error`, and the keepalive workflow still fails on that and on a retired primary.
**Supersedes:** the `llm` block marking the deployment degraded (2026-10-04).
**Rationale:** Groq's free tier now gives about 100 requests a day per model. Crawlers posing as browsers fetched these fragments day and night (1,452 briefing papers in the history, 5 of them opened again), and on 28 Dec 100 of the check's 105 rewrites found no model available. The uptime monitor reads `overall` and mailed "down" each time the allowance ran out while every page worked.
**Action items:** the check now measures search without the LLM, which is what it was mostly measuring already; the rewrite's effect needs its own replay (`scripts/embedding_eval`). Watch "held" on `/admin/ai`.

### 2027-01-02 — Every bot is counted under the name it gives

**Decision:** An unlisted bot is counted as `bot:other:<its own name>:<page>` instead of `bot:other:other`, at most 60 names per restart (`bots.own_name`). `meta-webindexer` and `Amzn-SearchBot` are listed as search crawlers, `meta-externalfetcher` and `Amzn-User` as assistants. Counting only: no one is blocked and every page stays the same for everyone. A name is what the bot claims, not proof.
**Supersedes:** nothing.
**Rationale:** From 9 Dec to 1 Jan, 3.09 million paper pages were filed as "other". A 42-minute log sample had 9,897 opens of 9,833 different papers spread over every year, which is one or more crawlers copying the library, and nothing recorded which.
**Action items:** a day after deploying, read the names on `/admin/visibility`, then let the owner decide per bot (robots.txt first).
