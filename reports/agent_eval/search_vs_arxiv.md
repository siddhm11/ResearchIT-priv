# ResearchIT agent search vs the arXiv search most AI agents use

*Run 5 to 6 December 2026. 300 questions with a known right answer, sent to both systems.*

## The short answer

**ResearchIT found the right paper more often: it put it first for 36% of questions against arXiv's 25%, and in the top 10 for 54% against 45%. ResearchIT did better on 85 questions and arXiv on 28. ResearchIT is slower, though: a median of 4.2 seconds per search against 0.65 seconds.** The lead holds on the harder, real-world questions too, but it is smaller there. And for 4 questions in 10, neither system finds the paper in its top 10.

## What was compared

* **ResearchIT:** the agent API, `GET /v1/search?q=…&limit=10`, on the live Space. This path never calls the LLM query rewriter.
* **arXiv:** the free arXiv API, called exactly as the popular `arxiv-mcp-server` calls it (version 0.8.2, the latest on PyPI, which matches GitHub `main` at commit `aeb82ec`; I checked that the two `search.py` files are byte-identical). Its default page is 5 results. Both systems were asked for 10 here.

How arxiv-mcp-server turns a question into an arXiv request (from `src/arxiv_mcp_server/tools/search.py`):

1. `_optimize_query` does nothing to the text. It only logs a warning when the query has more than 10 words.
2. `_scope_user_query` wraps the text as `(ti:(QUERY) OR abs:(QUERY))`, so the words are matched against titles and abstracts but not author names. A query that already contains a field prefix (`ti:`, `au:`, `abs:`, `cat:`, `co:`, `jr:`, `rn:`, `all:`) is sent as `(QUERY)`. None of the 300 queries had one.
3. That string is percent-encoded with `quote(…, safe="")` and sent as a plain GET to `https://export.arxiv.org/api/query?search_query=…&start=0&max_results=N&sortBy=relevance&sortOrder=descending`.
4. The server no longer uses the `arxiv` Python package for search, although it still lists it as a dependency. It switched to raw HTTP because the package encodes `+` in date filters in a way that breaks them. With no date filter, the package would produce the same request (`https://export.arxiv.org/api/query?` + `urlencode(...)` of the same parameters).

arXiv treats the words inside `ti:( … )` as OR, not AND. A typical question therefore "matches" about 2 million papers (median `totalResults` was 2,048,184), and arXiv sorts them by how many of the words they contain. There is no understanding of meaning.

## The queries

300 questions drawn at random with a fixed seed (7). The draw was stratified so each kind of question appears in proportion to the full set. The question ids are in `sample_qids.json`.

* **170 LitSearch questions.** These are real literature-search questions, such as "Which paper first applied chain-of-thought to summarization?". The right answer is the paper the question was written about.
* **130 synthetic questions.** An LLM read one paper's abstract and wrote either a short keyword query (65) or a plain question (65) that should find it. 66 of these papers were picked at random from the whole corpus (physics, maths and so on), and 64 from AI/ML.

## Results

"Top-1" means the right paper came first. "Top-10" means it was anywhere in the first 10. MRR@10 is one number for both: 1.0 if the paper is always first, 0.5 if it is always second, 0 if it is never in the top 10. Times are measured from this laptop and include the network.

| Questions | Count | Top-1 (ResearchIT / arXiv) | Top-10 (ResearchIT / arXiv) | MRR@10 (ResearchIT / arXiv) | Median time, s (ResearchIT / arXiv) | 90th-percentile time, s (ResearchIT / arXiv) |
|---|---|---|---|---|---|---|
| **All** | 300 | **36% / 25%** | **54% / 45%** | **0.429 / 0.310** | 4.19 / 0.65 | 5.16 / 1.15 |
| LitSearch (real questions) | 170 | 25% / 18% | 39% / 32% | 0.297 / 0.217 | 3.93 / 0.71 | 4.68 / 1.26 |
| Synthetic | 130 | 51% / 35% | 75% / 62% | 0.601 / 0.431 | 4.58 / 0.59 | 5.30 / 0.96 |

How sure we can be (paired bootstrap, 95% range):

* Overall, ResearchIT's MRR@10 lead is +0.12 (+0.08 to +0.16), its top-10 lead +10 points (+5 to +15), and its top-1 lead +11 points (+6 to +16).
* On LitSearch alone, the MRR@10 lead is +0.08 (+0.03 to +0.13) and the top-10 lead +7 points (+1 to +14).
* Of the 113 questions where the two systems differ, ResearchIT ranks the right paper higher on 85 and arXiv on 28. A sign test gives p < 0.000001.
* At arxiv-mcp-server's default page size of 5, the top-5 hit rate is 51% for ResearchIT and 38% for arXiv.

### Breakdown by question type

| Set | Count | Top-1 (ResearchIT / arXiv) | Top-10 (ResearchIT / arXiv) | MRR@10 (ResearchIT / arXiv) | Median time, s (ResearchIT / arXiv) |
|---|---|---|---|---|---|
| LitSearch, inline ACL | 22 | 27% / 27% | 45% / 41% | 0.348 / 0.324 | 3.77 / 0.85 |
| LitSearch, inline non-ACL | 72 | 15% / 6% | 33% / 26% | 0.213 / 0.111 | 3.92 / 0.75 |
| LitSearch, manual ACL | 44 | 34% / 25% | 45% / 34% | 0.373 / 0.276 | 3.81 / 0.65 |
| LitSearch, manual ICLR | 32 | 31% / 28% | 38% / 34% | 0.344 / 0.301 | 4.02 / 0.66 |
| Synthetic keyword | 65 | 37% / 25% | 74% / 54% | 0.502 / 0.343 | 4.70 / 0.49 |
| Synthetic question | 65 | 65% / 45% | 75% / 69% | 0.700 / 0.520 | 4.48 / 0.62 |
| Synthetic, random corpus paper | 66 | 62% / 41% | 76% / 70% | 0.669 / 0.498 | 4.65 / 0.60 |
| Synthetic, AI/ML recent | 42 | 45% / 33% | 74% / 55% | 0.561 / 0.396 | 4.43 / 0.54 |
| Synthetic, AI/ML established | 22 | 27% / 18% | 73% / 50% | 0.475 / 0.299 | 4.38 / 0.60 |

The small sets (22 to 44 questions) are noisy: a 5-point difference there is one or two questions.

The **synthetic keyword** row is the closest to how an agent uses arxiv-mcp-server, whose tool description says to send short phrases. On those queries ResearchIT's top-10 hit rate is 74% against arXiv's 54%, a lead of +20 points (95% range +8 to +32).

### Papers ResearchIT doesn't have

I checked `GET /v1/papers/<id>` for the right answer of every question ResearchIT missed: 128 papers. **All 128 are in ResearchIT's index; none returned 404.** So the "excluding papers not in the index" figures are the same as the figures above. Every ResearchIT miss is a ranking miss, not a coverage gap. One limit on this check: `/v1/papers` reads the metadata store, so it would not catch a paper that has metadata but no vector in Qdrant.

## Caveats

1. **ResearchIT has a home advantage.** All 847 of these questions were used to tune ResearchIT's search. The cross-encoder model was chosen on them (doc 06, 14 to 15 Oct: +0.040 MRR@10 over the old model). The title/citation boost scale of ×0.3 was also set on them (doc 06, 13 Nov: +0.028 MRR@10). Together, those choices gained about 0.07 MRR@10 on this same set. Both were picks among two or three options, and their gains had confidence ranges well above zero, so most of that gain should be real rather than fitted to these questions. Still, as an upper bound: if all of it were home advantage, ResearchIT's overall lead of +0.12 would shrink to about +0.05. On LitSearch alone, the lead of +0.08 could be mostly erased in that worst case. A fresh, unseen question set is the only way to settle this.
2. **Synthetic questions favour any system that reads abstracts.** An LLM wrote them while looking at the answer's abstract, so they reuse its words. That is why both systems score much higher on synthetic questions than on LitSearch. ResearchIT's lead is also bigger there (+0.17 MRR@10 against +0.08 on LitSearch). "Random corpus" papers (any field) are not harder for ResearchIT than AI/ML ones: 0.669 against 0.475 to 0.561. So the tuning, which was mostly on AI/ML text, does not seem to have narrowed what ResearchIT is good at. **LitSearch is the fairer test, and there ResearchIT's lead is modest: +7 points top-10, +0.08 MRR@10.**
3. **arXiv's API is keyword search with no semantic ranking.** It ORs every word and ranks by word overlap. A long question full of words like "paper", "which" and "first" hurts it. A skilled agent could do better with quoted phrases, `AND` and field prefixes, which the tool description encourages. I sent the questions as they were written, with the server's own preprocessing and nothing more.
4. **ResearchIT's agent path skips the LLM query rewriter**, which the website's search uses. Doc 06 (8 Nov) measured the rewriter on this kind of question as making almost no difference (MRR@10 0.289 against 0.286), so I don't expect it to change the picture.
5. **Speed.** ResearchIT is about 6× slower per search (4.2 s against 0.65 s median). Most of that is the cross-encoder running on a 2-CPU Space. arxiv-mcp-server enforces 3 seconds between arXiv calls, so an agent that runs several searches in a row waits about 3 s for each arXiv search anyway. The ResearchIT run came straight after a load test. Its times were steady (2.9 to 6.4 s), so the server was warm.
6. **One question was refused by ResearchIT.** `ls023` (the BERT question) is 327 characters, and the agent API accepts at most 300. It returned HTTP 422 `bad_input`, so I scored it as a miss. arXiv had the answer at rank 2. A real agent would probably shorten the question and retry.
7. **One question broke arXiv.** `ls465` contains parentheses ("… (Transformers and RNNs)?"). Inside arxiv-mcp-server's `ti:( … )` wrapper they cause an HTTP 500 every time; without the brackets the query works. I scored it as a miss. Without the brackets the right paper is not in arXiv's top 10 either, so this changes nothing.
8. **Sample size.** 300 questions are enough for the overall verdict. They are not enough for small differences inside the 22- to 44-question subsets.

## Examples

### Five where ResearchIT won (the right paper first on ResearchIT, not in arXiv's top 10)

| Question | ResearchIT #1 (correct) | arXiv #1 |
|---|---|---|
| "Which paper is the first to comprehensively review the progress of deep learning in mathematical reasoning?" | 2212.10535 *A Survey of Deep Learning for Mathematical Reasoning* | 2010.06187 *Deep Reinforcement Learning and Transportation Research: A Comprehensive Review* |
| "Which paper first used language models to emulate tool executions for studying the risks of language model agents?" | 2309.15817 *Identifying the Risks of LM Agents with an LM-Emulated Sandbox* | 2305.13068 *Making Language Models Better Tool Learners with Execution Feedback* |
| "I'm using Local SGD with a decaying learning rate … Which paper offers guidance on setting the synchronization period …?" | 2310.14423 *A Quadratic Synchronization Rule for Distributed Deep Learning* | 1906.02367 *Qsparse-local-SGD: Distributed SGD with Quantization, Sparsification, and Local Computations* |
| "charge order Fermi reconstruction cuprates" (physics, keyword) | 1408.6592 *Reconstructed Fermi surface and quantum oscillation of doped resonating valence bond state with incommensurate charge order in underdoped cuprates* | 1102.0984 *Fermi-surface reconstruction by stripe order in cuprate superconductors* |
| "What methods help reinforcement learning agents explore efficiently when rewards are rare in continuous environments?" | 2012.13658 *Locally Persistent Exploration in Continuous Control Tasks with Sparse Rewards* | 2302.10825 *Curiosity-driven Exploration in Sparse-reward Multi-agent Reinforcement Learning* |

The pattern: ResearchIT understands paraphrase ("rewards are rare" means "sparse rewards"; "emulate tool executions" means "LM-emulated sandbox"). arXiv rewards papers that repeat the question's words ("comprehensive review").

### Five where arXiv won

| Question | ResearchIT #1 | arXiv #1 |
|---|---|---|
| "Which vision-language model paper in 2023 developed techniques that reduce input tokens to improve model inference speed?" | 2411.03312 *Inference Optimal VLMs Need Fewer Visual Tokens and More Parameters* (2024, so the "2023" was ignored; the right paper is not in the top 10) | 2305.17530 *PuMer: Pruning and Merging Tokens for Efficient Vision Language Models* (correct) |
| "Which paper contains quantitative results demonstrating taking VQ tokens as inputs is inferior to pixel images for dense recognition tasks?" | 2508.03338 *CIVQLLIE: Causal Intervention with Vector Quantization for Low-Light Image Enhancement* (right paper not in top 10) | 2306.05423 *ADDP: Learning General Representations for Image Recognition and Generation with Alternating Denoising Diffusion Process* (correct) |
| "In video diffusion models, is there any paper that tried decomposing video instruction into sub instructions of different time?" | 2312.12490 *InstructVideo: Instructing Video Diffusion Models with Human Feedback* (right paper not in top 10) | 2303.14897 *Seer: Language Instructed Video Prediction with Latent Diffusion Models* (correct) |
| "Could you direct me to research that evaluates few-shot slot tagging model performance by averaging micro-F1 scores across different test episodes?" | 2006.05702 *Few-shot Slot Tagging with Collapsed Dependency Transfer and Label-enhanced Task-adaptive Projection Network* (right paper not in top 10) | 2204.00885 *Inverse is Better! Fast and Accurate Prompt for Few-shot Slot Tagging* (correct) |
| "I am exploring state-of-the-art techniques in language representation models …" (327 characters; the answer is BERT) | nothing: refused for length (HTTP 422) | 2112.07074 *Towards a Unified Foundation Model: Jointly Pre-Training Transformers on Unpaired Images and Text* (BERT, 1810.04805, at rank 2) |

The pattern: arXiv wins when the answer's abstract has unusual exact words from the question ("VQ tokens", "micro-F1", "sub instructions"). These are the details that ResearchIT's dense search can smooth over. ResearchIT also does not read years like "2023" in the question.

## Files

* Script (resumable; skips questions already answered): `scripts/agent_eval/search_vs_arxiv.py` (`sample`, `arxiv`, `researchit`, `presence`, `report`, `examples`)
* Sample: `reports/agent_eval/sample_qids.json`
* Raw answers: `reports/agent_eval/arxiv.jsonl`, `reports/agent_eval/researchit.jsonl`, `reports/agent_eval/researchit_presence.jsonl`
* Numbers: `reports/agent_eval/metrics.json`; run logs `arxiv_run.log`, `researchit_run.log`
