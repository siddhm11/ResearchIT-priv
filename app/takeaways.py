"""
A paper in one sentence: what it found or built, for a reader who knows the
field loosely. The list feed's line when one is stored (app/feed_rows.py).

    "Rewriting training tasks to match the agent's ability keeps it improving
     after fixed tasks stop helping."

Why not the two texts we already had: the abstract's own key sentence usually
opens "We introduce X", which repeats the title, and "In plain terms" is
written for a 12-year-old and opens "Researchers built". Of alphaXiv's 50 most
popular papers on 16 Dec 2026, none of the takeaways opened either way.

Written only by the background warm-up (app/plain_prewarm.py), inside its daily
cap; a page only ever reads what is stored, so no reader waits and no crawler
causes a model call (CLAUDE.md §3.11). Stored in paper_explanations, which
replicates, under "t1:<arxiv id>". The "In plain terms" keys there are hex
digests, so a colon tells the two apart: code that reads that table by paper
must leave these out (SQL: instr(cache_key, ':') = 0).

A sentence that breaks a rule a program can check (a number the abstract does
not hold, an opening that says nothing, two sentences) is thrown away, and the
row shows the paper's own sentence instead.
"""
from __future__ import annotations

import re

from app import db, groq_svc

VERSION = "t1"
MIN_WORDS, MAX_WORDS = 7, 34

SYSTEM = """You write the one-sentence takeaway shown under a paper's title in a feed \
for researchers. Reply with that sentence only: 15 to 26 words, plain text.

- Say the finding or the idea itself, as a fact about the world, not about the paper. \
If it is a tool, dataset, survey or course, say what it lets people do or what it covers.
- Never open with "We", "Researchers", "The authors", "This paper/work/study", or the \
name of the paper's own method. The title is right above: do not repeat it.
- Use ONLY what the title and abstract state. Keep their certainty: "may", "suggests" and \
"in simulations" stay, and so does any condition a result depends on ("for this measure", \
"on one class of networks"). If it will not fit, say less, not more broadly. Never add a \
benefit, cause or number. Include a number only if it is the point.
- For a benchmark or test, say what it showed about the models, not what it contains.
- Everyday words where they are exact; keep a technical term when a simpler one would \
change the meaning. Spell out an uncommon acronym. No LaTeX, no hype ("novel", "significant", \
"state-of-the-art").
- If the abstract does not say enough to do this, reply exactly: INSUFFICIENT

EXAMPLES
Adapting training tasks to what an agent can already do keeps reinforcement learning \
improving after fixed tasks stop giving useful feedback.
A bounded operator on a Hilbert space can lack every nontrivial closed invariant subspace.
Surface-code memories keep working when some qubits are broken, if the code is reshaped around them."""

_EMPTY_OPENING = re.compile(
    r"^(?:we|our|i|researchers?|scientists?|(?:the )?authors?|here|"
    r"(?:this|the|these) (?:paper|work|study|survey|article|review|report|research|authors?|results?|findings?|"
    r"abstract|notes?|thesis|book)s?)\b", re.I)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def cache_key(arxiv_id: str) -> str:
    return f"{VERSION}:{arxiv_id}"


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(text)}


def clean(text: str | None, title: str, abstract: str) -> str | None:
    """The sentence as it may be shown, or None when it breaks a checkable rule."""
    line = " ".join((text or "").split()).strip("\"“”' ")
    if not line or line.upper().startswith("INSUFFICIENT") or groq_svc.leaks_pipeline(line):
        return None
    if re.search(r"[.!?]\s+[A-Z]", re.sub(r"\b(?:e\.g|i\.e|vs|et al)\.", "", line)):
        return None                                        # two sentences
    if not MIN_WORDS <= len(line.split()) <= MAX_WORDS or _EMPTY_OPENING.match(line):
        return None
    if "$" in line or "\\" in line or "**" in line:
        return None
    if _numbers(line) - _numbers(f"{title} {abstract}"):
        return None                                        # a number the paper did not give
    return line if line[-1] in ".!?" else line + "."


def _run(client, prompt: str):
    return groq_svc._complete(client, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                              temperature=0.2, max_tokens=90, timeout=8.0)


async def write(arxiv_id: str, title: str, abstract: str) -> tuple[str | None, str | None]:
    """(sentence, model). The sentence is None when the model declined or broke
    a rule; the model is None when no call got through."""
    client = groq_svc._get_client()
    if client is None:
        return None, None
    prompt = f"<title>{title.strip()}</title>\n<abstract>{abstract.strip()}</abstract>"
    try:
        result = await groq_svc._run_logged("takeaway", _run, client, prompt,
                                            chars_in=len(SYSTEM) + len(prompt), subject=arxiv_id)
    except Exception as e:
        print(f"[takeaways] {arxiv_id}: {type(e).__name__}")
        return None, None
    line = None if result.truncated else clean(result.text, title, abstract)
    groq_svc._count("takeaway", "written" if line else "declined")
    return line, result.model


# Papers whose sentence was declined or broke a rule: not asked again until a restart.
_declined: set[str] = set()


async def wanted(arxiv_id: str) -> bool:
    return arxiv_id not in _declined and await db.get_explanation(cache_key(arxiv_id)) is None


async def write_and_store(arxiv_id: str, title: str, abstract: str) -> str:
    """"written", "declined" (a call was made, nothing usable) or "failed" (no call got through)."""
    line, model = await write(arxiv_id, title, abstract)
    if model is None:
        return "failed"
    if line is None:
        _declined.add(arxiv_id)
        return "declined"
    await db.save_explanation(cache_key(arxiv_id), arxiv_id, line, model)
    return "written"
