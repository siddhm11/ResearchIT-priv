"""Trend topic names read as research topics (app/trending_topics.name_topic):
a noun phrase, never a bare verb or adjective. Seen live on 6 Dec: "Embodied",
"Looped", "Rewards" and "Evaluate"."""
from collections import Counter

import pytest

from app import trending_topics as tt


def topic(counts: dict[str, int], outside: dict[str, int] | None = None, size: int = 100):
    """A topic of `size` papers where the first counts[p] carry phrase p (so
    shorter counts nest inside longer ones), and 900 papers outside it, the first
    outside[p] of which carry p. Returns (members, df, n_all)."""
    members = [{p for p, c in counts.items() if i < c} for i in range(size)]
    rest = [{p for p, c in (outside or {}).items() if i < c} | {"other"} for i in range(900)]
    df = Counter(g for m in members + rest for g in m)
    return members, df, size + 900


def test_an_adjective_takes_the_longer_phrase_it_starts():
    members, df, n = topic({"embodied": 47, "robot": 45, "embodied agent": 14, "embodied task": 6})
    name, cov, also = tt.name_topic(members, df, n)
    assert name == "embodied agent" and cov == pytest.approx(0.14)
    assert "embodied" not in also
    titles = ["Cognitive Embodied Agents", "Embodied Agents in the wild", "An embodied agent"]
    assert tt.display_name(name, titles) == "Embodied Agents"


def test_looped_becomes_looped_transformers_not_a_fragment():
    members, df, n = topic({"looped": 47, "looped transformer": 24, "looped language model": 15,
                            "looped language": 15})
    name, _cov, also = tt.name_topic(members, df, n)
    assert name == "looped transformer"
    assert "looped language" not in also, "a fragment of a longer phrase is never shown"


def test_a_verb_gives_way_to_its_noun():
    members, df, n = topic({"evaluate": 38, "revealing": 27, "evaluating": 22})
    name, cov, also = tt.name_topic(members, df, n)
    assert name == "evaluation" and cov == pytest.approx(0.38)
    assert also == [], "verbs and -ing words are never offered as other names"
    assert tt.display_name(name, ["Evaluations of agents", "Evaluation at scale", "evaluation"]) == "Evaluation"


def test_a_verb_with_no_noun_falls_back_to_the_best_longer_phrase():
    members, df, n = topic({"reveal": 40, "improves agent": 20, "coding agent": 16})
    assert tt.name_topic(members, df, n)[0] == "coding agent"


def test_nothing_that_reads_as_a_name_leaves_the_topic_unnamed():
    members, df, n = topic({"revealing": 40, "interactive": 35})
    assert tt.name_topic(members, df, n)[0] is None


def test_a_nearly_as_distinctive_longer_phrase_beats_a_single_word():
    # "reward" is the more distinctive, "reinforcement learning" nearly so and more common.
    members, df, n = topic({"reinforcement learning": 68, "reward": 57, "grpo": 25},
                           outside={"reinforcement learning": 40})
    name, _cov, also = tt.name_topic(members, df, n)
    assert name == "reinforcement learning"
    assert "reward" in also


def test_good_names_stay_as_they_were():
    members, df, n = topic({"vision-language-action": 85, "vision-language-action model": 67, "vla": 42})
    name, _cov, _also = tt.name_topic(members, df, n)
    assert name == "vision-language-action model"
    titles = ["PDRVLA: A Vision-Language-Action Model", "Pre-training for Vision-Language-Action Models",
              "Vision-Language-Action Models at 32 Hz"]
    assert tt.display_name(name, titles) == "Vision-Language-Action Models"

    members, df, n = topic({"world": 71, "world model": 47, "video generation": 28})
    assert tt.name_topic(members, df, n)[0] == "world model"
    members, df, n = topic({"speech": 39, "audio": 29})
    assert tt.name_topic(members, df, n)[0] == "speech"
    members, df, n = topic({"on-policy": 76, "distillation": 76, "on-policy distillation": 54})
    assert tt.name_topic(members, df, n)[0] == "on-policy distillation"


def test_two_world_topics_get_two_names():
    # The robot-action one is named by its own longer phrase, not "World Models (action)".
    members, df, n = topic({"world": 77, "action": 61, "world action": 27, "world action model": 26,
                            "world model": 39},
                           outside={"world model": 60, "world": 60})
    assert tt.name_topic(members, df, n)[0] == "world action model"


@pytest.mark.parametrize("phrase, ok", [
    ("evaluate", False), ("embodied", False), ("looped", False), ("interactive", False),
    ("on-policy", False), ("long-context", False), ("dexterou", False), ("recursively", False),
    ("speech", True), ("attention", True), ("planning", True), ("anomaly", True), ("speed", True),
    ("motion planning", True), ("reinforcement learning", True), ("world model", True),
    ("improves diffusion", False), ("evaluates llm agent", False), ("learning with verifiable", False),
    ("benchmark for evaluating", False), ("looped transformer", True),
])
def test_what_reads_as_a_name(phrase, ok):
    assert tt._reads_as_name(phrase) is ok
