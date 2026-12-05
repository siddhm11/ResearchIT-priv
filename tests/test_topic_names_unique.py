"""Two trend topics the namer gives one name (6 Dec: two "World Models") are
told apart by their own next phrase; the bigger keeps the bare name."""
from app import trending_topics as tt


def test_a_repeated_topic_name_takes_its_own_next_phrase():
    topics = [{"id": 1, "name": "World Models", "papers": 40, "also": ["robot planning"]},
              {"id": 2, "name": "World Models", "papers": 25, "also": ["world", "video generation"]},
              {"id": 3, "name": "World Models", "papers": 10, "also": []},
              {"id": 4, "name": None, "papers": 5, "also": ["x"]}]
    tt.disambiguate(topics)
    tt.assign_slugs(topics)
    assert [t["name"] for t in topics] == ["World Models", "World Models (video generation)",
                                           "World Models", None]
    assert len({t["slug"] for t in topics if t["name"]}) == 3
