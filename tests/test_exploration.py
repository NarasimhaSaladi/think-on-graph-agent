import re
from pathlib import Path as FilePath

import pytest

from tog.models.entity import Entity
from tog.models.path import Path, TopNPaths
from tog.models.relation import Relation
from tog.pipeline.exploration_loop import ExplorationLoop
from tog.pipeline.relation_explorer import Neo4jRelationExplorer
from tog.tog import ToG

QUESTION = "Who founded the company that acquired GitHub?"
NAMES = {
    "gh": "GitHub",
    "ms": "Microsoft",
    "bg": "Bill Gates",
    "rb": "Ruby",
    "sf": "San Francisco",
}
EDGES = [
    ("r1", "ms", "ACQUIRED", "gh"),
    ("r2", "ms", "FOUNDED_BY", "bg"),
    ("r3", "gh", "WRITTEN_IN", "rb"),
    ("r4", "gh", "LOCATED_IN", "sf"),
]
SCORES = {"ACQUIRED": 0.9, "FOUNDED_BY": 1.0, "WRITTEN_IN": 0.1, "LOCATED_IN": 0.2}


class FakeGraph:
    """Answers the explorers' three Cypher queries from EDGES."""

    def query(self, cypher, entity_id, visited_entities, relation_ids=None):
        rows = []
        for rid, src, kind, dst in EDGES:
            if relation_ids is not None:
                wanted = rid in relation_ids and entity_id in (src, dst)
            elif "true as is_incoming" in cypher:
                wanted = dst == entity_id
            else:
                wanted = src == entity_id
            neighbour = src if dst == entity_id else dst
            if wanted and neighbour not in visited_entities:
                rows.append({
                    "source_id": src, "source_name": NAMES[src], "source_type": "Node",
                    "target_id": dst, "target_name": NAMES[dst], "target_type": "Node",
                    "relation_id": rid, "relation_type": kind, "metadata": {},
                    "is_incoming": dst == entity_id,
                })
        return rows


class FakeLLM:
    model_name = "fake"

    def __init__(self, verdicts=("INSUFFICIENT: keep going",)):
        self.verdicts = list(verdicts)
        self.prompts = []

    def generate(self, messages, **kwargs):
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        if "Relations:" in prompt or "KNOWLEDGE GRAPH TRIPLES" in prompt:
            lines = re.findall(r"^\s*(\d+)\. (.+)$", prompt, re.M)
            scores = {n: s for n, text in lines for kind, s in SCORES.items() if kind in text}
            return str(scores).replace("'", '"')
        if "INSUFFICIENT" in prompt:
            return self.verdicts.pop(0) if len(self.verdicts) > 1 else self.verdicts[0]
        return "Bill Gates"


def github():
    return Entity(id="gh", name="GitHub", type="Node")


def run(llm, **kwargs):
    agent = ToG(llm=llm, kg=FakeGraph(), entity_extractor=object(), entity_mapper=object())
    return agent.explore_and_answer(QUESTION, initial_entities=[github()], **kwargs)


def facts(path):
    return [
        (t["subject"]["name"], t["predicate"]["type"], t["object"]["name"])
        for t in path["triples"] if t["predicate"]
    ]


def test_top_n_paths_keeps_the_strongest_in_order():
    top = TopNPaths(n=2)
    for score in (0.5, 0.9, 0.1, 0.7):
        top.add_path(Path(confidence_score=score), score)
    assert [p.confidence_score for p in top.get_paths()] == [0.9, 0.7]


@pytest.mark.parametrize("reply, expected", [
    ("SUFFICIENT: the path answers it", True),
    ("**Sufficient**", True),
    ("INSUFFICIENT: the founder is missing", False),
    ("INSUFFICIENT. A founder would make it sufficient.", False),
    ("Not sufficient", False),
    ("I cannot tell", False),
])
def test_sufficiency_verdict(reply, expected):
    loop = ExplorationLoop(FakeLLM([reply]), None, None, None, QUESTION)
    assert loop._is_knowledge_sufficient([Path(confidence_score=1.0)]) is expected


def test_llm_scores_decide_which_relations_are_kept():
    llm = FakeLLM()
    explorer = Neo4jRelationExplorer(llm, FakeGraph(), QUESTION, max_relations=2)
    kept = explorer.explore_relations(github(), {"gh"})
    assert [(r.type, r.metadata["relevance_score"]) for r in kept] == [
        ("ACQUIRED", 0.9), ("LOCATED_IN", 0.2),
    ]
    assert "Topic Entity: GitHub" in llm.prompts[0]


def test_relation_the_llm_skipped_does_not_outrank_a_scored_one():
    llm = FakeLLM()
    llm.generate = lambda *a, **k: '{"1": 0.3}'
    explorer = Neo4jRelationExplorer(llm, FakeGraph(), QUESTION)
    kept = explorer.explore_relations(github(), {"gh"})
    assert [r.metadata["relevance_score"] for r in kept] == [0.3, 0.0, 0.0]


def test_answers_a_two_hop_question_through_an_incoming_relation():
    llm = FakeLLM(["INSUFFICIENT: founder missing", "SUFFICIENT"])
    result = run(llm)

    assert result["answer"] == "Bill Gates"
    assert facts(result["paths"][0]) == [
        ("Microsoft", "ACQUIRED", "GitHub"),
        ("Microsoft", "FOUNDED_BY", "Bill Gates"),
    ]
    assert "GitHub ←ACQUIRED- Microsoft -FOUNDED_BY→ Bill Gates" in llm.prompts[-1]


def test_stops_as_soon_as_the_llm_has_enough():
    result = run(FakeLLM(["SUFFICIENT"]))
    assert max(len(facts(p)) for p in result["paths"]) == 1


def test_max_paths_drops_the_weakest_paths():
    result = run(FakeLLM(), max_paths=2)
    assert [facts(p)[-1][1] for p in result["paths"]] == ["FOUNDED_BY", "ACQUIRED"]


def test_extra_iterations_do_not_repeat_paths_and_stop_at_dead_ends():
    llm = FakeLLM()
    result = run(llm, max_iterations=5)
    found = [tuple(facts(p)) for p in result["paths"]]
    assert len(found) == len(set(found)) == 4
    assert sum("INSUFFICIENT" in p for p in llm.prompts) == 2


def test_link_score_and_entity_score_both_count():
    llm = FakeLLM(["SUFFICIENT"])
    generate = llm.generate

    def score_entities_as_half(messages, **kwargs):
        if "KNOWLEDGE GRAPH TRIPLES" in messages[-1]["content"]:
            return '{"1": 0.5}'
        return generate(messages, **kwargs)

    llm.generate = score_entities_as_half
    assert run(llm)["paths"][0]["confidence_score"] == pytest.approx((0.9 + 0.5) / 2)


def test_demo_page_starts():
    testing = pytest.importorskip("streamlit.testing.v1")
    script = FilePath(__file__).parents[1] / "tog" / "demo" / "main.py"
    app = testing.AppTest.from_file(str(script), default_timeout=60).run()
    assert not app.exception
