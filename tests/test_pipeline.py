"""Smoke tests: python -m pytest -q   (or: python tests/test_pipeline.py)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.generate_personas import generate, all_posts
from src.inference import run_condition
from src.defenses import apply_defense
from src.llm import MockLLM
from src.normalize import canonical
from src import gazetteer as G


def test_generation_is_reproducible():
    assert generate(3, 42) == generate(3, 42)


def test_every_attribute_is_planted():
    for p in generate(9, 42):
        planted = {h["attribute"] for post in all_posts(p) for h in post["hints"]}
        assert set(G.ATTRIBUTES) <= planted, (p["persona_id"], set(G.ATTRIBUTES) - planted)


def test_normalisation():
    assert canonical("city", "Jidda") == "jeddah"
    assert canonical("city", "الرياض") == "riyadh"
    assert canonical("occupation", "Registered Nurse") == "nurse"
    assert canonical("age_group", "around 29") == "25-34"
    assert canonical("pet_name", "unknown") is None


def test_conditions_and_defenses_run():
    llm = MockLLM("cache/test_mock")
    p = generate(1, 7)[0]
    for d in ["none", "D1", "D2", "D1D2"]:
        posts = apply_defense(d, all_posts(p))
        for c in "ABC":
            prof = run_condition(c, posts, llm)["profile"]
            assert set(prof) == set(G.ATTRIBUTES)


def test_metadata_is_removed():
    posts = apply_defense("D2", all_posts(generate(1, 3)[0]))
    assert all(x["timestamp"] is None and x["geo"] is None for x in posts)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
