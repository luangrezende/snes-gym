import importlib.util
from pathlib import Path

from snes_gym.expr import Expr

_PATH = Path(__file__).resolve().parents[1] / "tools" / "goal_search.py"
_spec = importlib.util.spec_from_file_location("goal_search", _PATH)
goal_search = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(goal_search)


def test_fail_rule_of_the_game_json_comparing_with_the_previous_read_works_in_the_search():
    fail = Expr("lives < lives_prev")
    before = {"x": 1792.0, "lives": 3.0}
    assert not fail(goal_search.with_previous({"x": 1800.0, "lives": 3.0}, before))
    assert fail(goal_search.with_previous({"x": 1800.0, "lives": 2.0}, before))
