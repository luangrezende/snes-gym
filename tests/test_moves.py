import pytest

from snes_gym import game as g
from snes_gym.live.moves import MoveLog
from tests.conftest import make_game

SIGNALS = [
    {"name": "x", "domain": "WRAM", "address": "0x10", "kind": "u8"},
    {"name": "lives", "domain": "WRAM", "address": "0x11", "kind": "u8"},
]
MOVES = [{"name": "Bola", "when": "x == 77"}, {"name": "Gancho", "when": "x == 67"}]
COMBO = {"dealt": "lives", "gap": 3}


def fight(**overrides):
    return make_game(**{"signals": SIGNALS, "moves": MOVES, "combo": COMBO, **overrides})


def test_a_move_counts_once_per_use_and_lands_when_damage_follows(tmp_path):
    log = MoveLog(fight(), tmp_path / "moves.json")
    log.step({"x": 77, "lives": 0})
    log.step({"x": 77, "lives": 0})
    events = log.step({"x": 77, "lives": 5})
    assert events[0] == {"type": "move", "name": "Bola"}
    log.step({"x": 0, "lives": 5})
    log.step({"x": 67, "lives": 5})
    for _ in range(10):
        log.step({"x": 0, "lives": 5})
    moves = {m["name"]: m for m in log.view()["moves"]}
    assert (moves["Bola"]["used"], moves["Bola"]["hits"]) == (1, 1)
    assert (moves["Gancho"]["used"], moves["Gancho"]["hits"]) == (1, 0)


def test_hits_close_together_make_one_combo_and_a_pause_ends_it(tmp_path):
    log = MoveLog(fight(), tmp_path / "moves.json")
    log.step({"x": 0, "lives": 0})
    log.step({"x": 0, "lives": 3})
    log.step({"x": 0, "lives": 6})
    assert log.view()["combo"]["now"] == 2
    log.step({"x": 0, "lives": 6})
    log.step({"x": 0, "lives": 9})
    events = []
    for _ in range(4):
        events += log.step({"x": 0, "lives": 9})
    assert events == [{"type": "combo", "hits": 3, "record": True}]
    log.step({"x": 0, "lives": 12})
    assert sum((log.step({"x": 0, "lives": 12}) for _ in range(4)), []) == []
    assert log.view()["combo"] == {"now": 0, "best": 3, "count": 1}


def test_getting_hit_ends_the_combo(tmp_path):
    log = MoveLog(fight(combo={**COMBO, "taken": "x"}), tmp_path / "moves.json")
    log.step({"x": 0, "lives": 0})
    log.step({"x": 0, "lives": 3})
    log.step({"x": 0, "lives": 6})
    assert log.step({"x": 1, "lives": 6}) == [{"type": "combo", "hits": 2, "record": True}]
    log.step({"x": 1, "lives": 9})
    assert log.view()["combo"]["now"] == 1


def test_a_new_fight_closes_the_combo_that_finished_the_last_one(tmp_path):
    log = MoveLog(fight(), tmp_path / "moves.json")
    log.step({"x": 0, "lives": 0})
    log.step({"x": 0, "lives": 5})
    log.step({"x": 0, "lives": 10})
    assert log.step({"x": 0, "lives": 0}) == [{"type": "combo", "hits": 2, "record": True}]


def test_the_log_survives_a_new_live_session(tmp_path):
    path = tmp_path / "moves.json"
    log = MoveLog(fight(), path)
    log.step({"x": 0, "lives": 0})
    log.step({"x": 77, "lives": 4})
    log.step({"x": 5, "lives": 8})
    for _ in range(4):
        log.step({"x": 0, "lives": 8})
    again = MoveLog(fight(), path).view()
    assert again["moves"][0]["hits"] == 1 and again["combo"]["best"] == 2


def test_a_finisher_lands_when_its_condition_starts_even_without_new_damage(tmp_path):
    finisher = {"name": "Finalização", "when": "lives == 0 and x_prev > 0", "kind": "finisher"}
    log = MoveLog(fight(moves=[finisher]), tmp_path / "moves.json")
    log.step({"x": 0, "lives": 1})
    log.step({"x": 5, "lives": 1})
    events = log.step({"x": 0, "lives": 0})
    log.step({"x": 0, "lives": 0})
    assert events == [{"type": "move", "name": "Finalização"}]
    assert {k: log.view()["moves"][0][k] for k in ("used", "hits")} == {"used": 1, "hits": 1}


def test_a_game_without_moves_has_no_log(tmp_path):
    log = MoveLog(make_game(), tmp_path / "moves.json")
    assert not log.enabled and log.view() is None and log.step({}) == []


def test_moves_and_combo_are_checked_against_the_ram_signals():
    with pytest.raises(g.GameError, match="Bola"):
        make_game(signals=SIGNALS, moves=[{"name": "Bola", "when": "golpe == 1"}])
    with pytest.raises(g.GameError, match="kind"):
        make_game(signals=SIGNALS, moves=[{"name": "Bola", "when": "x == 1", "kind": "chute"}])
    with pytest.raises(g.GameError, match="combo.dealt"):
        make_game(signals=SIGNALS, combo={"dealt": "atordoado"})
    with pytest.raises(g.GameError, match="combo.gap"):
        make_game(signals=SIGNALS, combo={"dealt": "lives", "gap": 0})
    with pytest.raises(g.GameError, match="mesmo nome"):
        make_game(signals=SIGNALS, moves=[MOVES[0], MOVES[0]])
