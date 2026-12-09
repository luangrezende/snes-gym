import pytest

from snes_gym import game as g
from snes_gym import reward
from snes_gym.game import RewardTerm
from snes_gym.reward import RewardEngine
from snes_gym.training.train import TrainConfig

from .conftest import make_game, preset


def _engine(rewards, progress=None, end=None):
    return RewardEngine(
        make_game(rewards=rewards, progress=progress or {"value": "x", "max_jump": 50}, end=end or [])
    )


def _drive(engine, xs, **extra):
    return [engine.step({"x": x, "lives": 3, **extra}) for x in xs]


def test_only_new_progress_pays_and_back_and_forth_does_not_farm():
    e = _engine(
        [{"id": "p", "kind": "progress", "weight": 2}, {"id": "back", "kind": "regress", "weight": -1}]
    )
    e.reset({"x": 100, "lives": 3})
    steps = _drive(e, [110, 105, 110, 115])
    assert [s.terms.get("p", 0) for s in steps] == [20, 0, 0, 10]
    assert steps[1].terms["back"] == -5
    assert e.best_progress == 15


def test_jumps_larger_than_max_jump_are_ignored():
    e = _engine([{"id": "p", "kind": "progress", "weight": 1}])
    e.reset({"x": 0, "lives": 3})
    s = _drive(e, [200, 205])
    assert s[0].terms == {} and "discontinuity" in s[0].flags
    assert s[1].terms["p"] == 5


def test_milestones_pay_each_multiple_once_and_skip_the_start_line():
    e = _engine([{"id": "cp", "kind": "milestone", "every": 10, "weight": 1}])
    e.reset({"x": -1, "lives": 3})
    steps = _drive(e, [0, 9, 10, 5, 10, 21])
    assert [s.terms.get("cp", 0) for s in steps] == [0, 0, 1, 0, 0, 1]


def test_hold_consumes_progress_without_paying():
    e = RewardEngine(
        make_game(
            signals=[
                {"name": "x", "address": 1},
                {"name": "lives", "address": 2},
                {"name": "sand", "address": 3},
            ],
            progress={"value": "x", "max_jump": 50, "hold_when": "sand == 1"},
            rewards=[
                {"id": "p", "kind": "progress", "weight": 1},
                {"id": "cp", "kind": "milestone", "every": 10, "weight": 1},
                {"id": "lap", "kind": "milestone", "every": 10, "weight": 5, "ignore_hold": True},
            ],
        )
    )
    e.reset({"x": 0, "lives": 3, "sand": 0})
    held = e.step({"x": 12, "lives": 3, "sand": 1})
    assert held.terms == {"lap": 5} and "progress_held" in held.flags
    assert e.step({"x": 14, "lives": 3, "sand": 0}).terms == {"p": 2}


def test_step_term_with_condition_marks_active():
    e = _engine(
        [
            {"id": "t", "kind": "step", "weight": -0.01},
            {"id": "far", "kind": "step", "when": "x > 5", "weight": -1},
        ]
    )
    e.reset({"x": 0, "lives": 3})
    a, b = _drive(e, [1, 6])
    assert a.terms == {"t": -0.01} and a.active == {"t"}
    assert b.terms == {"t": -0.01, "far": -1} and b.active == {"t", "far"}


def test_step_term_with_value_pays_the_value_each_step_so_closer_weighs_more():
    e = _engine([{"id": "near", "kind": "step", "value": "max(0, 10 - x) / 10", "weight": -2}])
    e.reset({"x": 20, "lives": 3})
    far, close, touching = _drive(e, [20, 5, 0])
    assert far.terms == {} and close.terms == {"near": -1.0} and touching.terms == {"near": -2.0}
    assert close.active == {"near"}


def test_delta_clip_loss_penalizes_only_lost_lives():
    e = _engine([{"id": "life", "kind": "delta", "value": "lives", "clip": "loss", "weight": 5}])
    e.reset({"x": 0, "lives": 3})
    r = [e.step({"x": 0, "lives": n}) for n in (3, 2, 4)]
    assert [s.terms.get("life", 0) for s in r] == [0, -5, 0]


def test_stall_then_stuck_timeout():
    e = _engine(
        [{"id": "stall", "kind": "stall", "steps": 2, "weight": -1}],
        progress={"value": "x", "stuck_steps": 3},
    )
    e.reset({"x": 0, "lives": 3})
    r = _drive(e, [0, 0, 0])
    assert [s.terms.get("stall", 0) for s in r] == [0, -1, -1]
    assert r[-1].outcome == "timeout"


def test_running_out_of_time_stuck_pays_its_own_end_term():
    e = _engine(
        [{"id": "late", "kind": "end", "outcome": "timeout", "weight": -60}],
        progress={"value": "x", "stuck_steps": 3},
    )
    e.reset({"x": 0, "lives": 3})
    r = _drive(e, [0, 0, 0])
    assert [s.terms.get("late", 0) for s in r] == [0, 0, -60]


def test_end_rules_and_end_terms():
    e = _engine(
        [
            {"id": "win", "kind": "end", "outcome": "finished", "weight": 50},
            {"id": "dead", "kind": "end", "outcome": "failed", "weight": -10},
        ],
        end=[{"when": "lives == 0", "outcome": "failed"}, {"when": "progress >= 20", "outcome": "finished"}],
    )
    e.reset({"x": 0, "lives": 3})
    assert e.step({"x": 25, "lives": 3}).terms == {"win": 50}
    e.reset({"x": 0, "lives": 3})
    last = e.step({"x": 1, "lives": 0})
    assert last.outcome == "failed" and last.terms == {"dead": -10}


def test_end_term_with_value_pays_by_how_the_episode_ended():
    e = _engine(
        [
            {
                "id": "whole",
                "kind": "end",
                "outcome": "finished",
                "weight": 30,
                "value": "1 if lives == 3 else 0",
            },
            {
                "id": "fast",
                "kind": "end",
                "outcome": "finished",
                "weight": 40,
                "value": "max(0, 1 - steps / 4)",
            },
        ],
        end=[{"when": "progress >= 20", "outcome": "finished"}],
    )
    e.reset({"x": 0, "lives": 3})
    assert e.step({"x": 25, "lives": 3}).terms == {"whole": 30, "fast": 30}
    e.reset({"x": 0, "lives": 2})
    for x in (5, 10, 15):
        e.step({"x": x, "lives": 2})
    assert e.step({"x": 25, "lives": 2}).terms == {}


def test_live_reward_change_keeps_progress_and_applies_next_step():
    e = _engine([{"id": "p", "kind": "progress", "weight": 1}])
    e.reset({"x": 0, "lives": 3})
    e.step({"x": 10, "lives": 3})
    e.set_rewards([RewardTerm("p", "p", "progress", 3.0)])
    assert e.step({"x": 12, "lives": 3}).terms["p"] == pytest.approx(6)
    e.set_rewards([RewardTerm("p", "p", "progress", 3.0, enabled=False)])
    assert e.step({"x": 14, "lives": 3}).terms == {}
    assert e.best_progress == 14


def test_end_rule_already_true_at_the_start_counts_only_after_it_turns_false():
    game = make_game(
        signals=[{"name": "x", "address": "0x10", "kind": "u16le"}, {"name": "cleared", "address": 32}],
        end=[{"when": "cleared >= 16", "outcome": "finished"}],
    )
    engine = RewardEngine(game)
    engine.reset({"x": 0, "cleared": 17})
    assert engine.step({"x": 1, "cleared": 17}).outcome is None
    assert engine.step({"x": 2, "cleared": 1}).outcome is None
    assert engine.step({"x": 3, "cleared": 16}).outcome == "finished"


def _height(engine, ys):
    return [engine.step({"x": 0, "lives": 3, "y": y}).terms.get("up", 0) for y in ys]


def _climb_engine():
    signals = [
        {"name": "x", "address": "0x10", "kind": "u16le"},
        {"name": "lives", "address": 32},
        {"name": "y", "address": "0x20", "kind": "u16le"},
    ]
    return RewardEngine(
        make_game(
            signals=signals,
            rewards=[{"id": "up", "kind": "record", "value": "-y", "weight": 1}],
            progress={"value": "x", "max_jump": 50},
        )
    )


def test_record_pays_only_heights_above_the_best_of_the_episode_so_bobbing_does_not_farm():
    e = _climb_engine()
    e.reset({"x": 0, "lives": 3, "y": 500})
    assert _height(e, [500, 480, 470, 490, 500, 480, 460]) == [0, 20, 10, 0, 0, 0, 10]


def test_record_ignores_a_jump_larger_than_max_jump_and_keeps_counting_from_there():
    e = _climb_engine()
    e.reset({"x": 0, "lives": 3, "y": 500})
    assert _height(e, [500, 0, 10000, 9990]) == [0, 0, 0, 10]


def test_record_starts_over_on_each_episode():
    e = _climb_engine()
    e.reset({"x": 0, "lives": 3, "y": 500})
    _height(e, [500, 450])
    e.reset({"x": 0, "lives": 3, "y": 500})
    assert _height(e, [500, 480]) == [0, 20]


def test_record_needs_a_value():
    from snes_gym.game import GameError

    with pytest.raises(GameError, match="record"):
        make_game(rewards=[{"id": "up", "kind": "record", "weight": 1}])


def test_a_new_record_counts_as_moving_so_a_long_climb_is_not_stalled_or_timed_out():
    signals = [
        {"name": "x", "address": "0x10", "kind": "u16le"},
        {"name": "lives", "address": 32},
        {"name": "y", "address": "0x20", "kind": "u16le"},
    ]
    e = RewardEngine(
        make_game(
            signals=signals,
            rewards=[
                {"id": "up", "kind": "record", "value": "-y", "weight": 1},
                {"id": "stall", "kind": "stall", "steps": 2, "weight": -1},
            ],
            progress={"value": "x", "max_jump": 50, "stuck_steps": 3},
        )
    )
    e.reset({"x": 0, "lives": 3, "y": 500})
    climb = [e.step({"x": 0, "lives": 3, "y": 500 - 10 * k}) for k in range(1, 6)]
    assert all(s.outcome is None and "stall" not in s.terms for s in climb)
    still = [e.step({"x": 0, "lives": 3, "y": 450}) for _ in range(3)]
    assert still[-1].outcome == "timeout"


def test_death_after_an_extra_life_ends_the_episode_when_the_rule_compares_with_the_previous_step():
    e = _engine([], end=[{"when": "lives < lives_prev", "outcome": "failed"}])
    e.reset({"x": 0, "lives": 5})
    outcomes = [e.step({"x": 0, "lives": n}).outcome for n in (5, 6, 6, 5)]
    assert outcomes == [None, None, None, "failed"]


def test_previous_step_names_are_valid_in_rules():
    game = make_game(end=[{"when": "lives < lives_prev", "outcome": "failed"}])
    assert game.end[0].when == "lives < lives_prev"


_XY = [
    {"name": "x", "address": "0x10", "kind": "u16le"},
    {"name": "lives", "address": 32},
    {"name": "y", "address": "0x20", "kind": "u16le"},
]


def _death_term(**repeat):
    return {
        "id": "death",
        "kind": "end",
        "outcome": "failed",
        "weight": -10,
        "repeat": {"at": ["x", "y"], "radius": 50, "add": 0.5, "max": 1.0, **repeat},
    }


def _repeat_engine(**repeat):
    return RewardEngine(
        make_game(
            signals=_XY,
            rewards=[_death_term(**repeat)],
            end=[{"when": "lives < lives_prev", "outcome": "failed"}],
        )
    )


def _die_at(e, x, y):
    e.reset({"x": x, "lives": 3, "y": y})
    e.step({"x": x, "lives": 3, "y": y})
    return e.step({"x": x, "lives": 2, "y": y}).terms["death"]


def test_dying_again_where_it_died_before_costs_more_each_time_up_to_the_cap():
    e = _repeat_engine()
    assert [_die_at(e, 1792, 9700 + k) for k in range(4)] == [-10, -15, -20, -20]


def test_dying_somewhere_new_costs_the_base_weight():
    e = _repeat_engine()
    _die_at(e, 1792, 9700)
    _die_at(e, 1792, 9700)
    assert _die_at(e, 1792, 9000) == -10
    assert _die_at(e, 400, 9700) == -10


def test_only_the_last_window_deaths_count_so_a_mistake_she_stopped_making_is_forgiven():
    e = _repeat_engine(window=2)
    _die_at(e, 1792, 9700)
    _die_at(e, 100, 100)
    _die_at(e, 3000, 100)
    assert _die_at(e, 1792, 9700) == -10


def test_repeat_memory_survives_a_hot_reload_of_the_weights():
    e = _repeat_engine()
    _die_at(e, 1792, 9700)
    e.set_rewards(make_game(signals=_XY, rewards=[_death_term()]).rewards)
    assert _die_at(e, 1792, 9700) == -15


def test_losing_the_partner_again_where_it_was_lost_before_costs_more_and_elsewhere_the_base():
    e = RewardEngine(
        make_game(
            signals=_XY,
            rewards=[
                {
                    "id": "kong_out",
                    "kind": "delta",
                    "value": "3 - lives",
                    "clip": "gain",
                    "weight": -10,
                    "repeat": {"at": ["x", "y"], "radius": 50, "add": 0.5, "max": 1.0},
                }
            ],
        )
    )

    def lose_at(x, y):
        e.reset({"x": x, "lives": 3, "y": y})
        e.step({"x": x, "lives": 3, "y": y})
        return e.step({"x": x, "lives": 2, "y": y}).terms["kong_out"]

    assert [lose_at(800, 300) for _ in range(3)] == [-10, -15, -20]
    assert lose_at(2000, 300) == -10


@pytest.mark.parametrize(
    ("term", "message"),
    [
        ({"id": "p", "kind": "step", "weight": -1, "repeat": {"at": ["x"]}}, "repeat"),
        ({**_death_term(), "repeat": {"at": []}}, "repeat"),
        ({**_death_term(), "repeat": {"at": ["x"], "radius": 0}}, "radius"),
        ({**_death_term(), "repeat": {"at": ["nope"]}}, "nope"),
    ],
)
def test_repeat_is_validated(term, message):
    from snes_gym.game import GameError

    with pytest.raises(GameError, match=message):
        make_game(signals=_XY, rewards=[term])


def _visit_engine(when="", stall_steps=0, stuck=0):
    rewards = [{"id": "explore", "kind": "visit", "at": ["x", "y"], "every": 64, "weight": 1}]
    if when:
        rewards[0]["when"] = when
    if stall_steps:
        rewards.append({"id": "stall", "kind": "stall", "steps": stall_steps, "weight": -1})
    return RewardEngine(
        make_game(
            signals=_XY,
            rewards=rewards,
            progress={"value": "x", "max_jump": 500, "stuck_steps": stuck},
        )
    )


def _go(e, points):
    return [e.step({"x": x, "lives": 3, "y": y}) for x, y in points]


def _shared_engine(cells):
    from snes_gym.reward import RewardEngine as Engine

    game = make_game(
        signals=_XY,
        rewards=[
            {"id": "novel", "kind": "visit", "at": ["x", "y"], "every": 64, "shared": True, "weight": 5}
        ],
        progress={"value": "x", "max_jump": 500},
    )
    return Engine(game, shared=cells)


def test_shared_visit_pays_a_cell_once_for_the_whole_training_and_again_in_another_level():
    from snes_gym.reward import SharedCells

    cells = SharedCells()
    first, second = _shared_engine(cells), _shared_engine(cells)
    first.reset({"x": 0, "lives": 3, "y": 0}, scope="3")
    second.reset({"x": 0, "lives": 3, "y": 0}, scope="3")
    assert _go(first, [(100, 0)])[0].terms == {"novel": 5}
    assert "novel" not in _go(second, [(100, 0)])[0].terms
    first.reset({"x": 0, "lives": 3, "y": 0}, scope="3")
    assert "novel" not in _go(first, [(100, 0)])[0].terms
    second.reset({"x": 0, "lives": 3, "y": 0}, scope="4")
    assert _go(second, [(100, 0)])[0].terms == {"novel": 5}


def test_shared_cells_survive_a_training_restart(tmp_path):
    from snes_gym.reward import SharedCells

    path = tmp_path / "novelty.json"
    before = SharedCells()
    before.load(path)
    engine = _shared_engine(before)
    engine.reset({"x": 0, "lives": 3, "y": 0}, scope="3")
    _go(engine, [(100, 0), (200, 0)])
    before.save()
    after = SharedCells()
    after.load(path)
    again = _shared_engine(after)
    again.reset({"x": 0, "lives": 3, "y": 0}, scope="3")
    assert [s.terms.get("novel", 0) for s in _go(again, [(100, 0), (200, 0), (300, 0)])] == [0, 0, 5]


def test_visit_pays_each_new_cell_once_in_any_direction():
    e = _visit_engine()
    e.reset({"x": 1792, "lives": 3, "y": 9700})
    steps = _go(e, [(1792, 9710), (1792, 9780), (1700, 9780), (1792, 9700), (1600, 9780)])
    assert [s.terms.get("explore", 0) for s in steps] == [0, 1, 1, 0, 1]


def test_visit_starts_over_each_episode():
    e = _visit_engine()
    e.reset({"x": 0, "lives": 3, "y": 0})
    _go(e, [(100, 0)])
    e.reset({"x": 0, "lives": 3, "y": 0})
    assert _go(e, [(100, 0)])[0].terms["explore"] == 1


def test_visit_behind_the_furthest_point_does_not_pay_when_restricted_to_the_front():
    e = _visit_engine(when="x >= x_start + progress - 100")
    e.reset({"x": 0, "lives": 3, "y": 0})
    _go(e, [(64, 0), (128, 0), (192, 0)])
    steps = _go(e, [(128, 100), (0, 100)])
    assert steps[0].terms.get("explore") == 1 and "explore" not in steps[1].terms


def test_cell_new_only_to_the_attempt_pays_but_does_not_hold_off_the_stuck_cut():
    e = _visit_engine(stall_steps=2, stuck=3)
    e.reset({"x": 1792, "lives": 3, "y": 9700})
    away = _go(e, [(1792, 9700 + 70 * k) for k in range(1, 4)])
    assert all(s.terms.get("explore") == 1 for s in away)
    assert "stall" in away[1].terms and away[-1].outcome == "timeout"


def test_cell_the_training_never_saw_counts_as_moving_so_going_down_is_not_stalled():
    from snes_gym.reward import RewardEngine as Engine
    from snes_gym.reward import SharedCells

    game = make_game(
        signals=_XY,
        rewards=[
            {"id": "novel", "kind": "visit", "at": ["x", "y"], "every": 64, "shared": True, "weight": 5},
            {"id": "stall", "kind": "stall", "steps": 2, "weight": -1},
        ],
        progress={"value": "x", "max_jump": 500, "stuck_steps": 3},
    )
    e = Engine(game, shared=SharedCells())
    e.reset({"x": 1792, "lives": 3, "y": 9700}, scope="3")
    away = _go(e, [(1792, 9700 + 70 * k) for k in range(1, 6)])
    assert all(s.outcome is None and "stall" not in s.terms for s in away)
    still = _go(e, [(1792, 10050)] * 3)
    assert still[-1].outcome == "timeout"


@pytest.mark.parametrize(
    ("term", "message"),
    [
        ({"id": "v", "kind": "visit", "weight": 1, "every": 64}, "at"),
        ({"id": "v", "kind": "visit", "weight": 1, "at": ["x"], "every": 0.5}, "every"),
        ({"id": "v", "kind": "visit", "weight": 1, "at": ["nope"], "every": 64}, "nope"),
        ({"id": "v", "kind": "step", "weight": 1, "shared": True}, "shared"),
    ],
)
def test_visit_is_validated(term, message):
    from snes_gym.game import GameError

    with pytest.raises(GameError, match=message):
        make_game(signals=_XY, rewards=[term])


def test_patient_attempt_keeps_going_without_progress_but_still_pays_the_stall():
    e = _engine(
        [{"id": "stall", "kind": "stall", "steps": 2, "weight": -1}],
        progress={"value": "x", "stuck_steps": 3},
    )
    e.reset({"x": 0, "lives": 3}, patient=True)
    r = _drive(e, [0, 0, 0, 0, 0])
    assert all(s.outcome is None for s in r)
    assert [s.terms.get("stall", 0) for s in r] == [0, -1, -1, -1, -1]
    e.reset({"x": 0, "lives": 3})
    assert _drive(e, [0, 0, 0])[-1].outcome == "timeout"


def test_persona_multiplies_only_the_rewards_it_values():
    e = _engine([{"id": "p", "kind": "progress", "weight": 2}, {"id": "t", "kind": "step", "weight": -1}])
    e.reset({"x": 0, "lives": 3})
    e.set_persona({"p": 3})
    assert e.step({"x": 10, "lives": 3}).terms == {"p": 60, "t": -1}
    e.set_persona({})
    assert e.step({"x": 20, "lives": 3}).terms == {"p": 20, "t": -1}


def _miss_engine(steps=3):
    return _engine(
        [
            {
                "id": "whiff",
                "kind": "miss",
                "when": "x == 1",
                "until": "lives < lives_prev",
                "steps": steps,
                "weight": -1,
            }
        ]
    )


def test_miss_pays_once_when_the_window_passes_without_a_hit():
    e = _miss_engine()
    e.reset({"x": 0, "lives": 9})
    paid = [e.step({"x": x, "lives": 9}).terms.get("whiff", 0) for x in (1, 0, 0, 0, 0)]
    assert paid == [0, 0, 0, -1, 0]


def test_miss_does_not_pay_when_the_hit_lands_late_inside_the_window():
    e = _miss_engine()
    e.reset({"x": 0, "lives": 9})
    paid = [
        e.step({"x": x, "lives": hp}).terms.get("whiff", 0)
        for x, hp in ((1, 9), (0, 9), (0, 8), (0, 8), (0, 8))
    ]
    assert paid == [0, 0, 0, 0, 0]


def test_miss_marks_active_and_forgets_tries_on_reset():
    e = _miss_engine(steps=1)
    e.reset({"x": 0, "lives": 9})
    e.step({"x": 1, "lives": 9})
    e.reset({"x": 0, "lives": 9})
    assert e.step({"x": 0, "lives": 9}).terms == {}
    e.step({"x": 1, "lives": 9})
    missed = e.step({"x": 0, "lives": 9})
    assert missed.terms == {"whiff": -1} and missed.active == {"whiff"}


@pytest.mark.parametrize(
    "term",
    [
        {"id": "m", "kind": "miss", "when": "x == 1", "weight": -1},
        {"id": "m", "kind": "miss", "when": "x == 1", "until": "lives < 3", "steps": 0, "weight": -1},
        {"id": "m", "kind": "step", "until": "lives < 3", "weight": -1},
    ],
)
def test_miss_needs_try_hit_and_window_and_until_only_fits_miss(term):
    from snes_gym.game import GameError

    with pytest.raises(GameError):
        _engine([term])


def _chain_engine(steps=2):
    return _engine([{"id": "combo", "kind": "chain", "value": "x", "steps": steps, "weight": 2}])


def test_chain_pays_more_for_each_hit_that_follows_the_last_one_quickly():
    e = _chain_engine()
    e.reset({"x": 0, "lives": 9})
    paid = [e.step({"x": x, "lives": 9}).terms.get("combo", 0) for x in (0, 5, 9, 9, 12, 20)]
    assert paid == [0, 0, 2, 0, 4, 6]


def test_chain_starts_over_after_a_long_pause_or_a_new_fight():
    e = _chain_engine()
    e.reset({"x": 0, "lives": 9})
    paid = [e.step({"x": x, "lives": 9}).terms.get("combo", 0) for x in (0, 5, 9, 9, 9, 9, 12, 0, 4, 8)]
    assert paid == [0, 0, 2, 0, 0, 0, 0, 0, 0, 2]


def test_chain_pays_at_most_the_cap():
    e = _chain_engine()
    e.reset({"x": 0, "lives": 9})
    paid = [e.step({"x": x, "lives": 9}).terms.get("combo", 0) for x in range(1, 15)]
    assert max(paid) == 2 * reward.CHAIN_CAP


def test_chain_with_growth_multiplies_the_pay_of_each_extra_hit_up_to_the_cap():
    e = _engine([{"id": "combo", "kind": "chain", "value": "x", "steps": 2, "weight": 3, "growth": 2}])
    e.reset({"x": 0, "lives": 9})
    paid = [e.step({"x": x, "lives": 9}).terms.get("combo", 0) for x in range(1, 12)]
    assert paid[:7] == [0, 0, 3, 6, 12, 24, 48]
    assert max(paid) == 3 * reward.CHAIN_GROWTH_CAP


def test_growth_only_fits_chain_and_must_grow():
    with pytest.raises(g.GameError, match="growth"):
        _engine([{"id": "combo", "kind": "chain", "value": "x", "steps": 2, "weight": 1, "growth": 1}])
    with pytest.raises(g.GameError, match="growth"):
        _engine([{"id": "t", "kind": "step", "weight": 1, "growth": 2}])


def test_chain_needs_the_damage_value_and_a_short_window():
    with pytest.raises(g.GameError, match="chain' precisa de value"):
        _engine([{"id": "combo", "kind": "chain", "steps": 3, "weight": 1}])
    with pytest.raises(g.GameError, match="entre 1 e 60"):
        _engine([{"id": "combo", "kind": "chain", "value": "x", "steps": 0, "weight": 1}])


_SMW_START = {
    "x": 16,
    "y": 336,
    "anim": 0,
    "lives": 4,
    "goal": 0,
    "exit": 0,
    "coins": 0,
    "dragon": 0,
    "power": 0,
}


def _smw_value_after_stopping_at_the_first_koopa(then):
    """Valor descontado, com o gamma do treino, do que vem depois de parar a 288 px, diante do primeiro Koopa."""
    e = RewardEngine(g.parse(preset("super-mario-world.json")))
    e.reset(_SMW_START)
    for x in range(_SMW_START["x"] + 4, _SMW_START["x"] + 289, 4):
        e.step({**_SMW_START, "x": x})
    here = {**_SMW_START, "x": x}
    if then == "die":
        step = e.step({**here, "lives": 3})
        return step.total, step.outcome
    value, discount, gamma = 0.0, 1.0, TrainConfig(minutes=1).gamma
    while True:
        step = e.step(here)
        value += discount * step.total
        discount *= gamma
        if step.outcome:
            return value, step.outcome


def test_smw_preset_waiting_at_the_first_koopa_is_worth_no_more_than_dying_there():
    """O fim por tempo esgotado chega centenas de passos depois e o desconto quase o apaga: quem torna a espera tão
    ruim quanto morrer é o custo de cada passo parado. Mais barato que isso, o PPO aprende a esperar o tempo acabar."""
    dying, outcome = _smw_value_after_stopping_at_the_first_koopa("die")
    assert outcome == "failed"
    waiting, outcome = _smw_value_after_stopping_at_the_first_koopa("wait")
    assert outcome == "timeout"
    assert waiting <= dying
