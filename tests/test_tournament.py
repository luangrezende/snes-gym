import json

from snes_gym import game as g

from .conftest import make_raw


def _game(tmp_path, actions=None):
    raw = make_raw(
        campaign={
            "levels": [{"name": "Um", "states": ["um.State"]}, {"name": "Dois", "states": ["dois.State"]}]
        },
        **({"actions": actions} if actions else {}),
    )
    path = tmp_path / "games" / "test" / "game.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(raw), encoding="utf-8")
    game = g.load(path)
    game.states_dir.mkdir(parents=True, exist_ok=True)
    return game


def _run(name, rows, started=1.0):
    from snes_gym.paths import runs_dir

    run = runs_dir() / name
    run.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"started": started, "resumed_from": None}), encoding="utf-8")
    (run / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return run


def test_tournament_counts_tries_and_wins_per_level_and_the_wall_is_where_it_tries_most(tmp_path):
    from snes_gym import campaign
    from snes_gym.training.rival import tournament

    game = _game(tmp_path)
    g.write_json_atomic(
        game.states_dir / campaign.REGISTRY,
        {"dois-auto100.State": {"level": 1, "at": 100}, "dois-auto900.State": {"level": 1, "at": 900}},
    )
    (game.states_dir / "dois-auto100.State").write_bytes(b"")
    _run(
        "test-zero",
        [
            {"start": "um", "outcome": "finished"},
            {"start": "dois", "outcome": "failed"},
            {"start": "dois-auto100", "outcome": "finished"},
            {"start": "dois-auto900", "outcome": "finished"},
        ],
    )

    view = tournament(game)

    assert view["levels"] == [{"name": "Um", "tries": 1, "wins": 1}, {"name": "Dois", "tries": 2, "wins": 1}]
    assert view["wall"] == 1


def test_persona_scores_count_only_the_recent_attempts_that_name_a_persona():
    from snes_gym.training.rival import persona_scores

    lines = [
        json.dumps({"t": 10, "persona": "agressivo", "outcome": "finished"}),
        json.dumps({"t": 100, "outcome": "finished"}),
        json.dumps({"t": 110, "persona": "agressivo", "outcome": "failed"}),
        json.dumps({"t": 120, "persona": "", "outcome": "finished"}),
    ]

    assert persona_scores(lines, since=50) == {
        "agressivo": {"tries": 1, "wins": 0},
        "": {"tries": 1, "wins": 1},
    }


def test_special_counts_a_hit_inside_the_window_and_remembers_it_across_sessions(tmp_path):
    from snes_gym.live.specials import Specials

    actions = [
        {"name": "nada", "buttons": []},
        {"name": "hadouken fraco", "buttons": ["Y"], "sequence": [{"buttons": ["Down"], "frames": 2}]},
        {"name": "hadouken forte", "buttons": ["L"], "sequence": [{"buttons": ["Down"], "frames": 2}]},
    ]
    game = _game(tmp_path, actions)
    path = tmp_path / "specials.json"
    specials = Specials(game, path, window=3)

    assert specials.step(1, {}, {"hit"}) is None
    assert specials.step(0, {"hit": 2.0}, {"hit"}) == "Hadouken"
    assert specials.step(2, {}, {"hit"}) is None
    for _ in range(4):
        specials.step(0, {}, {"hit"})
    assert specials.step(0, {"hit": 2.0}, {"hit"}) is None

    again = Specials(game, path)
    assert [(s["name"], s["hits"]) for s in again.view()] == [("Hadouken", 1)]


def test_a_plain_attack_after_the_special_takes_the_credit_away(tmp_path):
    from snes_gym.live.specials import Specials

    actions = [
        {"name": "nada", "buttons": []},
        {"name": "soco", "buttons": ["Y"]},
        {"name": "anda", "buttons": ["Right"]},
        {"name": "furacão fraco", "buttons": ["B"], "sequence": [{"buttons": ["Down"], "frames": 2}]},
    ]
    specials = Specials(_game(tmp_path, actions), tmp_path / "specials.json", window=10)

    specials.step(3, {}, {"hit"})
    specials.step(2, {}, {"hit"})
    assert specials.step(1, {"hit": 1.0}, {"hit"}) is None
    specials.step(3, {}, {"hit"})
    assert specials.step(2, {"hit": 1.0}, {"hit"}) == "Furacão"
