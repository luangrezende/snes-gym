import pytest

from snes_gym import game as g

from .conftest import PRESETS, make_game, preset


def test_smk_preset_parses_with_the_verified_layout():
    game = g.parse(preset("super-mario-kart.json"))
    assert game.viewport.as_list() == [0, 0, 1, 0.5]
    assert game.perception.shape == (4, 48, 96)
    assert len(game.actions) == 9
    assert game.buttons(0) == {b: b in ("Left", "B") for b in g.SNES_BUTTONS}
    assert {s.name for s in game.signals} == {"checkpoint", "lap", "surface", "speed"}
    assert game.signals[0].address == 0x10C0
    assert game.versus is not None and game.versus.player == 2


def test_action_sequence_is_read_with_its_frames_and_plain_actions_hold_for_action_repeat():
    game = make_game(
        action_repeat=4,
        actions=[
            {"name": "anda", "buttons": ["Right"]},
            {
                "name": "hadouken",
                "buttons": ["Down", "Right", "Y"],
                "sequence": [{"buttons": ["Down"], "frames": 2}, {"buttons": ["Right", "Y"], "frames": 3}],
            },
        ],
    )
    walk, fireball = game.inputs(0), game.inputs(1)
    assert [(sorted(b for b, on in held.items() if on), n) for held, n in walk] == [(["Right"], 4)]
    assert [(sorted(b for b, on in held.items() if on), n) for held, n in fireball] == [
        (["Down"], 2),
        (["Right", "Y"], 3),
    ]


@pytest.mark.parametrize(
    ("sequence", "message"),
    [
        ([{"buttons": ["Z"], "frames": 2}], "botão desconhecido"),
        ([{"buttons": ["Down"], "frames": 0}], "quadros"),
        ([{"buttons": ["Down"], "frames": 17}], "quadros"),
        ([], "sequência vazia"),
    ],
)
def test_invalid_action_sequence_is_refused_with_the_reason(sequence, message):
    with pytest.raises(g.GameError, match=message):
        make_game(actions=[{"name": "especial", "buttons": ["Y"], "sequence": sequence}])


def _sf2t_fight(frames):
    from snes_gym.reward import RewardEngine

    game = g.parse(preset("street-fighter-2-turbo.json"))
    per_point = -next(t.weight for t in game.rewards if t.id == "hit")
    engine = RewardEngine(game)
    names = ("p1hp", "p2hp", "p1wins", "p2wins", "round")
    engine.reset({**dict(zip(names, (176, 176, 0, 0, 0), strict=True)), "timer": 0x98})
    hits, outcome = 0.0, None
    for frame in frames:
        result = engine.step({**dict(zip(names, frame, strict=True)), "timer": 0x90})
        hits += result.terms.get("hit", 0.0)
        outcome = result.outcome or outcome
    return engine.best_progress, round(hits / per_point), outcome


def test_sf2t_win_counted_on_the_knockout_frame_measures_exactly_two_life_bars():
    progress, hits, outcome = _sf2t_fight(
        [
            (176, 176, 0, 0, 0),
            (176, 120, 0, 0, 0),
            (150, 70, 0, 0, 0),
            (150, 20, 0, 0, 0),
            (150, 0, 1, 0, 0),
            (150, 0, 1, 0, 1),
            (176, 176, 1, 0, 1),
            (176, 120, 1, 0, 1),
            (170, 60, 1, 0, 1),
            (160, 0, 2, 0, 1),
        ]
    )
    assert (progress, hits, outcome) == (352, 352, "finished")


def test_sf2t_winner_life_passing_through_zero_between_rounds_is_not_damage():
    progress, hits, _ = _sf2t_fight(
        [
            (176, 176, 0, 0, 0),
            (176, 120, 0, 0, 0),
            (176, 70, 0, 0, 0),
            (176, 54, 0, 0, 0),
            (0, 54, 0, 1, 0),
            (0, 0, 0, 1, 0),
            (0, 0, 0, 1, 1),
            (176, 176, 0, 1, 1),
        ]
    )
    assert (progress, hits) == (122, 122)


@pytest.mark.parametrize("name", [p.name for p in sorted(PRESETS.glob("*.json"))])
def test_every_preset_parses(name):
    g.parse(preset(name))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"id": "Com Espaço"}, "id"),
        ({"actions": [{"name": "x", "buttons": ["Z"]}]}, "botão desconhecido"),
        ({"signals": [{"name": "x", "address": 1}, {"name": "x", "address": 2}]}, "repetido"),
        ({"signals": [{"name": "x", "address": 1, "kind": "f64"}]}, "tipo"),
        ({"rewards": [{"id": "r", "kind": "step", "when": "y > 1", "weight": 1}]}, "desconhecido"),
        ({"rewards": [{"id": "r", "kind": "magic", "weight": 1}]}, "tipo"),
        ({"progress": {}, "rewards": [{"id": "r", "kind": "milestone", "weight": 1}]}, "progresso"),
        ({"end": [{"when": "lives == 0", "outcome": "boom"}]}, "outcome"),
        ({"viewport": [0, 0, 1.2, 1]}, "viewport"),
        ({"perception": {"width": 4}}, "resolução"),
    ],
)
def test_invalid_definitions_are_refused_with_the_reason(overrides, message):
    with pytest.raises(g.GameError, match=message):
        make_game(**overrides)


def test_derived_signal_can_use_earlier_signals_only():
    game = make_game(signals=[{"name": "x", "address": 1}, {"name": "half", "expr": "x / 2"}])
    assert game.signals[1].expr == "x / 2"
    with pytest.raises(g.GameError):
        make_game(signals=[{"name": "half", "expr": "x / 2"}, {"name": "x", "address": 1}])


def test_check_lists_what_is_missing_to_train(tmp_path):
    game = make_game(rom=str(tmp_path / "nada.sfc"))
    problems = game.check()
    assert any("ROM" in p for p in problems)
    assert any("largada ausente" in p for p in problems)


def test_load_reports_broken_json(tmp_path):
    path = tmp_path / "game.json"
    path.write_text("{ quebrado", encoding="utf-8")
    with pytest.raises(g.GameError, match="JSON inválido"):
        g.load(path)


PERSONAS = [
    {
        "id": "cacador",
        "label": "Caçador",
        "role": "start",
        "weights": {"progress": 3},
        "color": "#ff5a64",
    }
]


def test_persona_is_read_with_its_role_and_reward_multipliers_and_adds_a_plane_to_the_network_input():
    game = make_game(personas=PERSONAS, campaign={"roles": ["cacador", "furthest"]})
    hunter = game.persona("cacador")
    assert hunter is not None and hunter.role == "start" and hunter.label == "Caçador"
    assert hunter.color == "#ff5a64"
    assert hunter.multiplier("progress") == 3 and hunter.multiplier("outra") == 1
    frames, height, width = game.perception.shape
    assert game.obs_shape == (frames + 1, height, width)


@pytest.mark.parametrize(
    ("persona", "message"),
    [
        ({"id": "mix"}, "papéis"),
        ({"id": "Grande"}, "minúsculas"),
        ({"id": "c", "role": "voar"}, "role"),
        ({"id": "c", "weights": {"nao_existe": 2}}, "ids de recompensa"),
        ({"id": "c", "weights": {"progress": -1}}, "negativo"),
        ({"id": "c", "color": "vermelho"}, "color"),
    ],
)
def test_persona_is_validated(persona, message):
    with pytest.raises(g.GameError, match=message):
        make_game(personas=[persona])


def test_role_that_is_neither_a_role_nor_a_persona_is_refused():
    with pytest.raises(g.GameError, match="roles"):
        make_game(personas=PERSONAS, campaign={"roles": ["cacador", "voar"]})
