"""Contrato Gymnasium com emulador falso (infraestrutura; não prova nada sobre um jogo real)."""

import json
import os

import numpy as np
from gymnasium.utils.env_checker import check_env

from snes_gym import game as g
from snes_gym.bridge.link import Frame
from snes_gym.env import GameEnv

from .conftest import make_raw


class FakeLink:
    """Fase reta: segurar Right anda 2 pixels por frame; a vida cai quando x passa de 300."""

    def __init__(self):
        self.x, self.frame, self.pressed, self.loaded = 0, 0, [], []

    def _frame(self):
        return Frame(np.full((224, 256, 3), self.x % 256, np.uint8), self.frame, False)

    def load_state(self, path):
        self.loaded.append(path)
        self.x, self.frame = 0, 0
        return self._frame()

    def step(self, buttons, repeat=1):
        self.pressed.append(sorted(b for b, on in buttons.items() if on))
        for _ in range(repeat):
            self.frame += 1
            if buttons.get("Right"):
                self.x += 2
        return self._frame()

    def read_memory(self, fields):
        return [float(self.x), 3.0 if self.x <= 300 else 0.0][: len(fields)]


def _game(tmp_path, **overrides):
    raw = make_raw(
        perception={"width": 32, "height": 28, "stack": 2},
        rewards=[{"id": "p", "kind": "progress", "weight": 1}, {"id": "t", "kind": "step", "weight": -0.1}],
        end=[{"when": "lives == 0", "outcome": "failed"}],
        **overrides,
    )
    path = tmp_path / "game.json"
    g.write_json_atomic(path, raw)
    return g.load(path)


def test_env_follows_the_gymnasium_contract(tmp_path):
    env = GameEnv(FakeLink(), _game(tmp_path), max_steps=50)
    check_env(env, skip_render_check=True)


def test_actions_press_the_real_buttons_and_pay_progress(tmp_path):
    link = FakeLink()
    env = GameEnv(link, _game(tmp_path, action_repeat=4))
    obs, info = env.reset(seed=0)
    assert obs.shape == (2, 28, 32) and info["start"] == "a"
    assert link.loaded[-1].endswith(os.path.join("states", "a.State"))
    _, reward, terminated, truncated, info = env.step(1)
    assert link.pressed[-1] == ["Right"]
    assert info["reward_terms"] == {"p": 8.0, "t": -0.1}
    assert reward == 7.9 and info["signals"] == {"x": 8.0, "lives": 3.0}
    assert not terminated and not truncated


_FIREBALL = {
    "name": "hadouken",
    "buttons": ["Down", "Right", "Y"],
    "sequence": [
        {"buttons": ["Down"], "frames": 2},
        {"buttons": ["Down", "Right"], "frames": 2},
        {"buttons": ["Right", "Y"], "frames": 3},
    ],
}


def test_sequence_action_sends_each_input_for_its_own_frames(tmp_path):
    link = FakeLink()
    game = _game(tmp_path, action_repeat=4, actions=[{"name": "nada", "buttons": []}, _FIREBALL])
    env = GameEnv(link, game)
    env.reset(seed=0)
    _, _, _, _, info = env.step(1)
    assert link.pressed == [["Down"], ["Down", "Right"], ["Right", "Y"]]
    assert link.frame == 7
    assert info["signals"]["x"] == 10.0


def test_live_sees_every_frame_of_a_sequence_action(tmp_path):
    game = _game(tmp_path, action_repeat=4, actions=[{"name": "nada", "buttons": []}, _FIREBALL])
    env = GameEnv(FakeLink(), game)
    shown = []
    env.on_frame = lambda frame: shown.append(frame.emu_frame)
    env.reset(seed=0)
    env.step(1)
    assert shown == [1, 2, 3, 4, 5, 6, 7]


class WallLink(FakeLink):
    """Parede em x 8: segurar Right encosta e para."""

    def step(self, buttons, repeat=1):
        frame = super().step(buttons, repeat)
        self.x = min(self.x, 8)
        return frame


def test_rules_see_the_held_buttons_so_pushing_without_moving_can_be_penalized(tmp_path):
    raw = make_raw(
        perception={"width": 32, "height": 28, "stack": 2},
        action_repeat=4,
        rewards=[{"id": "wall", "kind": "step", "when": "pressed_Right and x == x_prev", "weight": -1}],
    )
    path = tmp_path / "game.json"
    g.write_json_atomic(path, raw)
    env = GameEnv(WallLink(), g.load(path))
    env.reset(seed=0)
    assert env.step(1)[4]["reward_terms"] == {}
    assert env.step(1)[4]["reward_terms"] == {"wall": -1.0}
    assert env.step(0)[4]["reward_terms"] == {}
    assert "pressed_Right" not in env.step(1)[4]["signals"]


def test_end_rule_terminates_and_max_steps_truncates(tmp_path):
    env = GameEnv(FakeLink(), _game(tmp_path), max_steps=1000)
    env.reset(seed=0)
    done, info = False, {}
    while not done:
        _, _, terminated, truncated, info = env.step(1)
        done = terminated or truncated
    assert terminated and info["outcome"] == "failed"

    env = GameEnv(FakeLink(), _game(tmp_path), max_steps=3)
    env.reset(seed=0)
    for _ in range(3):
        _, _, terminated, truncated, info = env.step(0)
    assert truncated and not terminated and info["outcome"] == "truncated"


def test_weights_changed_in_the_file_apply_while_running(tmp_path):
    game = _game(tmp_path)
    env = GameEnv(FakeLink(), game)
    live = env.watch_definition(game.path)
    live.interval_s = 0
    env.reset(seed=0)
    assert env.step(1)[4]["reward_terms"]["p"] == 8.0
    raw = json.loads(game.path.read_text(encoding="utf-8"))
    raw["rewards"][0]["weight"] = 10
    raw["rewards"][1]["enabled"] = False
    g.write_json_atomic(game.path, raw)
    os.utime(game.path, (1, 1))
    assert env.step(1)[4]["reward_terms"] == {"p": 80.0}
    assert live.revision == 1 and live.error is None


def test_term_on_a_signal_added_while_running_pays_from_the_next_step(tmp_path):
    game = _game(tmp_path)
    env = GameEnv(FakeLink(), game)
    live = env.watch_definition(game.path)
    live.interval_s = 0
    env.reset(seed=0)
    env.step(1)
    raw = json.loads(game.path.read_text(encoding="utf-8"))
    raw["signals"].append({"name": "double", "expr": "x * 2"})
    raw["rewards"].append({"id": "d", "kind": "delta", "value": "double", "weight": 1})
    g.write_json_atomic(game.path, raw)
    os.utime(game.path, (3, 3))
    env.step(1)
    assert env.step(1)[4]["reward_terms"]["d"] == 16.0
    assert live.revision == 1 and live.error is None


def test_campaign_changed_in_the_file_applies_while_running(tmp_path):
    game = _game(tmp_path, campaign={"levels": [{"states": ["a.State"]}, {"states": ["b.State"]}]})
    env = GameEnv(FakeLink(), game)
    live = env.watch_definition(game.path)
    live.interval_s = 0
    env.reset(seed=0)
    raw = json.loads(game.path.read_text(encoding="utf-8"))
    raw["campaign"]["levels"][1]["enter"] = [{"buttons": ["Down"], "steps": 5}]
    raw["campaign"]["enter_check"] = [{"buttons": ["Right"], "steps": 2}]
    g.write_json_atomic(game.path, raw)
    os.utime(game.path, (4, 4))
    env.step(1)
    assert game.campaign.levels[1].enter == (g.Press(("Down",), 5),)
    assert game.campaign.enter_check == (g.Press(("Right",), 2),)


def test_broken_definition_keeps_the_previous_rewards(tmp_path):
    game = _game(tmp_path)
    env = GameEnv(FakeLink(), game)
    live = env.watch_definition(game.path)
    live.interval_s = 0
    env.reset(seed=0)
    game.path.write_text('{"id": "test", "rewards": [{"id": "x", "kind": "nope"}]}', encoding="utf-8")
    os.utime(game.path, (2, 2))
    assert env.step(1)[4]["reward_terms"]["p"] == 8.0
    assert live.error is not None and live.revision == 0


def test_live_sees_every_frame_and_the_ai_decides_the_same(tmp_path):
    game = _game(tmp_path, action_repeat=4)
    plain, framed = GameEnv(FakeLink(), game), GameEnv(FakeLink(), game)
    shown = []
    framed.on_frame = lambda frame: shown.append(frame.emu_frame)
    plain.reset(seed=0)
    framed.reset(seed=0)
    right = 1
    obs_plain, reward_plain, *_ = plain.step(right)
    obs_framed, reward_framed, *_ = framed.step(right)
    assert shown == [1, 2, 3, 4]
    assert np.array_equal(obs_plain, obs_framed) and reward_plain == reward_framed


class Patient:
    patient = True

    def __call__(self):
        return ["a.State"]


def test_explorer_attempt_is_not_cut_for_standing_still(tmp_path):
    game = _game(tmp_path, progress={"value": "x", "label": "pixels", "max_jump": 50, "stuck_steps": 3})
    env = GameEnv(FakeLink(), game, max_steps=50)
    env.reset(seed=0)
    assert any(env.step(0)[2:4] != (False, False) for _ in range(5))
    env.pool_fn = Patient()
    env.reset(seed=0)
    assert all(env.step(0)[2:4] == (False, False) for _ in range(10))


class Wearing:
    patient = False

    def __init__(self, persona):
        self.persona_now = persona

    def __call__(self):
        return ["a.State"]


def test_persona_lights_its_plane_and_weighs_its_rewards_only_in_its_own_attempts(tmp_path):
    game = _game(
        tmp_path,
        personas=[{"id": "veloz", "weights": {"p": 5}}, {"id": "calmo"}],
        campaign={"roles": ["veloz"]},
    )
    env = GameEnv(FakeLink(), game, max_steps=50)
    frames = game.perception.shape[0]
    obs, _ = env.reset(seed=0)
    assert obs.shape == game.obs_shape and not obs[frames:].any()
    plain = env.step(1)[1]
    env.pool_fn = Wearing(game.personas[0])
    obs, _ = env.reset(seed=0)
    assert obs[frames].min() == 255 and not obs[frames + 1].any()
    assert env.step(1)[1] > plain


def test_press_until_lets_go_as_soon_as_the_ram_says_so(tmp_path):
    link = FakeLink()
    env = GameEnv(link, _game(tmp_path))
    env.reset(seed=0)
    assert env.press(("Right",), 100, "x >= 40")
    assert 40 <= link.x < 40 + 2 * env.game.action_repeat
    assert not env.press((), 5, "x >= 1000")
    assert env.press(("Right",), 3)


def test_press_every_taps_the_buttons_instead_of_holding_them(tmp_path):
    link = FakeLink()
    env = GameEnv(link, _game(tmp_path))
    env.reset(seed=0)
    start = link.x
    assert env.press(("Right",), 10, every=5)
    assert link.x - start == 2 * env.game.action_repeat * 2


class RunLink(FakeLink):
    """Ponte 3: a ação inteira e a RAM num pedido."""

    def __init__(self):
        super().__init__()
        self.runs = 0

    def run(self, segments, fields):
        self.runs += 1
        for buttons, repeat in segments:
            frame = FakeLink.step(self, buttons, repeat)
        return frame, self.read_memory(fields)

    def step(self, buttons, repeat=1):
        raise AssertionError("com run, o passo não usa step")


def test_one_request_per_action_gives_the_same_episode_as_step_and_read(tmp_path):
    game = _game(tmp_path)
    legacy, single = GameEnv(FakeLink(), game, max_steps=50), GameEnv(RunLink(), game, max_steps=50)
    legacy.reset(seed=0)
    single.reset(seed=0)
    for action in [1, 1, 0, 1, 1]:
        a, b = legacy.step(action), single.step(action)
        assert np.array_equal(a[0], b[0]) and a[1:4] == b[1:4]
        assert a[4]["signals"] == b[4]["signals"] and a[4]["emu_frame"] == b[4]["emu_frame"]
    assert single.link.runs == 5


def test_whoever_needs_every_frame_keeps_the_frame_by_frame_path(tmp_path):
    class Both(RunLink):
        step = FakeLink.step

    env = GameEnv(Both(), _game(tmp_path), max_steps=50)
    shown = []
    env.on_frame = lambda frame: shown.append(frame.emu_frame)
    env.reset(seed=0)
    env.step(1)
    assert env.link.runs == 0 and len(shown) == env.game.action_repeat
