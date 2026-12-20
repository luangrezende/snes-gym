"""Ambientes em processos próprios (`--vec processes`) com um ambiente falso (mock de infraestrutura, sem emulador):
o que volta pelo pipe, a tela compartilhada, os eventos da campanha e o processo que cai."""

import os

import gymnasium as gym
import numpy as np
import pytest

from snes_gym import game as g
from snes_gym.bridge.link import Frame
from snes_gym.retro.local import connect
from snes_gym.training.envworker import WorkerSpec
from tests.conftest import make_raw
from tests.test_retro_host import FakeCore


class FakeEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (2, 4, 4), np.uint8)
    action_space = gym.spaces.Discrete(3)

    def __init__(self, index: int) -> None:
        self.index, self.t = index, 0
        self.pool_fn = type("Role", (), {"role_now": f"papel-{index}", "badge": {"id": f"p{index}"}})()
        self.last_frame: Frame | None = None

    def _obs(self) -> np.ndarray:
        self.last_frame = Frame(np.full((3, 5, 3), self.t, np.uint8), self.t, False)
        return np.full((2, 4, 4), self.t, np.uint8)

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return self._obs(), {"start": "largada"}

    def step(self, action):
        if action == 2:
            raise ValueError("ação proibida")
        if action == 1 and self.index == 1:
            os._exit(3)
        self.t += 1
        return self._obs(), 1.0, self.t >= 3, False, {"progress": float(self.t)}


class Closer:
    def stop(self) -> None:
        pass


def fake_opener(spec: WorkerSpec):
    events: list[dict] = []
    env = FakeEnv(spec.index)
    original = env.step

    def step(action):
        result = original(action)
        if result[2]:
            events.append({"event": "level", "env": spec.index})
        return result

    env.step = step
    return Closer(), env, events


@pytest.fixture
def vec(tmp_path):
    pytest.importorskip("stable_baselines3")
    from snes_gym.training.procvec import ProcessVecEnv

    path = tmp_path / "game.json"
    g.write_json_atomic(path, make_raw())
    game = g.load(path)
    specs = [WorkerSpec(game.path, tmp_path / f"w{i}", tmp_path / f"m{i}.monitor.csv", i) for i in range(2)]
    events, restarts = [], []
    v = ProcessVecEnv(
        specs, game, on_events=events.append, on_restart=lambda i, e: restarts.append(i), opener=fake_opener
    )
    yield v, events, restarts
    v.close()


def test_steps_come_back_stacked_with_episode_info_screen_role_and_campaign_events(vec):
    v, events, _ = vec
    obs = v.reset()
    assert obs.shape == (2, 2, 4, 4) and v.views[0].pool_fn.role_now == "papel-0"
    for _ in range(3):
        v.step_async(np.array([0, 0]))
        obs, rewards, dones, infos = v.step_wait()
    assert dones.tolist() == [True, True] and rewards.tolist() == [1.0, 1.0]
    assert infos[0]["episode"]["l"] == 3 and infos[0]["episode"]["r"] == 3.0
    assert infos[0]["terminal_observation"][0, 0, 0] == 3 and obs[0, 0, 0, 0] == 0
    assert v.episodes == 2 and {e["env"] for e in events} == {0, 1}
    frame = v.views[1].last_frame
    assert frame is not None and frame.pixels.shape == (3, 5, 3) and int(frame.pixels[0, 0, 0]) == 0
    assert v.views[1].pool_fn.badge == {"id": "p1"}


def test_a_process_that_dies_is_reopened_and_its_episode_ends_truncated(vec):
    v, _, restarts = vec
    v.reset()
    v.step_async(np.array([0, 1]))
    _, rewards, dones, infos = v.step_wait()
    assert dones.tolist() == [False, True] and rewards[1] == 0.0
    assert infos[1]["TimeLimit.truncated"] and "emulator_restart" in infos[1]
    assert restarts == [1] and v.restarts == 1
    v.step_async(np.array([0, 0]))
    _, _, dones, _ = v.step_wait()
    assert dones.tolist() == [False, False]


def test_an_error_inside_the_game_stops_training_instead_of_hiding(vec):
    v, _, _ = vec
    v.reset()
    v.step_async(np.array([2, 0]))
    with pytest.raises(RuntimeError, match="ação proibida"):
        v.step_wait()


def test_the_in_process_link_speaks_the_same_protocol_as_the_host():
    core = FakeCore()
    link = connect(core, 1, "abc")
    assert link.hello is not None and link.hello.rom_hash == "abc" and link.supports_run
    frame, values = link.run([({"B": True}, 4)], [("WRAM", 0x10, "u8")])
    assert values == [4.0] and frame.pixels.shape == (224, 256, 3) and core.frame_count == 4
    link.close()
    with pytest.raises(RuntimeError):
        link.step({}, 1)
