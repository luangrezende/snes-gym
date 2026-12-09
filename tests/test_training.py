import os
import threading
import time

import numpy as np
import pytest

from snes_gym.paths import runs_dir
from tests.test_live import game_with_rival

gym = pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")


def checkpoint(run, steps, age_s):
    path = runs_dir() / run / "checkpoints" / f"model_{steps}_steps.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"modelo")
    then = time.time() - age_s
    os.utime(path, (then, then))
    return path


def telemetry(run, age_s):
    live = runs_dir() / run / "live.json"
    live.write_text("{}", encoding="utf-8")
    then = time.time() - age_s
    os.utime(live, (then, then))


def test_watch_follows_the_newest_checkpoint_of_the_running_training(tmp_path):
    from snes_gym.training.rival import watch_model

    game = game_with_rival(tmp_path, {"finished": False, "progress": 300})
    checkpoint("test-a", 50_000, age_s=300)
    newest = checkpoint("test-a", 100_000, age_s=60)
    telemetry("test-a", age_s=1)

    assert watch_model(game) == newest


def test_watch_skips_a_checkpoint_still_being_written(tmp_path):
    from snes_gym.training.rival import watch_model

    game = game_with_rival(tmp_path, {"finished": False, "progress": 300})
    done = checkpoint("test-a", 50_000, age_s=60)
    checkpoint("test-a", 100_000, age_s=0)
    telemetry("test-a", age_s=1)

    assert watch_model(game) == done


def test_watch_uses_the_rival_when_no_training_is_running(tmp_path):
    from snes_gym.training.rival import champion_model, watch_model

    game = game_with_rival(tmp_path, {"finished": False, "progress": 300})
    checkpoint("test-old", 900_000, age_s=60)
    telemetry("test-old", age_s=3600)

    assert watch_model(game) == champion_model(game)


def test_live_and_watch_sample_actions_by_the_policy_probabilities():
    from snes_gym.training.telemetry import sample_action

    rng = np.random.default_rng(0)
    picks = np.bincount([sample_action([0.7, 0.3, 0.0], rng) for _ in range(4000)], minlength=3)

    assert picks[2] == 0
    assert 0.66 < picks[0] / 4000 < 0.74


def test_rival_measured_by_the_old_method_is_measured_again_before_the_comparison(tmp_path, monkeypatch):
    import json

    from snes_gym.training import rival

    game = game_with_rival(tmp_path, {"finished": False, "progress": 3584, "steps": 445, "penalty_steps": 0})
    candidate = tmp_path / "candidate.zip"
    candidate.write_bytes(b"novo")
    measured = {
        str(candidate): rival.Metrics(False, 3000.0, 400, 0),
        str(rival.rival_dir(game) / "champion.zip"): rival.Metrics(False, 2500.0, 300, 0),
    }
    monkeypatch.setattr(rival, "evaluate", lambda _game, path: measured[path])

    verdict = rival.consider(game, str(candidate), source="run/candidate.zip")

    assert verdict["champion_before"]["progress"] == 2500.0
    assert verdict["promoted"]
    stored = json.loads((rival.rival_dir(game) / "champion.json").read_text(encoding="utf-8"))
    assert stored["method"] == rival.METHOD
    assert stored["metrics"]["progress"] == 3000.0


class SlowEnv(gym.Env):
    """Infra, sem emulador: cada passo espera como o EmuHawk e anota quantos passos correm ao mesmo tempo."""

    observation_space = gym.spaces.Box(0, 255, (2,), np.uint8)
    action_space = gym.spaces.Discrete(2)
    running = 0
    peak = 0
    lock = threading.Lock()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros(2, np.uint8), {}

    def step(self, action):
        with SlowEnv.lock:
            SlowEnv.running += 1
            SlowEnv.peak = max(SlowEnv.peak, SlowEnv.running)
        time.sleep(0.05)
        with SlowEnv.lock:
            SlowEnv.running -= 1
        self.t += 1
        return np.full(2, self.t, np.uint8), float(action), self.t >= 2, False, {}


def test_threaded_vec_env_steps_all_emulators_at_once_and_resets_finished_ones():
    from snes_gym.training.vec import ThreadedVecEnv

    vec = ThreadedVecEnv([SlowEnv for _ in range(4)])
    vec.reset()
    vec.step(np.array([1, 0, 1, 0]))
    obs, rewards, dones, infos = vec.step(np.array([1, 1, 1, 1]))
    vec.close()

    assert SlowEnv.peak == 4
    assert rewards.tolist() == [1.0, 1.0, 1.0, 1.0]
    assert dones.all()
    assert (obs == 0).all()
    assert all((info["terminal_observation"] == 2).all() for info in infos)


class HangingEnv(SlowEnv):
    """Infra, sem emulador: o primeiro passo falha como um EmuHawk que parou de responder."""

    def __init__(self):
        self.hung = True

    def step(self, action):
        from snes_gym.bridge.link import LinkError

        if self.hung:
            raise LinkError("timeout esperando o Lua")
        return super().step(action)


def test_emulator_that_stops_answering_is_reopened_and_training_goes_on():
    from snes_gym.training.vec import ThreadedVecEnv

    envs = [HangingEnv(), SlowEnv()]
    reopened = []

    def recover(i, error):
        reopened.append((i, error))
        envs[i].hung = False

    vec = ThreadedVecEnv([lambda e=e: e for e in envs], recover=recover)
    vec.reset()
    _, rewards, dones, infos = vec.step(np.array([1, 1]))
    _, rewards2, _, _ = vec.step(np.array([1, 1]))
    vec.close()

    assert reopened == [(0, "LinkError: timeout esperando o Lua")]
    assert dones.tolist() == [True, False]
    assert infos[0]["TimeLimit.truncated"] and infos[0]["emulator_restart"]
    assert rewards[0] == 0.0 and rewards2[0] == 1.0
    assert vec.restarts == 1


def judged_game(tmp_path, monkeypatch):
    from snes_gym.training import rival

    game = game_with_rival(tmp_path, {"finished": False, "progress": 300})
    seen = []

    def consider(_game, path, source):
        seen.append(source)
        return {"model": path, "candidate": {"progress": 1.0}, "champion_before": None, "promoted": False}

    monkeypatch.setattr(rival, "consider", consider)
    return game, seen


def test_judge_evaluates_each_finished_checkpoint_once_in_training_order(tmp_path, monkeypatch):
    from snes_gym.training.judge import CheckpointJudge

    game, seen = judged_game(tmp_path, monkeypatch)
    checkpoint("test-a", 100_000, age_s=60)
    checkpoint("test-a", 50_000, age_s=120)
    checkpoint("test-a", 150_000, age_s=0)
    judge = CheckpointJudge(game, runs_dir() / "test-a")

    judge.judge_ready()
    judge.judge_ready()

    assert seen == ["test-a/model_50000_steps.zip", "test-a/model_100000_steps.zip"]


def test_end_of_training_reuses_what_the_judge_already_decided(tmp_path, monkeypatch):
    from snes_gym.training import rival
    from snes_gym.training.judge import CheckpointJudge

    game, seen = judged_game(tmp_path, monkeypatch)
    checkpoint("test-a", 50_000, age_s=60)
    run = runs_dir() / "test-a"
    CheckpointJudge(game, run).judge_ready()
    checkpoint("test-a", 100_000, age_s=60)
    (run / "model.zip").write_bytes(b"modelo")

    report = rival.promote_run(game, run)

    assert seen == ["test-a/model_50000_steps.zip", "test-a/model.zip", "test-a/model_100000_steps.zip"]
    assert len(report["promotion"]) == 3


def test_training_shares_the_screen_of_every_emulator_with_the_live(tmp_path):
    from types import SimpleNamespace

    from snes_gym.bridge.link import Frame
    from snes_gym.training.screens import ScreenReader
    from snes_gym.training.telemetry import TelemetryCallback

    class Screen:
        game = SimpleNamespace(id="test-telinhas")

        def __init__(self, shade):
            self.last_frame = Frame(np.full((224, 256, 3), shade, np.uint8), 1, False)

    callback = TelemetryCallback(tmp_path, Screen(10), envs=[Screen(10), Screen(200)])
    reader = ScreenReader("test-telinhas")
    try:
        assert ScreenReader("test-sem-treino").read() is None
        assert callback.screens.write([e.last_frame.pixels for e in callback.envs])
        seq, frames = reader.read()
        assert seq % 2 == 0 and frames.shape == (2, 224, 256, 3) and int(frames[1, 0, 0, 0]) == 200
        assert reader.read(after=seq) is None
    finally:
        reader.close()
        callback._on_training_end()


def test_live_drops_the_screens_of_a_training_that_stopped_writing(tmp_path):
    import struct

    from snes_gym.training import screens

    writer = screens.ScreenWriter("test-parado")
    reader = screens.ScreenReader("test-parado")
    try:
        writer.write([np.zeros((224, 256, 3), np.uint8)])
        assert reader.read() is not None
        stamp_at = screens.HEADER.size - struct.calcsize("<d")
        struct.pack_into("<d", writer._shm.buf, stamp_at, 0.0)
        assert reader.read() is None
    finally:
        reader.close()
        writer.close()


@pytest.mark.parametrize("count, height, width", [(0, 224, 256), (2, 0, 0), (99, 224, 256)])
def test_live_skips_a_screens_header_that_is_still_being_written(count, height, width):
    import time

    from snes_gym.training import screens

    writer = screens.ScreenWriter("test-meio-escrito")
    reader = screens.ScreenReader("test-meio-escrito")
    try:
        writer.write([np.zeros((224, 256, 3), np.uint8)] * 2)
        screens.HEADER.pack_into(writer._shm.buf, 0, screens.MAGIC, count, height, width, 2, time.time())
        assert reader.read() is None
    finally:
        reader.close()
        writer.close()


def test_new_training_takes_over_the_screens_a_finished_training_left_behind(monkeypatch):
    from multiprocessing import shared_memory

    from snes_gym.training import screens

    old = screens.ScreenWriter("test-herdado")
    old.write([np.zeros((224, 256, 3), np.uint8)] * 2)
    held = shared_memory.SharedMemory(name=old.name, create=False)
    old._shm.close()
    old._shm = None
    monkeypatch.setattr(screens, "STALE_S", -1.0)
    new = screens.ScreenWriter("test-herdado")
    reader = screens.ScreenReader("test-herdado")
    try:
        assert new.write([np.full((224, 256, 3), 7, np.uint8)] * 3)
        assert not new.disabled
        monkeypatch.setattr(screens, "STALE_S", 2.0)
        found = reader.read()
        assert found is not None and found[1].shape[0] == 3 and int(found[1][2, 0, 0, 0]) == 7
    finally:
        reader.close()
        new.close()
        held.close()


class _Line(gym.Env):
    def __init__(self, actions):
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.action_space = gym.spaces.Discrete(actions)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(4, np.float32), {}

    def step(self, action):
        return np.zeros(4, np.float32), 0.0, True, False, {}


class _Pixels(gym.Env):
    def __init__(self, channels=4):
        self.observation_space = gym.spaces.Box(0, 255, (channels, 84, 96), np.uint8)
        self.action_space = gym.spaces.Discrete(3)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, np.uint8), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, np.uint8), 0.0, True, False, {}


def test_attention_lights_up_where_the_bright_object_is_in_the_frame():
    import torch as th
    from stable_baselines3 import PPO

    from snes_gym.training.telemetry import attention_map

    model = PPO("CnnPolicy", _Pixels(), n_steps=8, batch_size=8, device="cpu")
    with th.no_grad():
        for layer in model.policy.features_extractor.cnn:
            if isinstance(layer, th.nn.Conv2d):
                layer.weight.fill_(0.01)
                layer.bias.zero_()
    obs = np.zeros((4, 84, 96), np.uint8)
    obs[:, 60:76, 70:90] = 255

    heat = attention_map(model, obs)

    assert heat.shape == (7, 8)
    assert heat.min() >= 0.0 and heat.max() == pytest.approx(1.0)
    row, col = np.unravel_index(heat.argmax(), heat.shape)
    assert row >= 4 and col >= 5


def test_network_view_keeps_the_chosen_action_and_weighs_each_link_between_minus_one_and_one():
    from stable_baselines3 import PPO

    from snes_gym.training.telemetry import NetworkView

    model = PPO("CnnPolicy", _Pixels(), n_steps=8, batch_size=8, device="cpu")
    obs = np.random.default_rng(0).integers(0, 255, (4, 84, 96), dtype=np.uint8)
    view = NetworkView(inputs=3, hidden=5, outputs=2)

    net = view(model, obs, [0.6, 0.3, 0.1], 2, ["a", "b", "c"])

    assert [o["label"] for o in net["outputs"]] == ["a", "c"] and net["outputs"][1]["chosen"]
    assert len(net["inputs"]) == 3 and len(net["hidden"]) == 5
    assert np.shape(net["to_hidden"]) == (3, 5) and np.shape(net["to_output"]) == (5, 2)
    links = np.abs(np.concatenate([np.ravel(net["to_hidden"]), np.ravel(net["to_output"])]))
    assert links.max() <= 1.0 and links.max() > 0


def test_network_view_keeps_the_same_neurons_while_the_screen_stays_the_same():
    from stable_baselines3 import PPO

    from snes_gym.training.telemetry import NetworkView

    model = PPO("CnnPolicy", _Pixels(), n_steps=8, batch_size=8, device="cpu")
    obs = np.random.default_rng(1).integers(0, 255, (4, 84, 96), dtype=np.uint8)
    view = NetworkView()

    first = view(model, obs, [0.5, 0.3, 0.2], 0, ["a", "b", "c"])
    again = view(model, obs, [0.5, 0.3, 0.2], 0, ["a", "b", "c"])

    assert first == again


def test_new_action_at_the_end_keeps_what_the_model_learned_and_starts_with_an_average_chance(tmp_path):
    import torch as th
    from stable_baselines3 import PPO

    from snes_gym.training.widen import widen_actions

    model = PPO("MlpPolicy", _Line(3), n_steps=8, batch_size=8, device="cpu")
    obs = th.zeros((1, 4))
    before = model.policy.get_distribution(obs).distribution.logits.detach()
    assert widen_actions(model, 4)
    after = model.policy.get_distribution(obs).distribution.logits.detach()
    assert th.allclose(after[0, :3] - after[0, :3].logsumexp(0), before[0], atol=1e-5)
    assert after.shape[1] == 4 and 0.1 < float(after[0].softmax(0)[3]) < 0.5
    model.save(tmp_path / "alargado.zip")
    loaded = PPO.load(tmp_path / "alargado.zip", env=_Line(4), device="cpu")
    loaded.learn(16)
    assert loaded.action_space.n == 4


def _color_and_gray_stacks(seed=0):
    from snes_gym.training.widen import GRAY_WEIGHTS

    rgb = np.random.default_rng(seed).integers(0, 256, (4, 84, 96, 3), dtype=np.uint8)
    color = np.concatenate([f.transpose(2, 0, 1) for f in rgb])
    gray = (rgb.astype(np.float32) @ np.array(GRAY_WEIGHTS, np.float32)).astype(np.float32)
    return color, gray


def test_gray_model_given_color_frames_decides_as_it_did_on_the_gray_ones(tmp_path):
    import torch as th
    from stable_baselines3 import PPO

    from snes_gym.training.widen import widen_colors

    model = PPO("CnnPolicy", _Pixels(4), n_steps=8, batch_size=8, device="cpu")
    color, gray = _color_and_gray_stacks()

    def outputs(obs):
        tensor, _ = model.policy.obs_to_tensor(obs)
        with th.no_grad():
            return model.policy.get_distribution(tensor).distribution.logits, model.policy.predict_values(
                tensor
            )

    logits, value = outputs(gray)
    assert widen_colors(model, 12)
    wide_logits, wide_value = outputs(color)
    assert th.allclose(wide_logits, logits, atol=1e-4)
    assert th.allclose(wide_value, value, atol=1e-4)
    model.save(tmp_path / "cor.zip")
    loaded = PPO.load(tmp_path / "cor.zip", env=_Pixels(12), device="cpu")
    loaded.learn(16)
    assert loaded.observation_space.shape == (12, 84, 96)


def test_color_model_is_not_narrowed_back_to_gray():
    from stable_baselines3 import PPO

    from snes_gym.game import GameError
    from snes_gym.training.widen import widen_colors

    model = PPO("CnnPolicy", _Pixels(12), n_steps=8, batch_size=8, device="cpu")
    with pytest.raises(GameError, match="cinza"):
        widen_colors(model, 4)


def test_gray_model_loaded_for_a_color_game_plays_with_color_frames(tmp_path):
    from stable_baselines3 import PPO

    from snes_gym.training.widen import load_policy

    PPO("CnnPolicy", _Pixels(4), n_steps=8, batch_size=8, device="cpu").save(tmp_path / "cinza.zip")
    model = load_policy(str(tmp_path / "cinza.zip"), 3, channels=12)
    color, _ = _color_and_gray_stacks()
    action, _ = model.predict(color)
    assert 0 <= int(action) < 3


def test_action_removed_from_the_middle_is_refused():
    from stable_baselines3 import PPO

    from snes_gym.game import GameError
    from snes_gym.training.widen import widen_actions

    model = PPO("MlpPolicy", _Line(3), n_steps=8, batch_size=8, device="cpu")
    with pytest.raises(GameError, match="fim da lista"):
        widen_actions(model, 2)


def test_model_from_before_the_new_action_plays_as_it_learned_outside_training(tmp_path):
    import torch as th
    from stable_baselines3 import PPO

    from snes_gym.training.widen import load_policy

    PPO("MlpPolicy", _Line(3), n_steps=8, batch_size=8, device="cpu").save(tmp_path / "antigo.zip")
    model = load_policy(str(tmp_path / "antigo.zip"), 4)
    probs = model.policy.get_distribution(th.zeros((1, 4), device=model.device)).distribution.probs[0]
    assert probs.shape[0] == 4 and float(probs[3]) < 1e-6


def test_new_training_refuses_the_folder_of_an_earlier_run(tmp_path):
    from snes_gym.game import GameError
    from snes_gym.training.train import TrainConfig, train

    game = game_with_rival(tmp_path)
    old = runs_dir() / f"{game.id}-live1"
    (old / "checkpoints").mkdir(parents=True)
    (old / "meta.json").write_text("{}", encoding="utf-8")

    with pytest.raises(GameError, match="já existe"):
        train(game, TrainConfig(minutes=1, tag="live1"))
    assert (old / "meta.json").read_text(encoding="utf-8") == "{}"


def test_resumed_training_explores_with_the_entropy_weight_of_this_run_not_the_saved_one():
    from snes_gym.training.train import TrainConfig, resume_overrides

    overrides = resume_overrides(TrainConfig(minutes=1, ent_coef=0.02, learning_rate=3e-4))

    assert overrides["ent_coef"] == 0.02
    assert overrides["learning_rate"] == 3e-4


def test_resumed_training_updates_every_n_steps_of_this_run_not_the_saved_one():
    from snes_gym.training.train import TrainConfig, resume_overrides

    assert resume_overrides(TrainConfig(minutes=1, n_steps=512))["n_steps"] == 512


def test_resumed_training_uses_the_batch_size_of_this_run_not_the_saved_one():
    from snes_gym.training.train import TrainConfig, resume_overrides

    assert resume_overrides(TrainConfig(minutes=1, batch_size=512))["batch_size"] == 512


def test_model_without_personas_plays_the_same_with_their_planes_until_training_uses_them(tmp_path):
    import torch as th
    from stable_baselines3 import PPO

    from snes_gym.training.widen import widen_inputs

    model = PPO("CnnPolicy", _Pixels(12), n_steps=8, batch_size=8, device="cpu")
    frames = np.random.default_rng(1).integers(0, 255, (12, 84, 96), dtype=np.uint8)
    lit = np.concatenate((frames, np.full((1, 84, 96), 255, np.uint8), np.zeros((1, 84, 96), np.uint8)))

    def logits(obs):
        tensor, _ = model.policy.obs_to_tensor(obs)
        with th.no_grad():
            return model.policy.get_distribution(tensor).distribution.logits

    before = logits(frames)
    assert widen_inputs(model, 12, 2)
    assert th.allclose(logits(lit), before, atol=1e-5)
    model.save(tmp_path / "personas.zip")
    loaded = PPO.load(tmp_path / "personas.zip", env=_Pixels(14), device="cpu")
    loaded.learn(16)
    assert not widen_inputs(loaded, 12, 2)


def test_persona_can_only_be_added_at_the_end_of_the_list():
    from stable_baselines3 import PPO

    from snes_gym.game import GameError
    from snes_gym.training.widen import widen_inputs

    model = PPO("CnnPolicy", _Pixels(14), n_steps=8, batch_size=8, device="cpu")
    with pytest.raises(GameError, match="personalidade"):
        widen_inputs(model, 12, 1)


def test_bigger_frame_stack_keeps_playing_the_same_with_older_frames_in_front_until_training_uses_them():
    import numpy as np
    import torch as th
    from stable_baselines3 import PPO

    from snes_gym.training.widen import widen_inputs

    model = PPO("CnnPolicy", _Pixels(14), n_steps=8, batch_size=8, device="cpu")
    rng = np.random.default_rng(2)
    recent = rng.integers(0, 255, (12, 84, 96), dtype=np.uint8)
    personas = np.stack([np.full((84, 96), 255, np.uint8), np.zeros((84, 96), np.uint8)])
    older = rng.integers(0, 255, (12, 84, 96), dtype=np.uint8)

    def logits(obs):
        tensor, _ = model.policy.obs_to_tensor(obs)
        with th.no_grad():
            return model.policy.get_distribution(tensor).distribution.logits

    before = logits(np.concatenate((recent, personas)))
    assert widen_inputs(model, 24, 2)
    assert th.allclose(logits(np.concatenate((older, recent, personas))), before, atol=1e-5)


def test_frame_stack_and_personas_cannot_change_together():
    from stable_baselines3 import PPO

    from snes_gym.game import GameError
    from snes_gym.training.widen import widen_inputs

    model = PPO("CnnPolicy", _Pixels(14), n_steps=8, batch_size=8, device="cpu")
    with pytest.raises(GameError, match="pilha"):
        widen_inputs(model, 24, 3)


def test_resume_takes_the_discount_of_this_training():
    from snes_gym.training.train import TrainConfig, resume_overrides

    assert resume_overrides(TrainConfig(minutes=1, gamma=0.995))["gamma"] == 0.995


def test_each_update_line_says_how_long_collecting_and_updating_took_and_how_many_epochs_the_kl_let_run(
    tmp_path,
):
    import json
    from types import SimpleNamespace

    from snes_gym.training.telemetry import TelemetryCallback

    env = SimpleNamespace(game=SimpleNamespace(id="test-tempos"), last_frame=None)
    callback = TelemetryCallback(tmp_path, env)
    logged: dict[str, float] = {}
    callback.model = SimpleNamespace(num_timesteps=0, logger=SimpleNamespace(name_to_value=logged))
    try:
        for n_updates in (None, 2.0, 3.0, 7.0):
            callback._on_rollout_start()
            if n_updates is not None:
                logged.update({"train/n_updates": n_updates, "train/approx_kl": 0.01})
            callback._on_rollout_end()
        lines = [json.loads(x) for x in (tmp_path / "updates.jsonl").read_text(encoding="utf-8").splitlines()]
    finally:
        callback._on_training_end()
    assert [x.get("epochs_run") for x in lines] == [None, 1.0, 4.0]
    assert all("collect_s" in x and "update_s" in x for x in lines)
