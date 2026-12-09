"""Ambientes do treino em processos próprios (`--vec processes`). Com threads, o Python de cada passo (recompensas,
observação, campanha) roda em fila no GIL do treino; aqui cada processo faz o seu e o treino só junta os resultados.

A telemetria lê cada ambiente por um `EnvView`: definição relida neste processo, papel e persona que o processo manda a
cada passo e a tela numa memória compartilhada (sem cópia pelo pipe)."""

from __future__ import annotations

import contextlib
import multiprocessing as mp
from collections.abc import Callable, Sequence
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace
from typing import Any

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from snes_gym import game as g
from snes_gym.bridge.launcher import _kill_with_parent
from snes_gym.bridge.link import Frame
from snes_gym.env import LiveRewards
from snes_gym.game import GameError
from snes_gym.training.envworker import FRAME_MAX, Opener, WorkerSpec, serve

READY_TIMEOUT_S = 180.0


class WorkerDied(RuntimeError):
    pass


class EnvView:
    def __init__(self, owner: ProcessVecEnv, frame: SharedMemory) -> None:
        self._owner, self._frame = owner, frame
        self.pool_fn = SimpleNamespace(role_now=None, badge=None)
        self.shape: tuple[int, int] | None = None

    @property
    def game(self) -> g.GameDefinition:
        return self._owner.game

    @property
    def live(self) -> LiveRewards:
        return self._owner.live

    @property
    def last_frame(self) -> Frame | None:
        if self.shape is None:
            return None
        h, w = self.shape
        return Frame(np.ndarray((h, w, 3), np.uint8, self._frame.buf), 0, False)

    def update(self, status: dict[str, Any]) -> None:
        self.pool_fn.role_now, self.pool_fn.badge = status["role"], status["badge"]
        if status["shape"] is not None:
            self.shape = tuple(status["shape"])


class ProcessVecEnv(VecEnv):
    def __init__(
        self,
        specs: Sequence[WorkerSpec],
        game: g.GameDefinition,
        on_events: Callable[[dict[str, Any]], None] | None = None,
        on_restart: Callable[[int, str], None] | None = None,
        opener: Opener | None = None,
    ) -> None:
        assert game.path is not None
        self.specs = list(specs)
        self.game = game
        self.on_events, self.on_restart, self.opener = on_events, on_restart, opener
        self.restarts = 0
        self.episodes = 0
        n = len(self.specs)
        self._ctx = mp.get_context("spawn")
        self._frames = [SharedMemory(create=True, size=FRAME_MAX) for _ in range(n)]
        self._procs: list[Any] = [None] * n
        self._conns: list[Any] = [None] * n
        self._jobs: list[Any] = [None] * n
        self._actions = np.zeros(n, dtype=np.int64)
        try:
            for i in range(n):
                self._spawn(i)
            spaces = [self._ready(i) for i in range(n)]
        except BaseException:
            self.close()
            raise
        self.views = [EnvView(self, f) for f in self._frames]
        self.live = LiveRewards(game.path, self._apply)
        super().__init__(n, *spaces[0])

    def _apply(self, definition: g.GameDefinition) -> None:
        self.game.signals = definition.signals
        self.game.rewards = definition.rewards
        self.game.campaign = definition.campaign
        self.game.personas = definition.personas

    def _spawn(self, i: int) -> None:
        parent, child = self._ctx.Pipe()
        proc = self._ctx.Process(
            target=serve,
            args=(child, self.specs[i], self._frames[i].name, self.opener),
            daemon=True,
            name=f"snes-gym-env-{i}",
        )
        proc.start()
        child.close()
        self._procs[i], self._conns[i] = proc, parent
        self._jobs[i] = _kill_with_parent(SimpleNamespace(_handle=proc.sentinel))  # type: ignore[arg-type]

    def _ready(self, i: int) -> tuple[Any, Any]:
        conn = self._conns[i]
        if not conn.poll(READY_TIMEOUT_S):
            raise GameError(f"o ambiente {i} não abriu em {READY_TIMEOUT_S:.0f} s")
        try:
            reply = conn.recv()
        except (EOFError, OSError) as exc:
            raise GameError(f"o ambiente {i} morreu ao abrir: {exc}") from exc
        if reply[0] != "ready":
            raise GameError(f"o ambiente {i} não abriu: {reply[2]}")
        return reply[1], reply[2]

    def _receive(self, i: int) -> tuple[Any, ...]:
        try:
            reply = self._conns[i].recv()
        except (EOFError, OSError) as exc:
            raise WorkerDied(f"processo do ambiente {i} caiu: {type(exc).__name__}") from exc
        if reply[0] == "error":
            if reply[1]:
                raise WorkerDied(reply[2])
            raise RuntimeError(f"ambiente {i}: {reply[2]}")
        return reply[1:]

    def _restart(self, i: int, error: str) -> tuple[Any, ...]:
        self._stop(i)
        self._spawn(i)
        self._ready(i)
        self.restarts += 1
        if self.on_restart is not None:
            self.on_restart(i, error)
        self._conns[i].send(("reset", None))
        obs, _info, status, events = self._receive(i)
        info = {"TimeLimit.truncated": True, "terminal_observation": obs, "emulator_restart": error}
        return obs, 0.0, True, info, status, events

    def _stop(self, i: int) -> None:
        proc, conn = self._procs[i], self._conns[i]
        if conn is not None:
            with contextlib.suppress(OSError, ValueError):
                conn.send(("close", None))
            conn.close()
        if proc is not None:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
        if self._jobs[i] is not None:
            import ctypes

            ctypes.WinDLL("kernel32").CloseHandle(self._jobs[i])
        self._procs[i] = self._conns[i] = self._jobs[i] = None

    def _deliver(self, i: int, status: dict[str, Any], events: list[dict[str, Any]]) -> None:
        self.views[i].update(status)
        if self.on_events is not None:
            for event in events:
                self.on_events(event)

    def reset(self) -> Any:
        for i in range(self.num_envs):
            self._conns[i].send(("reset", self._seeds[i]))
        observations = []
        for i in range(self.num_envs):
            obs, self.reset_infos[i], status, events = self._receive(i)
            self._deliver(i, status, events)
            observations.append(obs)
        self._reset_seeds()
        self._reset_options()
        return np.stack(observations)

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions).reshape(self.num_envs, -1)[:, 0]
        self._sent = [True] * self.num_envs
        for i, action in enumerate(self._actions):
            try:
                self._conns[i].send(("step", int(action)))
            except (OSError, ValueError):
                self._sent[i] = False

    def step_wait(self) -> Any:
        self.live.poll()
        observations, rewards, dones, infos = [], [], [], []
        for i in range(self.num_envs):
            try:
                if not self._sent[i]:
                    raise WorkerDied(f"processo do ambiente {i} não recebeu a ação")
                obs, reward, done, info, status, events = self._receive(i)
            except WorkerDied as exc:
                obs, reward, done, info, status, events = self._restart(i, str(exc))
            self._deliver(i, status, events)
            if "episode" in info:
                self.episodes += 1
            observations.append(obs)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)
        return np.stack(observations), np.array(rewards, np.float32), np.array(dones, bool), infos

    def close(self) -> None:
        for i in range(len(self._procs)):
            self._stop(i)
        for frame in self._frames:
            with contextlib.suppress(BufferError):
                frame.close()
            frame.unlink()
        self._frames = []

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        if attr_name == "render_mode":
            return [None] * len(self._get_indices(indices))
        raise AttributeError(f"{attr_name} fica no processo do ambiente")

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        raise AttributeError(f"{attr_name} fica no processo do ambiente")

    def env_method(self, method_name: str, *args: Any, indices: Any = None, **kwargs: Any) -> list[Any]:
        raise AttributeError(f"{method_name} roda só no processo do ambiente")

    def env_is_wrapped(self, wrapper_class: type, indices: Any = None) -> list[bool]:
        return [False] * len(self._get_indices(indices))

    def _get_indices(self, indices: Any) -> list[int]:
        if indices is None:
            return list(range(len(self._procs)))
        return [indices] if isinstance(indices, int) else list(indices)
