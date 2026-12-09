"""Processo de um ambiente do treino com `--vec processes`: núcleo Snes9x, recompensas, observação e campanha num
processo só, falando com o treino por pipe. Não importa SB3 nem torch: é um processo destes por ambiente."""

from __future__ import annotations

import json
import signal
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any

import numpy as np

FRAME_MAX = 512 * 480 * 3


@dataclass(frozen=True)
class WorkerSpec:
    game_path: Path
    workdir: Path
    monitor: Path
    index: int
    backend: str = "snes9x"


class EpisodeMonitor:
    """O `episode` que o Monitor do SB3 põe no info do último passo, e o mesmo CSV."""

    def __init__(self, path: Path) -> None:
        self.t0 = time.time()
        self.reward, self.length = 0.0, 0
        self.file = path.open("w", encoding="utf-8", newline="\n")
        self.file.write("#" + json.dumps({"t_start": self.t0, "env_id": None}) + "\n" + "r,l,t,progress\n")
        self.file.flush()

    def start(self) -> None:
        self.reward, self.length = 0.0, 0

    def step(self, reward: float, done: bool, info: dict[str, Any]) -> None:
        self.reward += reward
        self.length += 1
        if not done:
            return
        episode = {"r": round(self.reward, 6), "l": self.length, "t": round(time.time() - self.t0, 6)}
        info["episode"] = episode
        self.file.write(f"{episode['r']},{episode['l']},{episode['t']},{info.get('progress', 0.0)}\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def _open(spec: WorkerSpec) -> tuple[Any, Any, list[dict[str, Any]]]:
    from snes_gym import campaign, statefiles
    from snes_gym import game as g
    from snes_gym.session import open_env

    statefiles.use(spec.backend)
    game = g.load(spec.game_path)
    inst, env = open_env(game, spec.workdir, hidden=True, backend=spec.backend, in_process=True)
    env.watch_definition(spec.game_path)
    events: list[dict[str, Any]] = []
    if game.campaign.levels:
        env.pool_fn = campaign.RoleStarts(game, spec.index)
        env.on_finish = lambda e: campaign.record_next_level(e, events.append)
        env.on_step = campaign.CheckpointRecorder(game, events.append)
    return inst, env, events


def _status(env: Any, frame: SharedMemory) -> dict[str, Any]:
    status: dict[str, Any] = {
        "role": getattr(env.pool_fn, "role_now", None),
        "badge": getattr(env.pool_fn, "badge", None),
        "shape": None,
    }
    if env.last_frame is not None:
        pixels = env.last_frame.pixels
        h, w = pixels.shape[:2]
        if h * w * 3 <= FRAME_MAX:
            np.ndarray((h, w, 3), np.uint8, frame.buf)[:] = pixels
            status["shape"] = (h, w)
    return status


def _drain(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = list(events)
    events.clear()
    return out


Opener = Callable[[WorkerSpec], tuple[Any, Any, list[dict[str, Any]]]]


def serve(conn: Connection, spec: WorkerSpec, frame_name: str, opener: Opener | None = None) -> None:
    from snes_gym.bridge.launcher import lower_priority
    from snes_gym.bridge.link import LinkError

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    lower_priority()
    try:
        inst, env, events = (opener or _open)(spec)
    except Exception as exc:
        conn.send(("error", False, f"{type(exc).__name__}: {exc}"))
        return
    frame = SharedMemory(name=frame_name)
    monitor = EpisodeMonitor(spec.monitor)
    conn.send(("ready", env.observation_space, env.action_space))
    try:
        while True:
            cmd, arg = conn.recv()
            if cmd == "close":
                break
            if cmd == "reset":
                obs, info = env.reset(seed=arg)
                monitor.start()
                conn.send(("ok", obs, info, _status(env, frame), _drain(events)))
                continue
            obs, reward, terminated, truncated, info = env.step(arg)
            done = bool(terminated or truncated)
            info["TimeLimit.truncated"] = bool(truncated and not terminated)
            monitor.step(float(reward), done, info)
            if done:
                info["terminal_observation"] = obs
                obs, _ = env.reset()
                monitor.start()
            conn.send(("ok", obs, float(reward), done, info, _status(env, frame), _drain(events)))
    except (EOFError, BrokenPipeError):
        pass
    except LinkError as exc:
        conn.send(("error", True, f"{type(exc).__name__}: {exc}"))
    except Exception:
        conn.send(("error", False, traceback.format_exc()))
    finally:
        monitor.close()
        frame.close()
        inst.stop()
