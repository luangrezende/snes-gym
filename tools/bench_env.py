"""Mede onde vai o tempo de cada passo do ambiente real (EmuHawk), sem treinar: emulação com e sem tela, leitura da
RAM, PNG, pré-processamento, sinais e recompensa; depois a vazão com 1, 2, 4, 8... ambientes em threads, como o treino.

    uv run python tools/bench_env.py sf2t --state sf2t-11-sagat.State --envs 1,2,4,8 --steps 600 --out bench.json

As ações são sorteadas de um gerador com semente fixa por ambiente: mesma sequência em toda rodada. CPU da máquina
inteira vem do GetSystemTimes; a do processo Python, do process_time."""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import functools
import json
import platform
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from snes_gym.bridge import launcher
from snes_gym.bridge import link as link_module
from snes_gym.env import GameEnv
from snes_gym.game import GameDefinition, load_game
from snes_gym.session import open_env


class Timings:
    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = defaultdict(list)

    def add(self, key: str, seconds: float) -> None:
        self.samples[key].append(seconds * 1000)

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for key, values in sorted(self.samples.items()):
            a = np.asarray(values)
            out[key] = {
                "n": len(a),
                "mean_ms": round(float(a.mean()), 3),
                "p50_ms": round(float(np.percentile(a, 50)), 3),
                "p95_ms": round(float(np.percentile(a, 95)), 3),
                "total_s": round(float(a.sum()) / 1000, 3),
            }
        return out


def timed(timings: Timings, key: str, fn: Any) -> Any:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            timings.add(key, time.perf_counter() - start)

    return wrapper


def instrument(env: GameEnv, timings: Timings) -> None:
    """Rodadas seguidas reusam os ambientes: embrulha sempre os originais, nunca o embrulho anterior."""
    link = env.link
    originals = env.__dict__.setdefault(
        "_bench_originals",
        (link._request, link._read_frame, env._observe, env.engine.step, env._stack.push),
    )
    request, read_frame, observe, engine_step, push = originals

    def by_op(build: Any) -> Any:
        op = build(0).split(" ", 1)[0]
        start = time.perf_counter()
        try:
            return request(build)
        finally:
            timings.add(f"tcp_{op.lower()}", time.perf_counter() - start)

    link._request = by_op
    link._read_frame = timed(timings, "mmf_read", read_frame)
    env._observe = timed(timings, "preprocess", observe)
    env.engine.step = timed(timings, "reward_engine", engine_step)
    env._stack.push = timed(timings, "frame_stack", push)


def system_times() -> tuple[int, int]:
    """(ocupado, total) em unidades de 100 ns, somando todos os núcleos."""
    idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
    total = kernel.value + user.value
    return total - idle.value, total


def process_cpu_s(pid: int) -> float:
    """CPU (usuário + núcleo) que o processo já gastou: não depende de quanto a máquina está disputada."""
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return 0.0
    try:
        created, ended, kernel, user = (ctypes.c_ulonglong() for _ in range(4))
        ctypes.windll.kernel32.GetProcessTimes(
            handle, ctypes.byref(created), ctypes.byref(ended), ctypes.byref(kernel), ctypes.byref(user)
        )
        return (kernel.value + user.value) / 1e7
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)


def open_envs(
    game: GameDefinition, count: int, state: str, workdir: Path, speed: int | None
) -> list[tuple[Any, GameEnv]]:
    def one(i: int) -> tuple[Any, GameEnv]:
        return open_env(game, workdir / f"emu-{i}", speed_percent=speed, hidden=True)

    with ThreadPoolExecutor(max_workers=count) as pool:
        opened = list(pool.map(one, range(count)))
    for _, env in opened:
        env.start_pool = [state]
    return opened


def micro(env: GameEnv, steps: int) -> dict[str, Any]:
    """Um ambiente: STEP sem tela, STEP com tela, tela sozinha (PNG) e READ, cada um isolado."""
    timings = Timings()
    link = env.link
    repeat = env.game.action_repeat
    fields = env.signals._fields
    neutral = link_module.p.encode_buttons({})
    env.reset(seed=0)
    for name, shot, frames in (
        ("step_noshot", False, repeat),
        ("step_shot", True, repeat),
        ("step_1frame_noshot", False, 1),
    ):
        for _ in range(steps):
            start = time.perf_counter()
            reply = link._request(
                lambda rid, s=shot, f=frames: link_module.p.step_command(rid, neutral, f, s)
            )
            timings.add(name, time.perf_counter() - start)
            if shot:
                start = time.perf_counter()
                data = link._read_frame(reply.shot_bytes)
                timings.add("mmf_read", time.perf_counter() - start)
                start = time.perf_counter()
                pixels = _DECODE(data)
                timings.add("png_decode", time.perf_counter() - start)
        if shot:
            timings.add("png_bytes", reply.shot_bytes / 1000)
    for _ in range(steps):
        start = time.perf_counter()
        link.read_memory(fields)
        timings.add("read_memory", time.perf_counter() - start)
    frame = link_module.Frame(pixels, 0, False)
    for _ in range(steps):
        start = time.perf_counter()
        env._observe(frame)
        timings.add("preprocess", time.perf_counter() - start)
    return {"steps": steps, "action_repeat": repeat, "timings": timings.summary()}


_DECODE = link_module.decode_png


def throughput(opened: list[tuple[Any, GameEnv]], steps: int, warmup: int, seed: int) -> dict[str, Any]:
    timings = Timings()
    link_module.decode_png = timed(timings, "png_decode", _DECODE)
    envs = [env for _, env in opened]
    for env in envs:
        instrument(env, timings)
    rngs = [np.random.default_rng(seed + i) for i in range(len(envs))]
    actions = len(envs[0].game.actions)
    for i, env in enumerate(envs):
        env.reset(seed=seed + i)
    episodes = [0] * len(envs)

    def one(i: int) -> int:
        env = envs[i]
        before = env.last_frame.emu_frame if env.last_frame else 0
        start = time.perf_counter()
        _, _, term, trunc, _ = env.step(int(rngs[i].integers(actions)))
        timings.add("env_step", time.perf_counter() - start)
        frames = env.last_frame.emu_frame - before
        if term or trunc:
            episodes[i] += 1
            start = time.perf_counter()
            env.reset(seed=seed + i)
            timings.add("reset", time.perf_counter() - start)
        return frames

    with ThreadPoolExecutor(max_workers=len(envs)) as pool:
        for _ in range(warmup):
            list(pool.map(one, range(len(envs))))
        timings.samples.clear()
        pids = [inst.process.pid for inst, _ in opened]
        emu0 = sum(process_cpu_s(pid) for pid in pids)
        busy0, total0 = system_times()
        cpu0, wall0 = time.process_time(), time.perf_counter()
        frames = 0
        for _ in range(steps):
            start = time.perf_counter()
            frames += sum(pool.map(one, range(len(envs))))
            timings.add("vec_step", time.perf_counter() - start)
        wall = time.perf_counter() - wall0
        cpu = time.process_time() - cpu0
        busy1, total1 = system_times()
        emu_cpu = sum(process_cpu_s(pid) for pid in pids) - emu0
    decisions = steps * len(envs)
    return {
        "envs": len(envs),
        "steps_per_env": steps,
        "wall_s": round(wall, 2),
        "decisions_per_s": round(decisions / wall, 1),
        "emulated_frames_per_s": round(frames / wall, 1),
        "frames_per_s_per_env": round(frames / wall / len(envs), 1),
        "realtime_x_per_env": round(frames / wall / len(envs) / 60.0988, 2),
        "python_cpu_cores": round(cpu / wall, 2),
        "emuhawk_cpu_cores": round(emu_cpu / wall, 2),
        "emuhawk_cpu_ms_per_frame": round(emu_cpu * 1000 / max(frames, 1), 3),
        "python_cpu_ms_per_decision": round(cpu * 1000 / decisions, 3),
        "cpu_ms_per_decision": round((emu_cpu + cpu) * 1000 / decisions, 3),
        "machine_cpu_busy": round((busy1 - busy0) / max(total1 - total0, 1), 3),
        "episodes": sum(episodes),
        "timings": timings.summary(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game")
    ap.add_argument("--state", required=True, help="largada (nome do savestate do jogo)")
    ap.add_argument("--envs", default="1,2,4,8")
    ap.add_argument("--steps", type=int, default=600, help="passos por ambiente em cada rodada")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--micro-steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cv-threads", type=int, default=None, help="cv2.setNumThreads antes de medir")
    ap.add_argument("--label", default="")
    ap.add_argument("--speed", type=int, default=None, help="velocidade do EmuHawk em %% (padrão: a do jogo)")
    ap.add_argument("--rewind", action="store_true", help="liga o rewind do EmuHawk (como era antes)")
    ap.add_argument("--legacy-bridge", action="store_true", help="STEP por trecho + READ (ponte 2), sem RUN")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.cv_threads is not None:
        cv2.setNumThreads(args.cv_threads)
    game = load_game(args.game)
    counts = [int(n) for n in args.envs.split(",")]
    workdir = Path(tempfile.mkdtemp(prefix="snesgym-bench-"))
    result: dict[str, Any] = {
        "label": args.label,
        "game": game.id,
        "state": args.state,
        "speed_percent": args.speed or game.speed_percent,
        "rewind": args.rewind,
        "legacy_bridge": args.legacy_bridge,
        "action_repeat": game.action_repeat,
        "actions": len(game.actions),
        "seed": args.seed,
        "cv_threads": cv2.getNumThreads(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "runs": [],
    }
    if args.rewind:
        launcher.emuhawk_config = functools.partial(launcher.emuhawk_config, rewind=True)
    opened = open_envs(game, max(counts), args.state, workdir, args.speed)
    if args.legacy_bridge:
        for _, env in opened:
            env.link.hello = dataclasses.replace(env.link.hello, protocol=2)
    try:
        if args.micro_steps:
            result["micro"] = micro(opened[0][1], args.micro_steps)
            print("micro", json.dumps(result["micro"]["timings"], ensure_ascii=False), flush=True)
        for count in counts:
            run = throughput(opened[:count], args.steps, args.warmup, args.seed)
            result["runs"].append(run)
            print(
                f"{count} envs: {run['decisions_per_s']} decisões/s, {run['emulated_frames_per_s']} quadros/s, "
                f"{run['realtime_x_per_env']}x tempo real por env, CPU máquina {run['machine_cpu_busy']:.0%}, "
                f"Python {run['python_cpu_cores']} núcleos, EmuHawk {run['emuhawk_cpu_ms_per_frame']} ms CPU/quadro, "
                f"{run['cpu_ms_per_decision']} ms CPU/decisão",
                flush=True,
            )
    finally:
        for inst, _ in opened:
            inst.stop()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
