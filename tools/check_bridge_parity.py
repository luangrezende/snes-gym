"""Confere no EmuHawk real que o passo num pedido só (RUN, ponte 3) dá o mesmo jogo que STEP por trecho + READ:
mesma largada, mesma sequência de ações sorteadas com semente; quadro, pixels, sinais e recompensa iguais a cada passo.

    uv run python tools/check_bridge_parity.py sf2t --state sf2t-11-sagat.State --steps 400
"""

from __future__ import annotations

import argparse
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from snes_gym.game import load_game
from snes_gym.session import open_env


def play(game, state: str, steps: int, seed: int, legacy: bool, workdir: Path) -> list[tuple]:
    inst, env = open_env(game, workdir, hidden=True)
    try:
        if legacy:
            env.link.hello = replace(env.link.hello, protocol=2)
        env.start_pool = [state]
        rng = np.random.default_rng(seed)
        env.reset(seed=seed)
        out = []
        for _ in range(steps):
            obs, reward, term, trunc, info = env.step(int(rng.integers(len(game.actions))))
            out.append(
                (info["emu_frame"], obs.tobytes(), dict(info["signals"]), round(reward, 6), term, trunc)
            )
            if term or trunc:
                env.reset(seed=seed)
        return out
    finally:
        inst.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game")
    ap.add_argument("--state", required=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    game = load_game(args.game)
    work = Path(tempfile.mkdtemp(prefix="snesgym-parity-"))
    old = play(game, args.state, args.steps, args.seed, True, work / "legacy")
    new = play(game, args.state, args.steps, args.seed, False, work / "run")
    names = ("quadro", "pixels", "sinais", "recompensa", "terminou", "truncou")
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        diff = [n for n, x, y in zip(names, a, b, strict=True) if x != y]
        if diff:
            raise SystemExit(f"passo {i}: diferente em {', '.join(diff)}")
    print(f"{len(new)} passos iguais (quadro, pixels, sinais, recompensa, fim)")


if __name__ == "__main__":
    main()
