"""Monta a campanha de um jogo de luta: a partir da largada de uma luta, vence por busca com savestates
(`tools/goal_search.py`), deixa o jogo seguir até a luta seguinte e grava a largada dela no primeiro quadro em que o
P1 obedece (segurar direita muda o x). Repete até `--fights` lutas ou até a busca não vencer.

    uv run python tools/fight_campaign.py ki <largada.State> --fights 12 --prefix ki \\
        --win "p2lost >= 1 and p2hp == 0 and p1hp > 0" --lose "p1lost >= 1 and p1hp == 0" --progress "p2lost * 120 + 120 - p2hp" \\
        --fresh "p1hp == 120 and p2hp == 120 and p1lost == 0 and p2lost == 0"

Grava `<prefixo>-NN.State` e um quadro `<prefixo>-NN.png` por luta em `--out` (o nome do adversário sai do quadro,
à mão). Nada aqui escreve na memória do jogo: só botões e savestates."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

from snes_gym.env import SignalReader
from snes_gym.expr import Expr
from snes_gym.game import load_game
from snes_gym.session import instance

TOOLS = Path(__file__).resolve().parent


def win(game_id: str, start: Path, save: Path, args: argparse.Namespace, seed: int) -> bool:
    cmd = [
        sys.executable,
        str(TOOLS / "goal_search.py"),
        game_id,
        str(start).replace("\\", "/"),
        "--goal",
        args.win,
        "--fail",
        args.lose,
        "--progress",
        args.progress,
        "--save",
        str(save).replace("\\", "/"),
        "--after",
        "0",
        "--rounds",
        str(args.rounds),
        "--seed",
        str(seed),
    ]
    ok = subprocess.run(cmd, check=False).returncode == 0
    return ok and (save.is_file() or (save.parent / "snes9x" / save.name).is_file())


def next_start(game_id: str, won: Path, out_state: Path, out_png: Path, args: argparse.Namespace) -> bool:
    """Do quadro da vitória até a luta seguinte; a largada é o último quadro em que segurar direita ainda não move."""
    game = load_game(game_id)
    reader = SignalReader(list(game.signals))
    fresh = Expr(args.fresh)
    work = Path(tempfile.mkdtemp(prefix="snesgym-camp-"))
    inst = instance(game, work / "emu", hidden=True)
    link = inst.start()
    link.set_speed(6400)
    probe = str(work / "probe.State").replace("\\", "/")
    try:
        link.load_state(str(won).replace("\\", "/"))
        left_fight = False
        for _ in range(args.max_wait // 4):
            link.step({}, 4)
            values = reader.read(link)
            if not fresh(values):
                left_fight = True
            elif left_fight:
                break
        else:
            return False
        for _ in range(args.max_wait // 2):
            link.save_state(probe)
            x0 = reader.read(link)[args.x]
            link.step({"Right": True}, 8)
            moved = reader.read(link)[args.x] != x0
            link.load_state(probe)
            if moved:
                frame = link.step({}, 1)
                link.load_state(probe)
                link.save_state(str(out_state).replace("\\", "/"))
                cv2.imwrite(str(out_png), cv2.cvtColor(frame.pixels, cv2.COLOR_RGB2BGR))
                print(
                    "largada", out_state.name, {k: int(v) for k, v in reader.read(link).items()}, flush=True
                )
                return True
            link.step({}, 2)
        return False
    finally:
        inst.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game")
    ap.add_argument("start", type=Path)
    ap.add_argument("--fights", type=int, default=12)
    ap.add_argument("--first", type=int, default=2, help="número da primeira largada gravada")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--win", required=True)
    ap.add_argument("--lose", required=True)
    ap.add_argument("--progress", required=True)
    ap.add_argument("--fresh", required=True, help="sinais de uma luta recém-começada")
    ap.add_argument("--x", default="p1x", help="sinal do x do P1 (a sonda de controle)")
    ap.add_argument("--rounds", type=int, default=800)
    ap.add_argument("--max-wait", type=int, default=6000, help="quadros até a luta seguinte")
    ap.add_argument("--attempts", type=int, default=3, help="buscas com sementes diferentes por luta")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    # O EmuHawk grava savestate relativo à pasta dele: todo caminho que vai para o Lua é absoluto.
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    start = args.start.resolve()
    for n in range(args.first, args.first + args.fights):
        won = args.out / f"won-{n - 1:02d}.State"
        state = args.out / f"{args.prefix}-{n:02d}.State"
        for seed in range(7, 7 + args.attempts):
            if not win(args.game, start, won, args, seed):
                raise SystemExit(f"a busca não venceu a luta {n - 1}")
            # Vitória da busca que o jogo não confirma (troca no último golpe) não leva à luta seguinte.
            if next_start(args.game, won, state, args.out / f"{args.prefix}-{n:02d}.png", args):
                break
            print(f"depois da luta {n - 1} não veio outra luta (semente {seed})", flush=True)
        else:
            print(f"fim da campanha na luta {n - 1}", flush=True)
            return
        start = state


if __name__ == "__main__":
    main()
