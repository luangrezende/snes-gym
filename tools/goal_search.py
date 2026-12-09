"""Chega ao fim de uma fase por busca com savestates, para conferir os sinais da chegada e gravar o estado de lá.

De cada ponto tenta trechos curtos com ações sorteadas do game.json, segue pelo que mais avança sem cair em
`--fail` e volta alguns pontos quando nenhum trecho sobrevive. Não treina nem entra no treino: é ferramenta de
verificação, como o roteiro de botões.

    uv run python tools/goal_search.py smw <largada.State> --goal "goal > 0" --fail "anim == 9" --save C:/tmp/fim.State

Depois da chegada continua parado por `--after` quadros mostrando os sinais (transição, mapa).
"""

from __future__ import annotations

import argparse
import random
import tempfile
from pathlib import Path

from snes_gym.env import SignalReader
from snes_gym.expr import Expr
from snes_gym.game import load_game
from snes_gym.session import instance


def with_previous(values: dict[str, float], previous: dict[str, float]) -> dict[str, float]:
    """Sinais com os nomes `<sinal>_prev` da leitura anterior, como nas regras de fim do game.json."""
    return {**values, **{f"{k}_prev": v for k, v in previous.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game")
    ap.add_argument("start", help="savestate de partida (caminho sem espaço)")
    ap.add_argument("--goal", required=True, help="expressão dos sinais que marca a chegada")
    ap.add_argument("--fail", required=True, help="expressão que marca a morte")
    ap.add_argument("--progress", default="x", help="expressão que a busca tenta aumentar")
    ap.add_argument("--save", help="savestate gravado no passo da chegada")
    ap.add_argument("--tries", type=int, default=12, help="trechos tentados por ponto")
    ap.add_argument("--rounds", type=int, default=1500)
    ap.add_argument("--after", type=int, default=1600, help="quadros mostrados depois da chegada")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    game = load_game(args.game)
    reader = SignalReader(game.signals)
    goal, fail, progress = Expr(args.goal), Expr(args.fail), Expr(args.progress)
    actions = [dict.fromkeys(a.buttons, True) for a in game.actions]
    rng = random.Random(args.seed)
    work = Path(tempfile.mkdtemp(prefix="goal-search-")).as_posix()

    inst = instance(game, Path(work) / "emu", hidden=True)
    link = inst.start()
    try:
        link.set_speed(6400)
        link.load_state(args.start)
        history = [f"{work}/h0.State"]
        link.save_state(history[0])
        best_path = f"{work}/best.State"
        for round_ in range(args.rounds):
            best: dict[str, float] | None = None
            for _ in range(args.tries):
                link.load_state(history[-1])
                previous = reader.read(link)
                values: dict[str, float] = {}
                alive = True
                for _ in range(4):
                    link.step(rng.choice(actions), rng.choice([4, 8, 12, 16]))
                    now = reader.read(link)
                    values, previous = with_previous(now, previous), now
                    # No quadro em que as duas valem (duplo nocaute), o jogo dá a derrota.
                    if fail(values):
                        alive = False
                        break
                    if goal(values):
                        break
                if not alive:
                    continue
                if best is None or goal(values) or progress(values) > progress(best):
                    best = values
                    link.save_state(best_path)
                if goal(values):
                    break
            if best is None:
                del history[max(1, len(history) - 3) :]
                continue
            link.load_state(best_path)
            history.append(f"{work}/h{len(history)}.State")
            link.save_state(history[-1])
            if round_ % 10 == 0 or goal(best):
                print(round_, {k: int(v) for k, v in best.items() if not k.endswith("_prev")}, flush=True)
            if goal(best):
                if args.save:
                    link.save_state(args.save)
                for frame in range(16, args.after + 1, 16):
                    link.step({}, 16)
                    if frame % 160 == 0:
                        print("depois", frame, {k: int(v) for k, v in reader.read(link).items()}, flush=True)
                return
        raise SystemExit("sem chegada dentro de --rounds")
    finally:
        inst.stop()


if __name__ == "__main__":
    main()
