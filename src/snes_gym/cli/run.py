"""Treino, medição e o Rival de cada jogo."""

from __future__ import annotations

import argparse
from typing import Any

from snes_gym import game as g
from snes_gym.cli.common import EXIT_BLOCKED, EXIT_OK, blocked, emit
from snes_gym.paths import data_home, now_tag
from snes_gym.training.widen import load_game_policy


def _game(args: argparse.Namespace) -> g.GameDefinition:
    return g.load_game(args.game)


def _resolve_model(game: g.GameDefinition, value: str) -> str | None:
    """'champion' é o Rival atual (None se ainda não existe); outro valor é o caminho do modelo."""
    if value != "champion":
        return value
    from snes_gym.training.rival import champion_model

    path = champion_model(game)
    return str(path) if path else None


def cmd_train(args: argparse.Namespace) -> int:
    from snes_gym.training.train import TrainConfig, train

    game = _game(args)
    problems = game.check()
    if problems:
        return blocked("; ".join(problems), args.json)
    resume = _resolve_model(game, args.resume) if args.resume else ""
    if args.resume and not resume:
        return blocked("ainda não há Rival para continuar", args.json)
    cfg = TrainConfig(
        minutes=args.minutes,
        timesteps=args.timesteps,
        envs=args.envs,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        target_kl=args.target_kl,
        ent_coef=args.ent_coef,
        seed=args.seed,
        checkpoint_every=args.checkpoint_every,
        resume=resume or "",
        tag=args.tag,
        auto_promote=args.auto_promote,
        backend=args.backend,
        vec=args.vec,
    )
    emit(train(game, cfg), args.json)
    return EXIT_OK


def _measure(args: argparse.Namespace, act_for: Any, label: str) -> int:
    from snes_gym.training.train import play_episodes, summarize, write_report

    game = _game(args)
    rows = play_episodes(
        game, act_for(game), args.episodes, args.seed, args.max_steps or game.evaluation.max_steps
    )
    report = {"game": game.id, "policy": label, **summarize(rows), "episodes_raw": rows}
    write_report(data_home() / "reports" / f"{game.id}-{label}-{now_tag()}.json", report)
    emit({k: v for k, v in report.items() if k != "episodes_raw"}, args.json)
    return EXIT_OK


def cmd_eval(args: argparse.Namespace) -> int:

    game = _game(args)
    path = _resolve_model(game, args.model)
    if path is None:
        return blocked("ainda não há Rival", args.json)
    model = load_game_policy(str(path), game)
    return _measure(args, lambda _g: lambda obs: int(model.predict(obs, deterministic=True)[0]), "eval")


def cmd_baseline(args: argparse.Namespace) -> int:
    import numpy as np

    rng = np.random.default_rng(args.seed)
    if args.action is None:
        return _measure(args, lambda game: lambda _obs: int(rng.integers(len(game.actions))), "random")
    return _measure(args, lambda _g: lambda _obs: args.action, f"action{args.action}")


def cmd_rival(args: argparse.Namespace) -> int:
    from snes_gym.training import rival

    game = _game(args)
    if args.promote:
        emit(rival.consider(game, args.promote, source=args.promote), args.json)
        return EXIT_OK
    current = rival.current(game)
    if current is None:
        emit({"status": "sem Rival", "hint": f"snes-gym rival {game.id} --promote <model.zip>"}, args.json)
        return EXIT_BLOCKED
    emit({k: v for k, v in current.items() if k != "metrics"}, args.json)
    return EXIT_OK


def cmd_train_view(args: argparse.Namespace) -> int:
    import threading
    import webbrowser

    from snes_gym.live.training_view import TrainingView

    view = TrainingView(_game(args), port=args.port).start()
    print(f"Treino em {view.url} (Ctrl+C fecha)", flush=True)
    if not args.no_open:
        webbrowser.open(view.url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        view.stop()
    return EXIT_OK


def register(sub: Any) -> None:
    tr = sub.add_parser(
        "train", help="PPO real com orçamento de tempo; recompensas relidas ao vivo do game.json"
    )
    tr.add_argument("game")
    tr.add_argument("--minutes", type=float, required=True)
    tr.add_argument("--timesteps", type=int, default=50_000_000, help="teto; quem para é o tempo")
    tr.add_argument("--envs", type=int, default=4, help="EmuHawk jogando juntos no mesmo treino")
    tr.add_argument("--n-steps", type=int, default=1024)
    tr.add_argument("--batch-size", type=int, default=128, help="amostras por passo de gradiente do PPO")
    tr.add_argument("--learning-rate", type=float, default=1e-4)
    tr.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="desconto do futuro; maior enxerga prêmios mais distantes (round, luta)",
    )
    tr.add_argument("--target-kl", type=float, default=0.02)
    tr.add_argument("--ent-coef", type=float, default=0.01, help="peso da exploração (entropia) no PPO")
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--checkpoint-every", type=int, default=50_000)
    tr.add_argument("--resume", default="", help="model.zip ou 'champion'")
    tr.add_argument("--tag", default="")
    tr.add_argument("--no-auto-promote", dest="auto_promote", action="store_false")
    tr.add_argument(
        "--backend",
        choices=("emuhawk", "snes9x"),
        default="",
        help="emulador do treino; snes9x é o núcleo direto, sem janela (padrão: SNES_GYM_BACKEND ou emuhawk)",
    )
    tr.add_argument(
        "--vec",
        choices=("threads", "processes"),
        default="threads",
        help="processes: cada ambiente com o núcleo num processo próprio, sem fila no GIL (só --backend snes9x)",
    )
    tr.set_defaults(func=cmd_train)

    for name, func, help_text in (
        ("eval", cmd_eval, "mede um modelo na largada principal, ação mais provável"),
        ("baseline", cmd_baseline, "mede a política aleatória ou uma ação fixa"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("game")
        p.add_argument("--episodes", type=int, default=5)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--max-steps", type=int, default=0)
        if name == "eval":
            p.add_argument("--model", default="champion")
        else:
            p.add_argument(
                "--action", type=int, default=None, help="índice da ação fixa; omitido = aleatória"
            )
        p.set_defaults(func=func)

    tv = sub.add_parser(
        "train-view", help="página local com todos os emuladores do treino em andamento e um resumo curto"
    )
    tv.add_argument("game")
    tv.add_argument("--port", type=int, default=18766)
    tv.add_argument("--no-open", action="store_true", help="não abre o navegador")
    tv.set_defaults(func=cmd_train_view)

    rv = sub.add_parser("rival", help="mostra o Rival do jogo ou avalia um modelo para promover")
    rv.add_argument("game")
    rv.add_argument("--promote", default="", metavar="MODEL")
    rv.set_defaults(func=cmd_rival)
