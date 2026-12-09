"""Workers que o app abre e lê linha a linha: prévia (você joga, a gente mostra o que a rede veria e os sinais da
RAM, e salva largadas), a IA jogando, a live com o overlay do OBS e a partida contra o Rival."""

from __future__ import annotations

import argparse
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from snes_gym import game as g
from snes_gym.bridge.launcher import raise_priority
from snes_gym.cli.common import EXIT_BLOCKED, EXIT_FAIL, EXIT_OK
from snes_gym.paths import instance_dir
from snes_gym.training.widen import load_game_policy
from snes_gym.worker import (
    RttWindow,
    Throttle,
    WorkerChannel,
    frame_message,
    rgb_png,
    rgb_png_bytes,
    stacked_png,
)

_STATE_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,80}\.State$")


def _discard(emulator: Future[Any]) -> None:
    """Fecha o EmuHawk aberto em paralelo quando a live sai antes de usá-lo, já aberto ou quando terminar de abrir."""

    def close(done: Future[Any]) -> None:
        if not done.cancelled() and done.exception() is None:
            done.result()[0].stop()

    emulator.add_done_callback(close)


def _open_game(channel: WorkerChannel, game_id: str) -> g.GameDefinition | None:
    try:
        return g.load_game(game_id)
    except g.GameError as exc:
        channel.error(str(exc))
        return None


def cmd_preview(args: argparse.Namespace) -> int:
    """Abre o jogo com a ponte numa porta que você não usa: você joga no P1 e vê o frame, o recorte que a rede
    receberia e os sinais da RAM. `save <nome>.State` grava a largada; o game.json é relido quando muda."""
    from snes_gym.env import SignalReader
    from snes_gym.perception import FrameStack, preprocess
    from snes_gym.session import instance

    channel = WorkerChannel()
    game = _open_game(channel, args.game)
    if game is None:
        return EXIT_BLOCKED
    channel.listen()
    channel.emit({"type": "status", "state": "starting", "mode": "preview"})
    try:
        inst = instance(game, instance_dir(f"preview-{game.id}"), player=args.player)
        link = inst.start(connect_timeout_s=120)
    except Exception as exc:  # o app precisa ver o motivo, não um processo mudo
        channel.error(f"EmuHawk não abriu: {exc}")
        return EXIT_FAIL
    channel.emit({"type": "hello", "mode": "preview", "game": game.id})
    stamp = game.path.stat().st_mtime if game.path else 0.0
    reader = SignalReader(game.signals)
    stack = FrameStack(game.perception)
    throttle, rtt = Throttle(args.fps), RttWindow()
    steps = 0
    try:
        while not channel.stop.is_set():
            command = channel.next_command()
            if command:
                _preview_command(channel, link, game, command)
            frame = link.step({}, repeat=1)
            rtt.add(link.last_rtt_ms)
            steps += 1
            if not throttle.ready():
                continue
            if game.path and game.path.stat().st_mtime != stamp:
                stamp = game.path.stat().st_mtime
                try:
                    game = g.load(game.path)
                    reader, stack = SignalReader(game.signals), FrameStack(game.perception)
                except g.GameError as exc:
                    channel.error(str(exc))
            obs = stack.push(preprocess(frame.pixels, game.viewport, game.perception))
            try:
                signals = reader.read(link)
            except Exception as exc:  # endereço ou expressão ruim não derruba a prévia
                signals, problem = {}, str(exc)
            else:
                problem = None
            message = frame_message(
                frame, obs[: game.perception.shape[0]], game.perception.grayscale, steps, rtt
            )
            channel.emit(
                message | {"viewport": game.viewport.as_list(), "signals": signals, "signal_error": problem}
            )
    except Exception as exc:  # erro do emulador vira estado visível no app
        channel.error(f"ponte caiu: {exc}")
        return EXIT_FAIL
    finally:
        inst.stop()
        channel.emit({"type": "stopped", "steps": steps})
    return EXIT_OK


def _preview_command(channel: WorkerChannel, link: Any, game: g.GameDefinition, command: str) -> None:
    verb, _, name = command.partition(" ")
    name = name.strip()
    if verb not in ("save", "load") or not _STATE_NAME.match(name):
        channel.emit({"type": "notice", "ok": False, "message": f"comando inválido: {command}"})
        return
    path = game.state_path(name)
    try:
        if verb == "save":
            path.parent.mkdir(parents=True, exist_ok=True)
            link.save_state(str(path))
        else:
            link.load_state(str(path))
    except Exception as exc:  # caminho com espaço, arquivo ausente: aviso no app
        channel.emit({"type": "notice", "ok": False, "message": f"{verb} {name}: {exc}"})
        return
    channel.emit({"type": "notice", "ok": True, "action": verb, "name": name})


def cmd_watch(args: argparse.Namespace) -> int:
    """A IA joga da largada principal em tempo real; cada frame vem com a decisão, a recompensa e os sinais."""
    import numpy as np

    from snes_gym.session import open_env
    from snes_gym.training.rival import champion_model, watch_model
    from snes_gym.training.telemetry import decision, policy_view, sample_action

    channel = WorkerChannel()
    game = _open_game(channel, args.game)
    if game is None:
        return EXIT_BLOCKED
    follow = args.model == "latest"
    pick = {"champion": champion_model, "latest": watch_model}.get(args.model)
    model_path = str((pick(game) if pick else args.model) or "")
    if not model_path or not Path(model_path).is_file():
        channel.error("nenhum modelo treinado para este jogo")
        return EXIT_BLOCKED
    channel.listen()
    channel.emit({"type": "status", "state": "starting", "mode": "policy"})
    try:
        model = load_game_policy(str(model_path), game)
        inst, env = open_env(game, instance_dir(f"watch-{game.id}"), speed_percent=args.speed)
    except Exception as exc:  # o app precisa ver o motivo, não um processo mudo
        channel.error(f"não abriu o modelo ou o jogo: {exc}")
        return EXIT_FAIL
    if game.path:
        env.watch_definition(game.path)
    env.start_pool = game.start_states[:1]
    channel.emit({"type": "hello", "mode": "policy", "game": game.id, "model": model_path})
    throttle, rtt = Throttle(args.fps), RttWindow()
    rng = np.random.default_rng()
    episode = total_steps = 0
    try:
        while not channel.stop.is_set():
            newest = str(watch_model(game) or model_path) if follow else model_path
            if newest != model_path:
                model, model_path = (
                    load_game_policy(str(newest), game),
                    newest,
                )
                channel.emit({"type": "notice", "action": "model", "model": model_path})
            obs, _ = env.reset(seed=episode)
            terms: dict[str, float] = {}
            step, done = 0, False
            while not done and not channel.stop.is_set():
                probs, value = policy_view(model, obs)
                action = int(np.argmax(probs)) if args.deterministic else sample_action(probs, rng)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                step += 1
                total_steps += 1
                rtt.add(env.link.last_rtt_ms)  # type: ignore[attr-defined]
                for key, amount in info["reward_terms"].items():
                    terms[key] = terms.get(key, 0.0) + amount
                if not throttle.ready(force=done):
                    continue
                assert env.last_frame is not None
                message = frame_message(
                    env.last_frame, obs[: game.perception.shape[0]], game.perception.grayscale, step, rtt
                )
                channel.emit(
                    message
                    | {
                        "viewport": game.viewport.as_list(),
                        "done": done,
                        "outcome": info.get("outcome", ""),
                        "policy": decision(game, action, probs, value, info, terms, episode, step),
                    }
                )
            episode += 1
    except Exception as exc:  # erro do emulador vira estado visível no app
        channel.error(f"ponte caiu: {exc}")
        return EXIT_FAIL
    finally:
        inst.stop()
        channel.emit({"type": "stopped", "steps": total_steps})
    return EXIT_OK


def cmd_live(args: argparse.Namespace) -> int:
    """A IA joga em tempo real com som e o overlay local alimenta o Browser Source do OBS.

    Só começa quando o Rival joga o mínimo (`live.min_progress`, ou terminar a largada); `--force` ignora isso.
    Um Rival novo promovido pelo treino entra no episódio seguinte. Com campanha, terminar uma fase leva à próxima
    pelo próprio jogo (mapa), e perder recomeça a fase atual."""
    import numpy as np

    from snes_gym import campaign
    from snes_gym.live import LiveBoard, OverlayServer, episode_rows, learning_view, readiness
    from snes_gym.live.board import FightPoints
    from snes_gym.live.moves import MoveLog
    from snes_gym.live.notice import goal_path, notice_path, watch_notice
    from snes_gym.live.specials import Specials
    from snes_gym.paths import data_home
    from snes_gym.reward import SHARED_CELLS, novelty_path
    from snes_gym.session import open_env
    from snes_gym.training.rival import best_checkpoint, champion_model, watch_model

    channel = WorkerChannel()
    game = _open_game(channel, args.game)
    if game is None:
        return EXIT_BLOCKED
    raise_priority()
    ready = readiness(game)
    follow = args.model in ("latest", "best")
    best = {"reach": best_checkpoint(game) if args.model == "best" else None}

    def pick(game: g.GameDefinition) -> Path | None:
        if args.model == "best":
            reach = best["reach"]
            return reach.model if reach else watch_model(game)
        return watch_model(game) if follow else champion_model(game)

    def show_model() -> None:
        reach = best["reach"]
        board.set_model(reach.view() if reach and reach.model == model_path else None)

    if not follow and (champion_model(game) is None or not (ready.ready or args.force)):
        channel.error(f"a IA ainda não joga o mínimo para a live: {ready.reason}")
        return EXIT_BLOCKED
    # Abrir o EmuHawk é o passo mais lento da volta da live: corre junto com o import do torch e a carga do modelo.
    opening = ThreadPoolExecutor(1, thread_name_prefix="emuhawk")
    emulator = opening.submit(
        open_env, game, instance_dir(f"live-{game.id}"), speed_percent=100, sound=not args.mute
    )
    opening.shutdown(wait=False)
    from snes_gym.training.telemetry import (
        NetworkView,
        attention_png,
        decision,
        locked_log,
        policy_view,
        sample_action,
    )

    channel.listen()
    channel.emit({"type": "status", "state": "starting", "mode": "live"})
    board = LiveBoard(game, ready)
    board.set_learning(learning_view(game))
    logs = data_home() / "live" / game.id
    logs.mkdir(parents=True, exist_ok=True)
    session = time.strftime("%Y%m%d-%H%M%S")
    board.seed_deaths(episode_rows(logs / "episodes.jsonl"))
    episode_log = locked_log(logs / "episodes.jsonl")
    campaign_log = locked_log(logs / "campaign.jsonl")
    changes_log = locked_log(logs / "reward-changes.jsonl")
    board.on_change = lambda items: changes_log({"session": session, "items": items})
    try:
        server = OverlayServer(board, port=args.port, fps=args.overlay_fps).start()
    except OSError as exc:
        _discard(emulator)
        channel.error(f"a porta {args.port} do overlay não abriu: {exc}")
        return EXIT_FAIL
    model_path = pick(game)
    if model_path is None:
        channel.emit(
            {"type": "status", "state": "waiting", "mode": "live", "reason": "primeiro modelo do treino"}
        )
    while model_path is None and not channel.stop.wait(2.0):
        model_path = pick(game)
    if model_path is None:
        _discard(emulator)
        server.stop()
        channel.emit({"type": "stopped", "steps": 0})
        return EXIT_OK
    try:
        model = load_game_policy(str(model_path), game)
        model_stamp = model_path.stat().st_mtime
        inst, env = emulator.result()
    except Exception as exc:  # o app precisa ver o motivo, não um processo mudo
        _discard(emulator)
        server.stop()
        channel.error(f"não abriu o modelo ou o jogo: {exc}")
        return EXIT_FAIL
    if game.path:
        env.watch_definition(game.path)
    env.start_pool = game.start_states[:1]
    env.on_frame = lambda frame: board.push_video(rgb_png_bytes(frame.pixels))
    channel.emit(
        {"type": "hello", "mode": "live", "game": game.id, "model": str(model_path), "url": server.url}
    )
    app_throttle, overlay_throttle, rtt = Throttle(args.fps), Throttle(args.overlay_fps), RttWindow()
    rng = np.random.default_rng()
    network = NetworkView()
    specials = Specials(game, logs / "specials.json")
    board.set_specials(specials.view())
    moves_log = MoveLog(game, logs / "moves.json")
    moves_view = moves_log.view()
    board.set_moves(moves_view)
    episode = total_steps = 0
    levels = game.campaign.levels
    level, carried, known = (campaign.live_start(game) if levels else 0), None, True
    shuffled = any(lv.when for lv in levels)
    fight = 1
    order: list[int | None] = []

    def begin_here(fallback: int) -> None:
        nonlocal level, carried, known
        level, known = campaign.level_on_screen(game, env.signals.read(env.link), fallback)
        assert env.last_frame is not None
        carried, _ = env.begin(levels[level].states[0], env.last_frame)

    resumed = campaign.load_resume(game, logs) if levels else None
    if resumed is not None:
        env.last_frame = env.link.load_state(str(resumed[1]))
        begin_here(resumed[0])
        fight = campaign.resume_fight(logs) or level + 1
        order = campaign.resume_order(logs)
        campaign_log({"session": session, "event": "resume", "level": level})
    elif level == 0 and campaign.run_intro(env):
        assert env.last_frame is not None
        if levels:
            begin_here(0)
        else:
            carried, _ = env.begin(game.start_states[0], env.last_frame)
        campaign_log({"session": session, "event": "intro"})

    show_model()
    SHARED_CELLS.load(novelty_path(game), write=False)

    def refresh_learning() -> None:
        # Fora do laço do emulador: ler os arquivos do treino não pode atrasar o vídeo.
        while not channel.stop.wait(5.0):
            board.set_learning(learning_view(game))
            SHARED_CELLS.load(novelty_path(game), write=False)
            if args.model == "best":
                best["reach"] = best_checkpoint(game)

    threading.Thread(target=refresh_learning, name="live-learning", daemon=True).start()
    threading.Thread(
        target=watch_notice,
        args=(notice_path(game.id), board.set_notice, channel.stop),
        name="live-notice",
        daemon=True,
    ).start()
    threading.Thread(
        target=watch_notice,
        args=(goal_path(game.id), board.set_goal, channel.stop),
        name="live-goal",
        daemon=True,
    ).start()
    try:
        while not channel.stop.is_set():
            newest = pick(game) or model_path
            try:
                stamp = newest.stat().st_mtime
            except OSError:
                newest, stamp = model_path, model_stamp
            if (newest, stamp) != (model_path, model_stamp):
                model = load_game_policy(str(newest), game)
                model_path, model_stamp = newest, stamp
                board.set_rival(readiness(game))
                show_model()
                event = "model" if follow else "rival"
                campaign_log(
                    {
                        "session": session,
                        "event": event,
                        "model": model_path.name,
                        "version": readiness(game).version,
                    }
                )
                channel.emit({"type": "notice", "ok": True, "action": event, "name": str(model_path)})
            if carried is not None:
                obs, carried = carried, None
            else:
                if levels:
                    env.start_pool = [levels[level].states[0]]
                obs, _ = env.reset(seed=episode)
            if shuffled:
                order = campaign.run_order(order, fight, level if known else None)
            if levels and env.game.live.from_start:
                campaign.save_resume(env, logs, level, fight, order)
            name = levels[level].name if known else "Adversário fora da campanha"
            here = {"index": level + 1, "total": len(levels), "name": name} if levels else None
            if here and shuffled:
                here["fight"] = fight
                here["order"] = list(order)
            terms: dict[str, float] = {}
            points = FightPoints()
            step, done = 0, False
            info: dict[str, Any] = {}
            while not done and not channel.stop.is_set():
                probs, value = policy_view(model, obs)
                action = sample_action(probs, rng)
                seen = obs
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                step += 1
                total_steps += 1
                hits = {t.id for t in env.game.rewards if t.kind == "delta"}
                if specials.step(action, info["reward_terms"], hits) is not None:
                    board.set_specials(specials.view())
                if moves_log.enabled:
                    moves_log.step(env.last_values)
                    if (now := moves_log.view()) != moves_view:
                        moves_view = now
                        board.set_moves(now)
                rtt.add(env.link.last_rtt_ms)  # type: ignore[attr-defined]
                for key, amount in info["reward_terms"].items():
                    terms[key] = terms.get(key, 0.0) + amount
                points.add(info["reward_terms"])
                show, report = overlay_throttle.ready(force=done), app_throttle.ready(force=done)
                if not (show or report):
                    continue
                assert env.last_frame is not None
                snapshot = decision(game, action, probs, value, info, terms, episode, step) | {
                    "level": here,
                    **points.view(),
                }
                if show:
                    board.update(
                        frame_png=rgb_png(env.last_frame.pixels),
                        net_png=stacked_png(obs[: game.perception.shape[0]], game.perception.grayscale),
                        attention_png=attention_png(model, obs),
                        network=network(model, seen, probs, action, [a.name for a in env.game.actions]),
                        decision=snapshot,
                        rewards=env.game.rewards,
                    )
                if report:
                    message = frame_message(
                        env.last_frame, obs[: game.perception.shape[0]], game.perception.grayscale, step, rtt
                    )
                    channel.emit(
                        message
                        | {
                            "viewport": game.viewport.as_list(),
                            "done": done,
                            "outcome": info.get("outcome", ""),
                            "policy": snapshot,
                        }
                    )
            if done:
                board.end_episode(episode, str(info.get("outcome", "")), float(info.get("progress", 0.0)))
                episode_log(
                    {
                        "session": session,
                        "episode": episode,
                        "level": here,
                        "start": info.get("start", ""),
                        "outcome": info.get("outcome", ""),
                        "progress": float(info.get("progress", 0.0)),
                        "steps": step,
                        "reward": round(sum(terms.values()), 3),
                        "terms": {k: round(v, 3) for k, v in terms.items() if v},
                        "rival_version": board.snapshot()[1]["rival"]["version"],
                    }
                )
                board.set_learning(learning_view(game))
                if levels and info.get("outcome") == "finished":
                    if level + 1 < len(levels):
                        if campaign.record_next_level(env, campaign_log) is None:
                            campaign.enter_next(
                                env,
                                level + 1,
                                player=lambda o, m=model: sample_action(policy_view(m, o)[0], rng),
                            )
                        was = level
                        begin_here(level + 1)
                        fight += 1
                        campaign_log({"session": session, "event": "level", "from": was, "to": level})
                    elif game.live.game_over:
                        campaign.enter_next(env, 0)
                        begin_here(0)
                        fight = 1
                        campaign_log(
                            {"session": session, "event": "level", "from": len(levels) - 1, "to": level}
                        )
                    else:
                        level, fight = 0, 1
                elif levels:
                    after = campaign.level_after_loss(game, level)
                    if after == level and campaign.continue_after_loss(env):
                        begin_here(level)
                        campaign_log({"session": session, "event": "continue", "level": level})
                    elif after == level and game.live.game_over:
                        was = level
                        fight = 1
                        if campaign.restart_after_game_over(env):
                            begin_here(0)
                            campaign_log(
                                {"session": session, "event": "game_over", "level": was, "to": level}
                            )
                        else:
                            level, known = 0, True
                            campaign_log(
                                {"session": session, "event": "game_over", "level": was, "rescue": True}
                            )
                    else:
                        if after == level and game.live.on_loss:
                            after = campaign.level_after_game_over(game, level)
                            campaign_log(
                                {"session": session, "event": "game_over", "level": level, "to": after}
                            )
                        level, known, fight = after, True, after + 1
            episode += 1
    except Exception as exc:  # erro do emulador vira estado visível no app
        channel.error(f"ponte caiu: {exc}")
        return EXIT_FAIL
    finally:
        inst.stop()
        server.stop()
        channel.emit({"type": "stopped", "steps": total_steps})
    return EXIT_OK


def cmd_play(args: argparse.Namespace) -> int:
    """Partida contra o Rival: você no P1, a IA na porta do `versus`, vendo só a viewport dela.

    Velocidade normal, sem savestate depois da largada, sem RAM na decisão. Se a IA atrasar, o Lua solta a porta
    dela e o jogo segue; o P1 nunca é tocado."""
    import numpy as np

    from snes_gym.bridge.launcher import EmuHawkInstance
    from snes_gym.perception import FrameStack, preprocess
    from snes_gym.session import emuhawk
    from snes_gym.training.rival import champion_model
    from snes_gym.training.telemetry import decision, policy_view, sample_action

    channel = WorkerChannel()
    game = _open_game(channel, args.game)
    if game is None:
        return EXIT_BLOCKED
    vs = game.versus
    model = champion_model(game)
    if vs is None or model is None or not game.state_path(vs.state).is_file():
        channel.error("este jogo não tem partida contra o Rival configurada (versus, largada e Rival)")
        return EXIT_BLOCKED
    channel.listen()
    channel.emit({"type": "status", "state": "starting", "mode": "versus"})
    try:
        policy = load_game_policy(str(model), game)
        inst = EmuHawkInstance(
            emuhawk(),
            Path(game.rom),
            instance_dir(f"play-{game.id}"),
            player=vs.player,
            timeout_ms=args.watchdog_ms,
            two_player=vs.right_port,
        )
        link = inst.start()
        frame = link.load_state(str(game.state_path(vs.state)))
    except Exception as exc:  # o app precisa ver o motivo, não um processo mudo
        channel.error(f"não abriu a partida: {exc}")
        return EXIT_FAIL
    channel.emit({"type": "hello", "mode": "versus", "game": game.id, "model": str(model)})
    stack = FrameStack(game.perception)
    obs = stack.reset(preprocess(frame.pixels, vs.viewport, game.perception))
    throttle, rtt = Throttle(args.fps), RttWindow()
    rng = np.random.default_rng()
    step = 0
    try:
        while not channel.stop.is_set():
            probs, value = policy_view(policy, obs)
            action = sample_action(probs, rng)
            for held, frames in game.inputs(action):
                frame = link.step(held, repeat=frames)
            obs = stack.push(preprocess(frame.pixels, vs.viewport, game.perception))
            rtt.add(link.last_rtt_ms)
            step += 1
            if throttle.ready():
                snapshot = decision(game, action, probs, value, {}, {}, 0, step)
                message = frame_message(
                    frame, obs[: game.perception.shape[0]], game.perception.grayscale, step, rtt
                )
                channel.emit(message | {"viewport": vs.viewport.as_list(), "policy": snapshot})
    except Exception as exc:  # erro do emulador vira estado visível no app
        channel.error(f"ponte caiu: {exc}")
        return EXIT_FAIL
    finally:
        inst.stop()
        channel.emit({"type": "stopped", "steps": step})
    return EXIT_OK


def register(sub: Any) -> None:
    pv = sub.add_parser("preview", help="worker do app: você joga e vê o que a rede veria e os sinais da RAM")
    pv.add_argument("game")
    pv.add_argument("--player", type=int, default=2, help="porta que a ponte segura (não a sua)")
    pv.add_argument("--fps", type=int, default=12)
    pv.set_defaults(func=cmd_preview)

    w = sub.add_parser("watch", help="worker do app: a IA joga em tempo real com a decisão de cada passo")
    w.add_argument("game")
    w.add_argument(
        "--model", default="latest", help="latest (treino em andamento, senão o Rival), champion ou .zip"
    )
    w.add_argument("--fps", type=int, default=12)
    w.add_argument("--speed", type=int, default=100)
    w.add_argument(
        "--deterministic", action="store_true", help="ação mais provável em vez de sortear como no treino"
    )
    w.set_defaults(func=cmd_watch)

    lv = sub.add_parser("live", help="worker do app: a IA joga com som e o overlay do OBS em 127.0.0.1")
    lv.add_argument("game")
    lv.add_argument("--port", type=int, default=18765)
    lv.add_argument("--fps", type=int, default=6, help="frames por segundo para o app")
    lv.add_argument("--overlay-fps", type=int, default=20)
    lv.add_argument("--mute", action="store_true")
    lv.add_argument("--force", action="store_true", help="abre mesmo sem o Rival jogar o mínimo")
    lv.add_argument(
        "--model",
        choices=("champion", "latest", "best"),
        default="champion",
        help="champion (o Rival), latest (checkpoint mais novo do treino em andamento; espera o primeiro) ou best "
        "(o checkpoint do treino que chegou mais longe)",
    )
    lv.set_defaults(func=cmd_live)

    pl = sub.add_parser("play", help="worker do app: você no P1 contra o Rival")
    pl.add_argument("game")
    pl.add_argument("--fps", type=int, default=12)
    pl.add_argument(
        "--watchdog-ms", type=int, default=150, help="sem resposta da IA nesse tempo, a porta dela solta"
    )
    pl.set_defaults(func=cmd_play)
