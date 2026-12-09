"""PPO real no jogo, com orçamento de tempo e de passos, checkpoint de retomada e relatório na pasta do run."""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from snes_gym.game import GameDefinition, GameError, write_json_atomic
from snes_gym.paths import now_tag, runs_dir
from snes_gym.training.widen import frame_channels, widen_actions, widen_inputs


@dataclass(slots=True)
class TrainConfig:
    minutes: float
    timesteps: int = 50_000_000
    envs: int = 4
    n_steps: int = 1024
    batch_size: int = 128
    n_epochs: int = 4
    learning_rate: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.1
    ent_coef: float = 0.01
    target_kl: float | None = 0.02
    seed: int = 0
    checkpoint_every: int = 50_000
    resume: str = ""
    tag: str = ""
    auto_promote: bool = True
    backend: str = ""
    vec: str = "threads"


def resume_overrides(cfg: TrainConfig) -> dict[str, Any]:
    """Taxa, teto de KL, exploração, desconto, passos e lote por atualização valem para este treino, não os gravados
    no modelo continuado."""
    return {
        "gamma": cfg.gamma,
        "n_steps": cfg.n_steps,
        "batch_size": cfg.batch_size,
        "learning_rate": cfg.learning_rate,
        "lr_schedule": lambda _progress: cfg.learning_rate,
        "target_kl": cfg.target_kl,
        "ent_coef": cfg.ent_coef,
    }


def _model(env: Any, cfg: TrainConfig, game: GameDefinition) -> Any:
    from stable_baselines3 import PPO

    if cfg.resume:
        custom = resume_overrides(cfg)
        source = cfg.resume
        earlier = PPO.load(source, device="cpu", custom_objects=custom)
        known = int(earlier.action_space.n)
        actions = widen_actions(earlier, int(env.action_space.n))
        if (
            widen_inputs(earlier, game.perception.shape[0], len(game.personas), frame_channels(game))
            or actions
        ):
            source = str(Path(tempfile.mkdtemp(prefix="snesgym-")) / "alargado.zip")
            earlier.save(source)
        model = PPO.load(source, env=env, device="auto", custom_objects=custom)
        model.widened_from = known if known != int(env.action_space.n) else None
        return model
    return PPO(
        "CnnPolicy",
        env,
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs,
        learning_rate=cfg.learning_rate,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef,
        target_kl=cfg.target_kl,
        seed=cfg.seed,
        device="auto",
        verbose=0,
    )


def train(game: GameDefinition, cfg: TrainConfig) -> dict[str, Any]:
    from stable_baselines3.common.monitor import Monitor

    from snes_gym import campaign, statefiles
    from snes_gym.reward import SHARED_CELLS, novelty_path
    from snes_gym.session import open_env, snes9x_blockers
    from snes_gym.training.telemetry import locked_log
    from snes_gym.training.vec import ThreadedVecEnv

    statefiles.use(cfg.backend)
    if statefiles.backend() == "snes9x" and (blockers := snes9x_blockers(game)):
        raise GameError(f"{game.name} ainda não treina no Snes9x direto: " + "; ".join(blockers))
    tag = cfg.tag or now_tag()
    run_dir = runs_dir() / f"{game.id}-{tag}"
    if not cfg.resume and (run_dir / "meta.json").exists():
        # Misturaria checkpoints e tentativas de outra IA na mesma pasta (a live seguiria o checkpoint velho).
        raise GameError(f"o run {run_dir.name} já existe: use outra --tag ou --resume")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "stop").unlink(missing_ok=True)
    assert game.path is not None
    campaign_log = locked_log(run_dir / "campaign.jsonl")
    SHARED_CELLS.load(novelty_path(game))
    emulator_log = locked_log(run_dir / "emulators.jsonl")
    if cfg.vec == "processes":
        return _train_with(
            game,
            cfg,
            tag,
            run_dir,
            campaign_log,
            *_process_envs(game, cfg, run_dir, campaign_log, emulator_log),
        )
    opened = []
    try:
        for i in range(max(cfg.envs, 1)):
            opened.append(
                open_env(
                    game,
                    run_dir / ("emuhawk" if i == 0 else f"emuhawk-{i}"),
                    hidden=True,
                    backend=cfg.backend,
                )
            )
            opened[-1][1].watch_definition(game.path)
            if game.campaign.levels:
                opened[-1][1].pool_fn = campaign.RoleStarts(game, i)
                opened[-1][1].on_finish = lambda e: campaign.record_next_level(e, campaign_log)
                opened[-1][1].on_step = campaign.CheckpointRecorder(game, campaign_log)
    except Exception:
        for inst, _ in opened:
            inst.stop()
        raise
    monitors = [
        Monitor(e, str(run_dir / ("monitor" if i == 0 else f"monitor-{i}")), info_keywords=("progress",))
        for i, (_, e) in enumerate(opened)
    ]

    def recover(i: int, error: str) -> None:
        inst, env_i = opened[i]
        inst.stop()
        env_i.link = inst.start()
        env_i.link.set_speed(game.speed_percent)
        emulator_log({"event": "restart", "env": i, "error": error, "start": env_i.start_state})

    vec = ThreadedVecEnv([lambda m=m: m for m in monitors], recover=recover)

    def close() -> None:
        vec.close()
        for inst, _ in opened:
            inst.stop()

    return _train_with(
        game,
        cfg,
        tag,
        run_dir,
        campaign_log,
        vec,
        [e for _, e in opened],
        lambda: sum(len(m.get_episode_rewards()) for m in monitors),
        close,
    )


def _process_envs(
    game: GameDefinition, cfg: TrainConfig, run_dir: Path, campaign_log: Any, emulator_log: Any
) -> tuple[Any, list[Any], Any, Any]:
    from snes_gym import statefiles
    from snes_gym.training.envworker import WorkerSpec
    from snes_gym.training.procvec import ProcessVecEnv

    if statefiles.backend() != "snes9x":
        raise GameError("--vec processes só com --backend snes9x (o núcleo roda dentro de cada processo)")
    if any(t.shared and t.enabled for t in game.rewards):
        raise GameError("--vec processes não divide células de novidade entre processos: use --vec threads")
    assert game.path is not None
    specs = [
        WorkerSpec(
            game.path,
            run_dir / ("emuhawk" if i == 0 else f"emuhawk-{i}"),
            run_dir / ("monitor.monitor.csv" if i == 0 else f"monitor-{i}.monitor.csv"),
            i,
        )
        for i in range(max(cfg.envs, 1))
    ]
    vec = ProcessVecEnv(
        specs,
        game,
        on_events=campaign_log,
        on_restart=lambda i, error: emulator_log({"event": "restart", "env": i, "error": error}),
    )
    return vec, vec.views, lambda: vec.episodes, vec.close


def _train_with(
    game: GameDefinition,
    cfg: TrainConfig,
    tag: str,
    run_dir: Path,
    campaign_log: Any,
    vec: Any,
    envs: list[Any],
    episodes: Any,
    close: Any,
) -> dict[str, Any]:
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

    from snes_gym.reward import SHARED_CELLS
    from snes_gym.training import rival
    from snes_gym.training.judge import CheckpointJudge
    from snes_gym.training.telemetry import TelemetryCallback, write_meta

    env = envs[0]
    write_meta(
        run_dir,
        game,
        {
            "run": tag,
            "minutes_budget": cfg.minutes,
            "resumed_from": cfg.resume or None,
            "config": asdict(cfg),
        },
    )
    model = _model(vec, cfg, game)
    if cfg.resume and getattr(model, "widened_from", None):
        campaign_log({"event": "actions_widened", "from": model.widened_from, "to": len(game.actions)})
    telemetry = TelemetryCallback(run_dir, env, envs=envs, deadline=time.monotonic() + cfg.minutes * 60)
    checkpoints = CheckpointCallback(
        save_freq=max(cfg.checkpoint_every // vec.num_envs, 1),
        save_path=str(run_dir / "checkpoints"),
        name_prefix="model",
    )
    started = time.perf_counter()
    steps_before = int(model.num_timesteps)
    failure = None
    report: dict[str, Any] = {}
    judge = CheckpointJudge(game, run_dir).start() if cfg.auto_promote else None
    try:
        model.learn(
            total_timesteps=cfg.timesteps,
            callback=CallbackList([telemetry, checkpoints]),
            reset_num_timesteps=not cfg.resume,
        )
    except Exception as exc:  # o modelo ainda é salvo; o motivo vai para o relatório que o app mostra
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed = time.perf_counter() - started
        model.save(run_dir / "model.zip")
        SHARED_CELLS.save()
        if judge is not None:
            judge.stop()
        trained = int(model.num_timesteps) - steps_before
        report = {
            "run": tag,
            "game": game.id,
            "timesteps": int(model.num_timesteps),
            "timesteps_this_run": trained,
            "minutes": round(elapsed / 60, 1),
            "steps_per_s": round(trained / max(elapsed, 1e-9), 1),
            "envs": vec.num_envs,
            "episodes": episodes(),
            "stopped_by_user": (run_dir / "stop").exists(),
            "error": failure,
            "emulator_restarts": vec.restarts,
            "telemetry_errors": telemetry.errors,
            "last_telemetry_error": telemetry.last_error or None,
            "device": str(model.device),
        }
        write_json_atomic(run_dir / "report.json", report)
        close()
    if cfg.auto_promote:
        report |= rival.promote_run(game, run_dir)
        write_json_atomic(run_dir / "report.json", report)
    return report


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    progress = [r["progress"] for r in rows]
    return {
        "episodes": len(rows),
        "progress_median": round(statistics.median(progress), 2),
        "progress_min": round(min(progress), 2),
        "progress_max": round(max(progress), 2),
        "reward_median": round(statistics.median(r["reward"] for r in rows), 2),
        "steps_median": statistics.median(r["steps"] for r in rows),
        "outcomes": {o: sum(r["outcome"] == o for r in rows) for o in {r["outcome"] for r in rows}},
    }


def play_episodes(
    game: GameDefinition, act: Any, episodes: int, seed: int, max_steps: int
) -> list[dict[str, Any]]:
    """Episódios da largada principal com a política dada (modelo ou baseline), para medir e comparar."""
    from snes_gym.paths import instance_dir
    from snes_gym.session import open_env

    inst, env = open_env(game, instance_dir(f"measure-{game.id}"), max_steps=max_steps)
    env.start_pool = game.start_states[:1]
    rows = []
    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            total, steps, info, done = 0.0, 0, {}, False
            while not done:
                obs, r, terminated, truncated, info = env.step(act(obs))
                total += r
                steps += 1
                done = terminated or truncated
            rows.append(
                {
                    "reward": total,
                    "progress": info["progress"],
                    "steps": steps,
                    "outcome": info.get("outcome", ""),
                }
            )
    finally:
        inst.stop()
    return rows


def write_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
