"""Rival: o modelo campeão de cada jogo, usado para assistir, continuar treinando e jogar contra você.

Só vira campeão quem é melhor medido no jogo: episódios completos da largada principal, com a ação sorteada pelas
probabilidades da policy, como no treino. Com campanha, mede fase a fase: quem termina mais fases seguidas vence, e
no empate decide a fase em que os dois param. A ação mais provável sozinha joga bem pior que o treino (a policy aprende a
distribuição, não um caminho único), então cada episódio sorteia e vale o do meio. Cada promoção guarda a versão
anterior.
"""

from __future__ import annotations

import bisect
import json
import os
import re
import shutil
import statistics
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from snes_gym.game import GameDefinition, write_json_atomic
from snes_gym.paths import instance_dir, runs_dir

SNES_FPS = 60.0
METHOD = "sorteio-fases"


@dataclass(frozen=True, slots=True)
class Metrics:
    finished: bool
    progress: float
    steps: int
    penalty_steps: int
    frames_per_step: int = 4
    penalty_seconds_per_percent: float = 0.0
    levels: int = 0

    @property
    def seconds(self) -> float:
        return self.steps * self.frames_per_step / SNES_FPS

    @property
    def penalty_percent(self) -> float:
        return 100.0 * self.penalty_steps / max(1, self.steps)

    @property
    def score(self) -> float:
        """Menor é melhor; só comparável entre episódios terminados."""
        return self.seconds + self.penalty_seconds_per_percent * self.penalty_percent

    def view(self) -> dict[str, Any]:
        return {
            "finished": self.finished,
            "progress": round(self.progress, 1),
            "steps": self.steps,
            "seconds": round(self.seconds, 1),
            "penalty_percent": round(self.penalty_percent, 1),
            "levels": self.levels,
        }


def is_better(candidate: Metrics, champion: Metrics | None) -> bool:
    if champion is None:
        return candidate.finished or candidate.progress > 0
    if candidate.levels != champion.levels:
        return candidate.levels > champion.levels
    if candidate.finished != champion.finished:
        return candidate.finished
    if not candidate.finished:
        return candidate.progress > champion.progress
    return candidate.score < champion.score


def median_episode(results: list[Metrics]) -> Metrics:
    ranked = sorted(results, key=lambda r: (not r.finished, r.score if r.finished else -r.progress))
    return ranked[len(ranked) // 2]


def rival_dir(game: GameDefinition) -> Path:
    return game.folder / "rival"


def champion_model(game: GameDefinition) -> Path | None:
    path = rival_dir(game) / "champion.zip"
    return path if path.is_file() else None


def active_runs(game: GameDefinition, active_s: float = 120.0) -> list[Path]:
    """Treinos deste jogo que ainda escrevem telemetria, o mais recente primeiro."""
    now = time.time()
    lives = [
        live for live in runs_dir().glob(f"{game.id}-*/live.json") if now - live.stat().st_mtime <= active_s
    ]
    return [live.parent for live in sorted(lives, key=lambda p: p.stat().st_mtime, reverse=True)]


def training_model(game: GameDefinition) -> Path | None:
    """Checkpoint mais novo do treino em andamento deste jogo; sem treino ativo, nenhum."""
    now = time.time()
    active = active_runs(game)
    # Checkpoint recém-criado pode estar no meio da escrita.
    found = [
        c
        for run in active
        for c in (run / "checkpoints").glob("model_*.zip")
        if now - c.stat().st_mtime >= 10
    ]
    return max(found, key=lambda c: c.stat().st_mtime, default=None)


def training_summary(game: GameDefinition, recent: int = 100) -> dict[str, Any] | None:
    """Quanto o treino em andamento já jogou e onde as tentativas recentes chegam."""
    runs = active_runs(game)
    if not runs:
        return None
    run = runs[0]
    try:
        live = json.loads((run / "live.json").read_text(encoding="utf-8"))
        lines = (run / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return None
    progress = [float(json.loads(line).get("progress", 0.0)) for line in lines[-recent:] if line.strip()]
    screens = int(live.get("screens", 0))
    steps_per_s = float(live.get("steps_per_s", 0.0))
    return {
        "run": run.name.removeprefix(f"{game.id}-"),
        "timesteps": int(live.get("timesteps", 0)),
        "steps_per_s": steps_per_s,
        "episodes": len(lines),
        "recent_median": round(statistics.median(progress)) if progress else 0,
        "recent_best": round(max(progress)) if progress else 0,
        "screens": screens,
        "roles": list(live.get("roles") or []),
        "personas": list(live.get("personas") or []),
        "persona_scores": persona_scores(lines, time.time() - PERSONA_WINDOW_S),
        "speed": round(steps_per_s * game.action_repeat / SNES_FPS / max(screens, 1), 1),
        "next_version_at": next_version_at(
            run, int(live.get("timesteps", 0)), steps_per_s, float(live.get("t") or time.time())
        ),
    }


def checkpoint_steps(path: Path) -> int:
    found = re.search(r"_(\d+)_steps", path.name)
    return int(found.group(1)) if found else 0


def next_version_at(run: Path, timesteps: int, steps_per_s: float, measured_at: float) -> float | None:
    """Quando o treino grava o próximo checkpoint. O SB3 grava a cada `checkpoint_every // envs` chamadas contadas
    desde o início deste run, então a próxima vem um intervalo depois da última gravada. Com duas gravações, o
    intervalo é o tempo real entre elas: a média de passos/s não serve, porque o treino coleta mais rápido que ela e
    para durante a atualização da rede. `measured_at` é o instante da leitura de `timesteps`."""
    try:
        config = json.loads((run / "meta.json").read_text(encoding="utf-8")).get("config", {})
    except (OSError, ValueError):
        return None
    envs = max(int(config.get("envs", 1)), 1)
    stride = max(int(config.get("checkpoint_every", 0)) // envs, 1) * envs
    saves: list[tuple[int, float]] = []
    for p in (run / "checkpoints").glob("model_*_steps.zip"):
        try:
            saves.append((checkpoint_steps(p), p.stat().st_mtime))
        except OSError:
            continue
    saves.sort()
    if not saves or saves[-1][0] <= 0:
        return None
    (prev_steps, prev_t), (last_steps, last_t) = (saves[-2] if len(saves) > 1 else (0, 0.0)), saves[-1]
    if prev_steps > 0 and last_steps - prev_steps == stride and last_t > prev_t:
        return last_t + (last_t - prev_t)
    if steps_per_s <= 0:
        return None
    upcoming = last_steps + stride
    if timesteps >= upcoming:
        upcoming += stride * ((timesteps - upcoming) // stride + 1)
    return measured_at + (upcoming - timesteps) / steps_per_s


def judged_rows(run_dir: Path) -> list[dict[str, Any]]:
    """Vereditos que o juiz deu durante o treino deste run; tentativa que falhou não conta."""
    path = run_dir / "promotion.jsonl"
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if "error" not in r]


def lineage(game: GameDefinition) -> list[tuple[Path, float]]:
    """Runs da rede em uso (pasta e início), do treino começado do zero até o mais novo, seguindo de quem cada treino
    retomou: o treino sem `--resume` é uma IA nova, e um ramo abandonado (retomar de um modelo mais antigo) sai do
    tempo, da curva e da escolha da melhor versão."""
    runs: dict[str, tuple[Path, float, str, bool]] = {}
    for meta in runs_dir().glob(f"{game.id}-*/meta.json"):
        try:
            raw = json.loads(meta.read_text(encoding="utf-8"))
            started = float(raw.get("started", 0.0))
        except (OSError, ValueError, TypeError):
            continue
        resumed = str(raw.get("resumed_from") or "")
        runs[meta.parent.name] = (meta.parent, started, resumed, "resumed_from" in raw and not resumed)
    if not runs:
        return []
    order = sorted(runs.values(), key=lambda r: r[1])
    chain = [order[-1]]
    while not chain[-1][3]:
        parent = _parent_run(chain[-1][2], runs)
        if parent is None or parent in chain:
            # Retomado de fora dos runs (o Rival): vale a ordem de início até o último treino do zero.
            earlier = [r for r in order if r[1] < chain[-1][1]]
            fresh = [i for i, r in enumerate(earlier) if r[3]]
            chain += reversed(earlier[fresh[-1] if fresh else 0 :])
            break
        chain.append(parent)
    return [(run, started) for run, started, _, _ in reversed(chain)]


def _parent_run(
    resumed: str, runs: dict[str, tuple[Path, float, str, bool]]
) -> tuple[Path, float, str, bool] | None:
    """O run dono do modelo retomado: `<run>/model.zip` ou `<run>/checkpoints/model_N_steps.zip`."""
    if not resumed:
        return None
    path = Path(resumed.replace("\\", "/"))
    return next((runs[p.name] for p in (path.parent, path.parent.parent) if p.name in runs), None)


def learning_curve(game: GameDefinition, buckets: int = 24) -> dict[str, Any]:
    """Por trecho das tentativas da linhagem atual, na ordem em que aconteceram: com campanha, até onde no jogo a
    melhor do trecho chegou saindo do começo de uma fase, em fases (o progresso cru mistura fases e largadas no meio
    delas); sem campanha, a mediana do progresso. Campanha de ordem sorteada (luta): a posição no arquivo não é
    distância no jogo, então vale a porcentagem de vitórias do trecho."""
    from snes_gym.campaign import position_reader

    shuffled = any(lv.when for lv in game.campaign.levels)
    read = None if shuffled else position_reader(game)
    unit = "vitorias" if shuffled else "fase" if read else "progress"
    values: list[float] = []
    episodes = 0
    for run, _ in lineage(game):
        path = run / "episodes.jsonl"
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            episodes += 1
            if shuffled:
                values.append(100.0 if row.get("outcome") == "finished" else 0.0)
                continue
            value = read(row) if read else float(row.get("progress", 0.0))
            if value is not None:
                values.append(value)
    if not values:
        return {"points": [], "episodes": episodes, "unit": unit}
    size = max(1, len(values) // buckets)
    chunks = [values[i : i + size] for i in range(0, len(values) - size + 1, size)][-buckets:]
    if shuffled:
        points = [round(statistics.fmean(c), 1) for c in chunks]
    elif read:
        points = [round(max(c), 2) for c in chunks]
    else:
        points = [round(statistics.median(c)) for c in chunks]
    return {"points": points, "episodes": episodes, "unit": unit}


PERSONA_WINDOW_S = 3600.0
_tournament_cache: dict[str, tuple[tuple, dict[str, Any]]] = {}


def tournament(game: GameDefinition) -> dict[str, Any]:
    """Tentativas e vitórias da IA em uso contra cada fase da campanha, somando toda a linhagem desde o zero; o muro
    é a fase com mais tentativas (onde o treino mais pratica porque mais perde)."""
    from snes_gym.campaign import start_level

    levels = game.campaign.levels
    paths = [run / "episodes.jsonl" for run, _ in lineage(game)]
    stamp = tuple((str(p), *(lambda s: (s.st_mtime, s.st_size))(p.stat())) for p in paths if p.is_file())
    cached = _tournament_cache.get(game.id)
    if cached and cached[0] == stamp:
        return cached[1]
    level_of = start_level(game)
    tries, wins = [0] * len(levels), [0] * len(levels)
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            level = level_of(str(row.get("start", "")))
            if level is None:
                continue
            tries[level] += 1
            wins[level] += row.get("outcome") == "finished"
    view = {
        "levels": [
            {"name": lv.name, "tries": t, "wins": w} for lv, t, w in zip(levels, tries, wins, strict=True)
        ],
        "wall": max(range(len(levels)), key=lambda i: tries[i]) if any(tries) else None,
    }
    _tournament_cache[game.id] = (stamp, view)
    return view


def persona_scores(lines: list[str], since: float) -> dict[str, dict[str, int]]:
    """Tentativas e vitórias por personalidade desde `since`; sem personalidade, a chave é vazia."""
    scores: dict[str, dict[str, int]] = {}
    for line in reversed(lines):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if float(row.get("t", 0.0)) < since:
            break
        if "persona" not in row:
            continue
        score = scores.setdefault(str(row["persona"] or ""), {"tries": 0, "wins": 0})
        score["tries"] += 1
        score["wins"] += row.get("outcome") == "finished"
    return scores


CHECKPOINT = re.compile(r"model_(\d+)_steps\.zip$")
MIN_ATTEMPTS = 20


@dataclass(frozen=True, slots=True)
class Reach:
    model: Path
    steps: int
    reach: float
    unit: str

    def view(self) -> dict[str, Any]:
        return {"steps": self.steps, "reach": self.reach, "unit": self.unit}


def best_checkpoint(game: GameDefinition, min_attempts: int = MIN_ATTEMPTS) -> Reach | None:
    """Checkpoint da linhagem atual que chegou mais longe: cada tentativa conta para o último checkpoint gravado antes
    dela no mesmo treino (pelos timesteps; o treino retomado roda outra rede desde o começo, mesmo que alargada), e a
    nota é até onde a melhor delas chegou (`learning_curve`). Checkpoint com menos de `min_attempts` tentativas
    medidas ainda não entra; no empate vale o mais novo. Tentativas anteriores a `measured_since` não contam."""
    from snes_gym.campaign import position_reader

    read = position_reader(game)
    since = game.campaign.measured_since
    now = time.time()
    rated: list[tuple[float, int, Path]] = []
    for run, _ in lineage(game):
        found: list[tuple[int, Path]] = []
        for model in (run / "checkpoints").glob("model_*_steps.zip"):
            match = CHECKPOINT.search(model.name)
            try:
                # Checkpoint recém-criado pode estar no meio da escrita.
                settled = now - model.stat().st_mtime >= 10
            except OSError:
                continue
            if match and settled:
                found.append((int(match.group(1)), model))
        if not found:
            continue
        found.sort()
        starts = [steps for steps, _ in found]
        windows: dict[int, list[float]] = {}
        try:
            lines = (run / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for line in lines:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if float(row.get("t", now)) < since:
                continue
            value = read(row) if read else float(row.get("progress", 0.0))
            at = bisect.bisect_left(starts, int(row.get("timesteps", 0))) - 1
            if value is not None and at >= 0:
                windows.setdefault(at, []).append(value)
        rated += [(max(v), found[i][0], found[i][1]) for i, v in windows.items() if len(v) >= min_attempts]
    if not rated:
        return None
    reach, steps, model = max(rated)
    return Reach(model, steps, round(reach, 2), "fase" if read else "progress")


def training_seconds(game: GameDefinition) -> float:
    """Tempo somado dos treinos da linhagem atual, do início de cada run até a última tentativa gravada."""
    total = 0.0
    for run, started in lineage(game):
        try:
            last = max(
                (p.stat().st_mtime for p in (run / "episodes.jsonl", run / "live.json") if p.exists()),
                default=0.0,
            )
        except OSError:
            continue
        if started > 0:
            total += max(0.0, last - started)
    return total


def watch_model(game: GameDefinition) -> Path | None:
    return training_model(game) or champion_model(game)


def current(game: GameDefinition) -> dict[str, Any] | None:
    meta = rival_dir(game) / "champion.json"
    return json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else None


def evaluate(game: GameDefinition, model_path: str) -> Metrics:

    from snes_gym.session import open_env
    from snes_gym.training.widen import load_game_policy

    model = load_game_policy(model_path, game)
    inst, env = open_env(game, instance_dir(f"eval-{game.id}"), max_steps=game.evaluation.max_steps)
    try:
        playable = [lv for lv in game.campaign.levels if game.state_path(lv.states[0]).is_file()]
        if not playable:
            return median_episode(_episodes(game, env, model, game.start_states[0]))
        passed = 0
        for level in playable:
            result = median_episode(_episodes(game, env, model, level.states[0]))
            passed += result.finished
            if not result.finished:
                break
        return replace(result, levels=passed)
    finally:
        inst.stop()


def _episodes(game: GameDefinition, env: Any, model: Any, state: str) -> list[Metrics]:
    ev = game.evaluation
    env.pool_fn = None
    env.start_pool = [state]
    results: list[Metrics] = []
    for episode in range(ev.episodes):
        model.set_random_seed(episode)
        obs, _ = env.reset(seed=episode)
        steps = penalty = 0
        info: dict[str, Any] = {}
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(int(model.predict(obs, deterministic=False)[0]))
            steps += 1
            penalty += ev.penalty_term in info["active"]
            done = terminated or truncated
        results.append(
            Metrics(
                info.get("outcome") == "finished",
                float(info["progress"]),
                steps,
                penalty,
                game.action_repeat,
                ev.penalty_seconds_per_percent,
            )
        )
    return results


def _raw(m: Metrics) -> dict[str, Any]:
    return {
        "finished": m.finished,
        "progress": m.progress,
        "steps": m.steps,
        "penalty_steps": m.penalty_steps,
        "levels": m.levels,
    }


def _stored(game: GameDefinition, raw: dict[str, Any]) -> Metrics:
    return Metrics(
        bool(raw["finished"]),
        float(raw["progress"]),
        int(raw["steps"]),
        int(raw["penalty_steps"]),
        game.action_repeat,
        game.evaluation.penalty_seconds_per_percent,
        int(raw.get("levels", 0)),
    )


def consider(game: GameDefinition, model_path: str, source: str, name: str = "Rival") -> dict[str, Any]:
    """Avalia o candidato e promove se for melhor que o campeão; devolve o veredito com as duas medidas."""
    candidate = evaluate(game, model_path)
    champ = current(game)
    champ_metrics = _stored(game, champ["metrics"]) if champ else None
    if champ and champ.get("method") != METHOD:
        champ_metrics = evaluate(game, str(rival_dir(game) / "champion.zip"))
        champ = {
            **champ,
            "method": METHOD,
            "metrics": _raw(champ_metrics),
            "metrics_view": champ_metrics.view(),
        }
        write_json_atomic(rival_dir(game) / "champion.json", champ)
    promoted = is_better(candidate, champ_metrics)
    verdict: dict[str, Any] = {
        "model": model_path,
        "candidate": candidate.view(),
        "champion_before": champ_metrics.view() if champ_metrics else None,
        "promoted": promoted,
    }
    if promoted:
        folder = rival_dir(game)
        folder.mkdir(parents=True, exist_ok=True)
        version = champ["version"] + 1 if champ else 1
        if champ:
            shutil.copy2(folder / "champion.zip", folder / f"champion-v{champ['version']}.zip")
        # A live recarrega o campeão pela data do arquivo: a troca tem que ser inteira, nunca um zip pela metade.
        staged = folder / "champion.zip.tmp"
        shutil.copy2(model_path, staged)
        os.replace(staged, folder / "champion.zip")
        entry = {"version": version, "source": source, "promoted_at": time.time(), **candidate.view()}
        write_json_atomic(
            folder / "champion.json",
            {
                "name": champ.get("name", name) if champ else name,
                "version": version,
                "source": source,
                "promoted_at": entry["promoted_at"],
                "method": METHOD,
                "metrics": _raw(candidate),
                "metrics_view": candidate.view(),
                "history": (champ.get("history", []) if champ else []) + [entry],
            },
        )
    return verdict


def promote_run(game: GameDefinition, run_dir: Path) -> dict[str, Any]:
    """Avalia o modelo final e os checkpoints do run contra o campeão, em ordem; o que o juiz já avaliou durante o
    treino entra no relatório sem rodar de novo."""
    checkpoints = sorted((run_dir / "checkpoints").glob("model_*.zip"), key=checkpoint_steps)
    earlier = judged_rows(run_dir)
    judged = {r["source"] for r in earlier}
    candidates = [run_dir / "model.zip", *checkpoints]
    verdicts = earlier + [
        consider(game, str(c), source=f"{run_dir.name}/{c.name}")
        for c in candidates
        if c.is_file() and f"{run_dir.name}/{c.name}" not in judged
    ]
    after = current(game)
    return {
        "promotion": [{k: x for k, x in vd.items() if k != "champion_before"} for vd in verdicts],
        "champion_after": after.get("metrics_view") if after else None,
    }
