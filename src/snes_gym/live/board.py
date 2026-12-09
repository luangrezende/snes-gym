"""Estado da live: a tela, a decisão, as recompensas e os pesos do game.json em vigor, para o overlay do OBS."""

from __future__ import annotations

import bisect
import json
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from snes_gym.campaign import level_lengths
from snes_gym.game import SNES_BUTTONS, GameDefinition, RewardTerm
from snes_gym.live.notice import parse_goal
from snes_gym.training import rival


@dataclass(frozen=True, slots=True)
class Readiness:
    ready: bool
    reason: str
    progress: float
    minimum: float
    finished: bool
    version: int

    def view(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "reason": self.reason,
            "progress": round(self.progress, 1),
            "minimum": round(self.minimum, 1),
            "finished": self.finished,
            "version": self.version,
        }


def readiness(game: GameDefinition) -> Readiness:
    """A IA joga o mínimo quando o Rival passa uma fase, termina a largada ou chega ao `live.min_progress`."""
    minimum = game.live.min_progress
    meta = rival.current(game)
    if meta is None or rival.champion_model(game) is None:
        return Readiness(False, "o jogo ainda não tem Rival treinado", 0.0, minimum, False, 0)
    metrics = meta.get("metrics", {})
    finished = bool(metrics.get("finished", False)) or int(metrics.get("levels", 0)) > 0
    progress = float(metrics.get("progress", 0.0))
    version = int(meta.get("version", 0))
    if finished or progress >= minimum:
        return Readiness(True, "", progress, minimum, finished, version)
    label = game.progress.label or "progresso"
    reason = f"o Rival v{version} chega a {progress:.0f} {label}; a live pede {minimum:.0f}"
    return Readiness(False, reason, progress, minimum, finished, version)


def learning_view(game: GameDefinition) -> dict[str, Any]:
    """Como o Rival evoluiu de versão em versão e o treino que roda agora, se houver."""
    meta = rival.current(game) or {}
    versions = [
        {
            "version": int(h.get("version", 0)),
            "progress": round(float(h.get("progress", 0.0))),
            "finished": bool(h.get("finished", False)),
        }
        for h in meta.get("history", [])
    ]
    return {
        "versions": versions[-10:],
        "training": rival.training_summary(game),
        "curve": rival.learning_curve(game),
        "tournament": rival.tournament(game) if game.campaign.levels else None,
        "time": {"seconds": round(rival.training_seconds(game)), "at": time.time()},
        "lengths": {str(at): round(length) for at, length in level_lengths(game).items()},
    }


SNES_FPS = 60.0988
DEATHS_PER_LEVEL = 200


@dataclass(slots=True)
class Run:
    """Até onde a tentativa chegou e em que segundo, só nos pontos em que avançou."""

    episode: int
    level: int
    seconds: list[float]
    reach: list[float]

    def advance(self, second: float, progress: float) -> None:
        if not self.reach or progress > self.reach[-1]:
            self.seconds.append(second)
            self.reach.append(progress)

    def second_at(self, progress: float) -> float | None:
        i = bisect.bisect_left(self.reach, progress)
        return self.seconds[i] if i < len(self.reach) else None


class Tally:
    """Placar da live desde `since` (epoch): vitórias, derrotas, a sequência atual e o adversário que mais a
    derrotou. Luta que acaba por tempo não conta."""

    def __init__(self, since: float) -> None:
        self.since = since
        self.wins = self.losses = 0
        self.streak: tuple[str, int] = ("", 0)
        self.beaten_by: dict[str, int] = {}

    def add(self, outcome: str, level: str, t: float) -> None:
        if t < self.since or outcome not in ("finished", "failed"):
            return
        won = outcome == "finished"
        self.wins += won
        self.losses += not won
        kind = "win" if won else "loss"
        self.streak = (kind, self.streak[1] + 1 if self.streak[0] == kind else 1)
        if not won and level:
            self.beaten_by[level] = self.beaten_by.get(level, 0) + 1

    def view(self) -> dict[str, Any]:
        hardest = max(self.beaten_by.items(), key=lambda kv: kv[1], default=None)
        return {
            "wins": self.wins,
            "losses": self.losses,
            "streak": {"kind": self.streak[0], "count": self.streak[1]},
            "hardest": {"name": hardest[0], "losses": hardest[1]} if hardest else None,
        }


def day_start(now: float | None = None) -> float:
    local = time.localtime(time.time() if now is None else now)
    return time.mktime((local.tm_year, local.tm_mon, local.tm_mday, 0, 0, 0, 0, 0, -1))


def episode_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Cada linha do episodes.jsonl da live, lida em fluxo; linha truncada por queda no meio da escrita é ignorada."""
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return


def reward_rows(
    terms: list[RewardTerm], step_terms: dict[str, float], episode_terms: dict[str, float]
) -> list[dict[str, Any]]:
    return [
        {
            "id": t.id,
            "label": t.label or t.id,
            "kind": t.kind,
            "weight": t.weight,
            "enabled": t.enabled,
            "step": round(step_terms.get(t.id, 0.0), 4),
            "episode": round(episode_terms.get(t.id, 0.0), 3),
        }
        for t in terms
    ]


class FightPoints:
    """Pontos ganhos e perdidos na luta, somados a cada passo: termo que paga e cobra não se anula na conta."""

    def __init__(self) -> None:
        self.gained = 0.0
        self.lost = 0.0

    def add(self, step_terms: dict[str, float]) -> None:
        for amount in step_terms.values():
            if amount > 0:
                self.gained += amount
            else:
                self.lost += amount

    def view(self) -> dict[str, float]:
        return {"gained": round(self.gained, 2), "lost": round(self.lost, 2)}


def effect_weight(term: RewardTerm) -> float:
    """Peso com o sinal do que ele faz: num delta que só conta a perda, peso positivo tira pontos."""
    return -term.weight if term.kind == "delta" and term.clip == "loss" else term.weight


def term_changes(
    before: dict[str, tuple[str, float, bool, str]], after: dict[str, tuple[str, float, bool, str]]
) -> list[dict[str, Any]]:
    """O que mudou nos termos do game.json entre duas leituras, para o aviso da live."""
    changes: list[dict[str, Any]] = []
    for key, (label, weight, enabled, rule) in after.items():
        if key not in before:
            changes.append({"kind": "nova", "label": label, "new": weight})
            continue
        _, old_weight, old_enabled, old_rule = before[key]
        if enabled != old_enabled:
            changes.append({"kind": "ligada" if enabled else "desligada", "label": label})
        elif weight != old_weight:
            changes.append({"kind": "peso", "label": label, "old": old_weight, "new": weight})
        elif rule != old_rule:
            changes.append({"kind": "regra", "label": label})
    changes += [{"kind": "removida", "label": before[k][0]} for k in before if k not in after]
    return changes


class LiveBoard:
    """Último estado publicado; o servidor do overlay espera por versão nova em vez de consultar em laço."""

    def __init__(self, game: GameDefinition, ready: Readiness, history: int = 30) -> None:
        self._changed = threading.Condition()
        self._version = 0
        self._video = threading.Condition()
        self._video_seq = 0
        self._video_png = b""
        self._outcomes: deque[dict[str, Any]] = deque(maxlen=history)
        self._best: dict[int, float] = {}
        self._deaths: dict[int, deque[float]] = {}
        self._death_count: dict[int, int] = {}
        self._deaths_shown: int | None = None
        self._run: Run | None = None
        self._record_runs: dict[int, Run] = {}
        self._won = 0
        self._tally = Tally(day_start())
        self._terms: dict[str, tuple[str, float, bool]] | None = None
        self._changes = 0
        self.on_change: Callable[[list[dict[str, Any]]], None] | None = None
        self.game = game
        self._keys = {a.name: list(a.buttons) for a in game.actions}
        self._state: dict[str, Any] = {
            "game": game.name,
            "progress_label": game.progress.label or "progresso",
            "minimum": game.live.min_progress,
            "rival": ready.view(),
            "model": None,
            "buttons_layout": list(SNES_BUTTONS),
            "episode": 0,
            "step": 0,
            "progress": 0.0,
            "best": 0.0,
            "action": "",
            "buttons": [],
            "probs": [],
            "value": 0.0,
            "rewards": reward_rows(game.rewards, {}, {}),
            "episode_reward": 0.0,
            "episode_gained": 0.0,
            "episode_lost": 0.0,
            "outcomes": [],
            "deaths": [],
            "level_deaths": 0,
            "ghost": None,
            "won": 0,
            "tally": self._tally.view(),
            "moves": None,
            "change": None,
            "learning": {
                "versions": [],
                "training": None,
                "curve": {"points": [], "episodes": 0, "unit": "progress"},
                "time": {"seconds": 0, "at": time.time()},
                "lengths": {},
            },
            "frame": "",
            "video": False,
            "net_frames": game.perception.stack,
            "net": "",
            "attention": "",
            "notice": "",
            "goal": None,
            "started": time.time(),
        }

    def _publish(self, changes: dict[str, Any]) -> None:
        with self._changed:
            self._state.update(changes)
            self._version += 1
            self._changed.notify_all()

    def set_rival(self, ready: Readiness) -> None:
        self._publish({"rival": ready.view()})

    def set_model(self, model: dict[str, Any] | None) -> None:
        """A versão que joga agora e até onde ela chegou no treino, quando a live segue a melhor."""
        self._publish({"model": model})

    def set_notice(self, text: str) -> None:
        self._publish({"notice": text})

    def set_goal(self, text: str) -> None:
        self._publish({"goal": parse_goal(text)})

    def set_specials(self, specials: list[dict[str, Any]]) -> None:
        self._publish({"specials": specials})

    def set_moves(self, moves: dict[str, Any] | None) -> None:
        """Golpes e combos que a IA da live já fez (`live.moves.MoveLog`); None no jogo sem golpes definidos."""
        self._publish({"moves": moves})

    def set_learning(self, learning: dict[str, Any]) -> None:
        self._publish({"learning": learning})

    def update(
        self,
        *,
        frame_png: str,
        net_png: str = "",
        attention_png: str = "",
        network: dict[str, Any] | None = None,
        decision: dict[str, Any],
        rewards: list[RewardTerm],
    ) -> None:
        self._watch_terms(rewards)
        progress = float(decision.get("progress", 0.0))
        level = decision.get("level")
        at = level["index"] if level else 0
        self._best[at] = max(self._best.get(at, 0.0), progress)
        probs = [
            {**p, "buttons": self._keys.get(p["label"], [])}
            for p in sorted(decision.get("probs", []), key=lambda p: p["p"], reverse=True)
        ]
        episode_terms = decision.get("episode_terms", {})
        episode = int(decision.get("episode", 0))
        if self._run is None or self._run.episode != episode:
            self._run = Run(episode, at, [], [])
        second = float(decision.get("step", 0)) * self.game.action_repeat / SNES_FPS
        self._run.advance(second, progress)
        extra: dict[str, Any] = {"ghost": self._ghost(at, second)}
        if self._deaths_shown != at:
            self._deaths_shown = at
            extra["deaths"] = list(self._deaths.get(at, ()))
            extra["level_deaths"] = self._death_count.get(at, 0)
        self._publish(
            extra
            | {
                "frame": frame_png,
                "net": net_png,
                "attention": attention_png,
                "network": network or {},
                "episode": decision.get("episode", 0),
                "step": decision.get("step", 0),
                "progress": progress,
                "best": self._best[at],
                "level": level,
                "action": decision.get("action_label", ""),
                "buttons": decision.get("buttons", []),
                "probs": probs[:3],
                "value": decision.get("value", 0.0),
                "rewards": reward_rows(rewards, decision.get("reward_terms", {}), episode_terms),
                "episode_reward": round(sum(episode_terms.values()), 2),
                "episode_gained": decision.get("gained", 0.0),
                "episode_lost": decision.get("lost", 0.0),
            }
        )

    def _watch_terms(self, rewards: list[RewardTerm]) -> None:
        now = {
            t.id: (t.label or t.id, effect_weight(t), t.enabled, repr(replace(t, weight=0.0, enabled=True)))
            for t in rewards
        }
        if self._terms is not None and now != self._terms:
            changes = term_changes(self._terms, now)
            if changes:
                self._changes += 1
                self._publish({"change": {"seq": self._changes, "items": changes}})
                if self.on_change is not None:
                    self.on_change(changes)
        self._terms = now

    def _ghost(self, level: int, second: float) -> dict[str, Any] | None:
        """Segundos atrás (+) ou à frente (−) da tentativa recorde no ponto em que esta chegou; None além dele."""
        record = self._record_runs.get(level)
        if record is None or self._run is None or not self._run.reach:
            return None
        then = record.second_at(self._run.reach[-1])
        return {"delta": None if then is None else round(second - then, 2)}

    def _died(self, level: int, progress: float) -> None:
        self._deaths.setdefault(level, deque(maxlen=DEATHS_PER_LEVEL)).append(round(progress, 1))
        self._death_count[level] = self._death_count.get(level, 0) + 1

    def seed_deaths(self, episodes: Iterable[dict[str, Any]]) -> None:
        """Mortes de lives anteriores (episodes.jsonl), para o mapa não começar vazio, e o placar do dia."""
        for row in episodes:
            level = row.get("level")
            if row.get("outcome") == "failed":
                self._died(level["index"] if level else 0, float(row.get("progress", 0.0)))
            self._tally.add(
                str(row.get("outcome", "")), level["name"] if level else "", float(row.get("t", 0.0))
            )
        self._deaths_shown = None
        self._publish({"tally": self._tally.view()})

    def end_episode(self, episode: int, outcome: str, progress: float) -> None:
        run = self._run
        self._outcomes.append(
            {
                "episode": episode,
                "outcome": outcome or "limite",
                "progress": round(progress),
                "level": run.level if run is not None and run.episode == episode else None,
            }
        )
        self._won += outcome == "finished"
        at = run.level if run is not None and run.episode == episode else 0
        levels = self.game.campaign.levels
        self._tally.add(outcome, levels[at - 1].name if 1 <= at <= len(levels) else "", time.time())
        changes: dict[str, Any] = {
            "outcomes": list(self._outcomes),
            "won": self._won,
            "tally": self._tally.view(),
        }
        if run is not None and run.episode == episode:
            level = run.level
            if outcome == "failed":
                self._died(level, progress)
                changes["deaths"] = list(self._deaths[level])
                changes["level_deaths"] = self._death_count[level]
            record = self._record_runs.get(level)
            if run.reach and (record is None or run.reach[-1] > record.reach[-1]):
                self._record_runs[level] = run
        self._publish(changes)

    def push_video(self, png: bytes) -> None:
        """Cada quadro do emulador, sem passar pelo JSON: a tela do overlay anda a 60 fps."""
        first = self._video_seq == 0
        with self._video:
            self._video_png = png
            self._video_seq += 1
            self._video.notify_all()
        if first:
            self._publish({"video": True})

    def wait_video(self, after: int, timeout: float) -> tuple[int, bytes]:
        with self._video:
            self._video.wait_for(lambda: self._video_seq != after, timeout=timeout)
            return self._video_seq, self._video_png

    def snapshot(self) -> tuple[int, dict[str, Any]]:
        with self._changed:
            return self._version, dict(self._state)

    def wait(self, after: int, timeout: float) -> tuple[int, dict[str, Any]]:
        with self._changed:
            self._changed.wait_for(lambda: self._version != after, timeout=timeout)
            return self._version, dict(self._state)
