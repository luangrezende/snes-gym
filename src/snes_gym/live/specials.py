"""Golpes especiais que a IA da live já acertou: cada ação com sequência de botões é um especial, agrupado pela
primeira palavra do nome (as forças e os lados do mesmo golpe contam juntos). Acerto é um termo de variação do jogo
pagar prêmio em até `window` passos depois de apertar, sem outro golpe no meio: golpe comum apertado depois tira o
crédito do especial, senão o soco que acerta logo depois contaria como especial."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from snes_gym.game import GameDefinition, write_json_atomic

WINDOW_STEPS = 20
DIRECTIONS = frozenset({"Up", "Down", "Left", "Right"})


def family(name: str) -> str:
    return name.split()[0].capitalize() if name.split() else name


class Specials:
    def __init__(self, game: GameDefinition, path: Path, window: int = WINDOW_STEPS) -> None:
        self.path, self.window = path, window
        self.of_action = {i: family(a.name) for i, a in enumerate(game.actions) if a.sequence}
        self.names = list(dict.fromkeys(self.of_action.values()))
        self.plain_attacks = {
            i
            for i, a in enumerate(game.actions)
            if not a.sequence and any(b not in DIRECTIONS for b in a.buttons)
        }
        self.found: dict[str, dict[str, float]] = {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.found = {k: v for k, v in raw.items() if k in self.names}
        except (OSError, ValueError, AttributeError):
            pass
        self._pending: tuple[str, int] | None = None
        self._step = 0

    def step(self, action: int, reward_terms: dict[str, float], hit_terms: set[str]) -> str | None:
        """Conta o passo; devolve o especial que acabou de acertar."""
        self._step += 1
        if action in self.of_action:
            self._pending = (self.of_action[action], self._step)
        elif action in self.plain_attacks:
            self._pending = None
        landed = any(reward_terms.get(t, 0.0) > 0 for t in hit_terms)
        if not landed or self._pending is None:
            return None
        name, at = self._pending
        self._pending = None
        if self._step - at > self.window:
            return None
        entry = self.found.setdefault(name, {"first": time.time(), "hits": 0})
        entry["hits"] += 1
        write_json_atomic(self.path, self.found)
        return name

    def view(self) -> list[dict[str, Any]]:
        return [
            {
                "name": n,
                "hits": int(self.found.get(n, {}).get("hits", 0)),
                "first": self.found.get(n, {}).get("first"),
            }
            for n in self.names
        ]
