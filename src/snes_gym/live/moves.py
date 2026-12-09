"""Golpes e combos da IA da live, lidos dos sinais da RAM só para mostrar: a rede nunca vê RAM e nada disso paga
recompensa. Um golpe conta quando a expressão dele passa a valer e acerta se o dano causado (`combo.dealt`) subir em
até `window` passos; golpes com no máximo `combo.gap` passos entre si formam um combo. O registro atravessa sessões
num JSON da pasta da live."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from snes_gym.expr import Expr
from snes_gym.game import GameDefinition, write_json_atomic

WINDOW_STEPS = 6


class MoveLog:
    def __init__(self, game: GameDefinition, path: Path, window: int = WINDOW_STEPS) -> None:
        self.path, self.window = path, window
        self.moves = [(m.name, m.kind, Expr(m.when)) for m in game.moves]
        self.dealt = Expr(game.combo.dealt) if game.combo else None
        self.gap = game.combo.gap if game.combo else 0
        self.taken = Expr(game.combo.taken) if game.combo and game.combo.taken else None
        self._last_taken: float | None = None
        self.min_hits = game.combo.min_hits if game.combo else 2
        self.found: dict[str, dict[str, Any]] = {
            n: {"used": 0, "hits": 0, "first": None} for n, _, _ in self.moves
        }
        self.combos: dict[str, int] = {"best": 0, "count": 0}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            for name, entry in raw.get("moves", {}).items():
                if name in self.found:
                    self.found[name].update(entry)
            self.combos.update({k: int(v) for k, v in raw.get("combos", {}).items() if k in self.combos})
        except (OSError, ValueError, AttributeError, TypeError):
            pass
        self._was = {n: False for n, _, _ in self.moves}
        self._pending: dict[str, int] = {}
        self._last_dealt: float | None = None
        self._last_hit = 0
        self._hits = 0
        self._step = 0
        self._prev: dict[str, float] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.moves) or self.dealt is not None

    def step(self, values: dict[str, float]) -> list[dict[str, Any]]:
        """Um passo da live; devolve o que aconteceu de novo (golpe acertado pela 1ª vez, combo terminado)."""
        if not self.enabled:
            return []
        self._step += 1
        events: list[dict[str, Any]] = []
        changed = False
        env = {**values, **self._prev}
        self._prev = {f"{k}_prev": v for k, v in values.items()}
        for name, kind, when in self.moves:
            now = bool(when(env))
            if now and not self._was[name]:
                self.found[name]["used"] += 1
                changed = True
                if kind == "finisher":
                    self._land(name, events)
                else:
                    self._pending[name] = self._step
            self._was[name] = now
        landed = False
        if self.dealt is not None:
            dealt = float(self.dealt(values))
            if self.taken is not None:
                taken = float(self.taken(values))
                if self._last_taken is not None and taken > self._last_taken:
                    changed |= self._close(events)
                self._last_taken = taken
            if self._last_dealt is not None and dealt < self._last_dealt:
                changed |= self._close(events)
            landed = self._last_dealt is not None and dealt > self._last_dealt
            self._last_dealt = dealt
        for name, at in list(self._pending.items()):
            if self._step - at > self.window:
                del self._pending[name]
            elif landed:
                del self._pending[name]
                self._land(name, events)
        if self.dealt is not None:
            if self._hits and self._step - self._last_hit > self.gap:
                changed |= self._close(events)
            if landed:
                self._hits += 1
                self._last_hit = self._step
        if changed or events:
            write_json_atomic(self.path, {"moves": self.found, "combos": self.combos})
        return events

    def _land(self, name: str, events: list[dict[str, Any]]) -> None:
        entry = self.found[name]
        entry["hits"] += 1
        if entry["first"] is None:
            entry["first"] = time.time()
            events.append({"type": "move", "name": name})

    def _close(self, events: list[dict[str, Any]]) -> bool:
        hits, self._hits = self._hits, 0
        if hits < self.min_hits:
            return False
        record = hits > self.combos["best"]
        self.combos["count"] += 1
        self.combos["best"] = max(self.combos["best"], hits)
        events.append({"type": "combo", "hits": hits, "record": record})
        return True

    def view(self) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        return {
            "moves": [
                {"name": n, "kind": k, "used": int(self.found[n]["used"]), "hits": int(self.found[n]["hits"])}
                for n, k, _ in self.moves
            ],
            "combo": {"now": self._hits, **self.combos} if self.dealt is not None else None,
        }
