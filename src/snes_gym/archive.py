"""Arquivo de células, como no Go-Explore: todo trecho de uma fase não vencida em que um emulador do treino entra e
sobrevive `SURVIVE` passos vira largada, até `archive_variants` estados por célula (cada um com os inimigos noutra
posição). O papel `archive` larga da célula menos praticada a até `archive_back` da mais adiantada da fase: o peso de
cada uma cai com as vezes que já foi sorteada e com as tentativas que passaram por ela, então o trecho raro, logo antes
do perigo, fica com as tentativas que o começo da fase já gastou.

As células são as do termo `visit` de `archive_term`: as mesmas posições `at` e o mesmo lado `every`."""

from __future__ import annotations

import json
import math
import os
import random
import threading
import time
from pathlib import Path
from typing import Any

from snes_gym.game import GameDefinition, write_json_atomic
from snes_gym.statefiles import stored

FOLDER = "celulas"
INDEX = "celulas.json"
SURVIVE = 60
SAVE_EVERY = 30.0

_lock = threading.Lock()
_open: dict[Path, CellArchive] = {}


def archive_for(game: GameDefinition) -> CellArchive:
    """O mesmo arquivo para todos os emuladores do processo: as contagens ficam em memória e vão ao disco de tempos
    em tempos."""
    folder = game.states_dir / FOLDER
    with _lock:
        if folder not in _open:
            _open[folder] = CellArchive(folder)
        return _open[folder]


class CellArchive:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._lock = threading.Lock()
        self._writing = threading.Lock()
        self._cells: dict[str, dict[str, Any]] = {}
        self._starts: dict[str, dict[str, float]] = {}
        self._saved_at = 0.0
        try:
            raw = json.loads(stored(folder / INDEX).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = {}
        for key, cell in (raw.get("cells") or {}).items():
            states = [s for s in cell.get("states", []) if stored(folder.parent / s["name"]).is_file()]
            self._cells[key] = {**cell, "states": states}
            for s in states:
                self._starts[s["name"]] = {"level": cell["level"], "at": s["at"], "up": s["up"]}

    def start(self, name: str) -> dict[str, float] | None:
        """Fase, progresso e subida de uma largada do arquivo; None se não é dele."""
        return self._starts.get(name)

    def wants(self, level: int, cell: tuple[int, ...], variants: int) -> bool:
        with self._lock:
            found = self._cells.get(_key(level, cell))
            return found is None or len(found["states"]) < variants

    def seen(self, level: int, cell: tuple[int, ...]) -> None:
        with self._lock:
            found = self._cells.get(_key(level, cell))
            if found is not None:
                found["seen"] += 1
        self._save()

    def add(
        self,
        level: int,
        cell: tuple[int, ...],
        at: float,
        up: float,
        staged: Path,
        variants: int,
        prefix: str,
    ) -> str | None:
        """Publica o estado gravado na entrada da célula; None quando outro emulador já completou as variantes dela."""
        key = _key(level, cell)
        with self._lock:
            found = self._cells.setdefault(
                key, {"level": level, "at": at, "seen": 1, "chosen": 0, "states": []}
            )
            if len(found["states"]) >= variants or not stored(staged).is_file():
                stored(staged).unlink(missing_ok=True)
                return None
            taken = {s["name"] for s in found["states"]}
            name = next(
                n
                for n in (
                    f"{FOLDER}/{prefix}-cel{'x'.join(map(str, cell))}-{i}.State" for i in range(variants + 1)
                )
                if n not in taken
            )
            os.replace(stored(staged), stored(self.folder.parent / name))
            found["states"].append({"name": name, "at": round(at, 1), "up": round(up, 1)})
            self._starts[name] = {"level": level, "at": round(at, 1), "up": round(up, 1)}
        self._save(force=True)
        return name

    def pick(self, level: int, back: float, rng: random.Random | None = None) -> str | None:
        """Sorteia uma largada da fase, com peso maior para a célula pouco sorteada e pouco visitada."""
        with self._lock:
            here = [c for c in self._cells.values() if c["level"] == level and c["states"]]
            if not here:
                return None
            top = max(c["at"] for c in here)
            near = [c for c in here if c["at"] >= top - back]
            weights = [1 / math.sqrt(1 + c["chosen"]) + 1 / math.sqrt(1 + c["seen"]) for c in near]
            draw = rng or random
            cell = draw.choices(near, weights)[0]
            cell["chosen"] += 1
            name = str(draw.choice(cell["states"])["name"])
        self._save()
        return name

    def cells(self, level: int) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(c) for c in self._cells.values() if c["level"] == level]

    def _save(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._saved_at < SAVE_EVERY:
            return
        with self._writing:
            with self._lock:
                self._saved_at = now
                payload = {"cells": {k: {**c, "states": list(c["states"])} for k, c in self._cells.items()}}
            write_json_atomic(stored(self.folder / INDEX), payload)


def _key(level: int, cell: tuple[int, ...]) -> str:
    return ":".join(map(str, (level, *cell)))
