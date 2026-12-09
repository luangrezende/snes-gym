"""Onde ficam os savestates do emulador deste processo. O Snes9x direto grava num formato só dele, na subpasta
`snes9x/` ao lado do caminho pedido; o EmuHawk, no próprio caminho. Quem confere, move, copia ou apaga um savestate
pelo Python (campanha, arquivo de células) passa por `stored`, para enxergar o mesmo arquivo que o emulador gravou.

O emulador vem de `SNES_GYM_BACKEND` ou de `use` (o treino chama com o `--backend` dele)."""

from __future__ import annotations

import os
from pathlib import Path

BACKENDS = ("emuhawk", "snes9x")
BACKEND_ENV = "SNES_GYM_BACKEND"
FOLDER = "snes9x"

_chosen = ""


def use(backend: str) -> None:
    global _chosen
    if backend and backend not in BACKENDS:
        raise ValueError(f"backend {backend}: use {' ou '.join(BACKENDS)}")
    _chosen = backend


def backend() -> str:
    return _chosen or os.environ.get(BACKEND_ENV, "") or "emuhawk"


def stored(path: Path, flavor: str = "") -> Path:
    return path.parent / FOLDER / path.name if (flavor or backend()) == "snes9x" else path
