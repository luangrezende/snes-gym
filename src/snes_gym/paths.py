from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BRIDGE_LUA = REPO / "src" / "lua" / "bridge.lua"


def data_home() -> Path:
    override = os.environ.get("SNES_GYM_HOME")
    if override:
        return Path(override)
    return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "SnesGym"


def games_dir() -> Path:
    return data_home() / "games"


def game_dir(game_id: str) -> Path:
    return games_dir() / game_id


def runs_dir() -> Path:
    return data_home() / "runs"


def now_tag() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def instance_dir(prefix: str) -> Path:
    return data_home() / "instances" / f"{prefix}-{now_tag()}"


@dataclass(slots=True)
class Settings:
    emuhawk_path: str = ""
    snes9x_core_path: str = ""

    @classmethod
    def load(cls) -> Settings:
        path = data_home() / "settings.json"
        if not path.is_file():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})

    def save(self) -> Path:
        path = data_home() / "settings.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path

    def snes9x_core(self) -> Path | None:
        path = Path(self.snes9x_core_path) if self.snes9x_core_path else None
        return path if path is not None and path.is_file() else None

    def emuhawk(self) -> Path | None:
        return Path(self.emuhawk_path) if self.emuhawk_path and Path(self.emuhawk_path).is_file() else None
