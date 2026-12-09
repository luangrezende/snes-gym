"""Instância do Snes9x direto com a mesma cara do EmuHawkInstance: start() devolve o BizHawkLink conectado."""

from __future__ import annotations

import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from snes_gym.bridge.launcher import _kill_with_parent, priority_flags
from snes_gym.bridge.link import BizHawkLink
from snes_gym.paths import data_home


@dataclass
class RetroInstance:
    core: Path
    rom: Path
    workdir: Path
    player: int = 1
    hidden: bool = True
    link: BizHawkLink | None = field(default=None, init=False)
    process: subprocess.Popen[bytes] | None = field(default=None, init=False)
    job: object | None = field(default=None, init=False)

    def command(self, port: int, mmf_name: str) -> list[str]:
        return [
            sys.executable,
            "-m",
            "snes_gym.retro.host",
            f"--port={port}",
            f"--mmf={mmf_name}",
            f"--rom={self.rom}",
            f"--core={self.core}",
            f"--system-dir={data_home() / 'emu' / 'snes9x-system'}",
            f"--player={self.player}",
        ]

    def start(self, connect_timeout_s: float = 60.0) -> BizHawkLink:
        if not self.core.is_file():
            raise FileNotFoundError(f"núcleo Snes9x não encontrado: {self.core}")
        if not self.rom.is_file():
            raise FileNotFoundError(f"ROM não encontrada: {self.rom}")
        self.workdir.mkdir(parents=True, exist_ok=True)
        mmf_name = f"snes-gym-{uuid.uuid4().hex[:12]}"
        link = BizHawkLink(mmf_name=mmf_name)
        with (self.workdir / "snes9x.log").open("ab") as log:
            self.process = subprocess.Popen(
                self.command(link.port, mmf_name),
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=priority_flags(live=False, hidden=self.hidden)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        self.job = _kill_with_parent(self.process)
        try:
            link.accept(timeout_s=connect_timeout_s)
        except Exception:
            link.close()
            self.stop()
            raise
        self.link = link
        return link

    def stop(self, grace_s: float = 10.0) -> None:
        if self.link is not None:
            self.link.close()
            self.link = None
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=grace_s)
        self.process = None
        if self.job is not None:
            import ctypes

            ctypes.WinDLL("kernel32").CloseHandle(self.job)
            self.job = None
