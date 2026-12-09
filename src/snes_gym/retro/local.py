"""Núcleo Snes9x dentro do próprio processo, com a mesma cara do RetroInstance: start() devolve um link que fala o
protocolo do host por chamada direta, sem socket nem memória nomeada. Um núcleo libretro por processo."""

from __future__ import annotations

from pathlib import Path

from snes_gym.bridge import protocol as p
from snes_gym.bridge.link import BizHawkLink, LinkError
from snes_gym.game import sha1_of
from snes_gym.paths import data_home
from snes_gym.retro.core import LibretroCore
from snes_gym.retro.host import Host


class LocalLink(BizHawkLink):
    def __init__(self, host: Host) -> None:
        self.host = host
        self.mmf_name = ""
        self.timeout_s = 0.0
        self._conn = None
        self._next_id = 1
        self._shot = b""
        self._read_frame = lambda _size: self._shot
        self.hello = p.parse_hello(host.hello())
        self.last_rtt_ms = 0.0

    def keep_shot(self, data: bytes) -> int:
        self._shot = data
        return len(data)

    def _request(self, build):  # type: ignore[no-untyped-def]
        if not self.host.running:
            raise LinkError("o núcleo já foi fechado")
        rid = self._next_id
        self._next_id += 1
        return p.parse_reply(self.host.handle(build(rid)), rid)

    def close(self) -> None:
        self.host.running = False


def connect(core: LibretroCore, player: int, rom_hash: str) -> LocalLink:
    links: list[LocalLink] = []
    host = Host(core, lambda data: links[0].keep_shot(data), player, rom_hash)
    links.append(LocalLink(host))
    return links[0]


class LocalInstance:
    def __init__(self, core: Path, rom: Path, workdir: Path, player: int = 1) -> None:
        self.core, self.rom, self.workdir, self.player = core, rom, workdir, player
        self.link: LocalLink | None = None

    def start(self) -> LocalLink:
        if self.link is not None:
            return self.link
        if not self.core.is_file():
            raise FileNotFoundError(f"núcleo Snes9x não encontrado: {self.core}")
        if not self.rom.is_file():
            raise FileNotFoundError(f"ROM não encontrada: {self.rom}")
        self.workdir.mkdir(parents=True, exist_ok=True)
        core = LibretroCore(self.core, self.rom, data_home() / "emu" / "snes9x-system", player=self.player)
        core.run(1, 0)
        self.link = connect(core, self.player, sha1_of(self.rom).upper())
        return self.link

    def stop(self) -> None:
        if self.link is not None:
            self.link.close()
