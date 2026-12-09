"""Processo que hospeda o núcleo Snes9x e fala o protocolo 3 do src/lua/bridge.lua: o BizHawkLink não sabe se do
outro lado está o EmuHawk ou este host.

Savestates ficam na subpasta `snes9x/` ao lado do caminho pedido, num formato próprio com a tela junto (o núcleo não
redesenha ao carregar); os do EmuHawk nunca são lidos nem sobrescritos.
"""

from __future__ import annotations

import argparse
import mmap
import socket
import struct
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from snes_gym.bridge import protocol as p
from snes_gym.bridge.link import RAW_FRAME as FRAME_MAGIC
from snes_gym.game import SNES_BUTTONS, sha1_of
from snes_gym.retro.core import LibretroCore, to_libretro_mask
from snes_gym.statefiles import FOLDER, stored

STATE_MAGIC = b"SGS9"
FRAME_BYTES = 8 + 512 * 480 * 3
STATE_FOLDER = FOLDER

READERS: dict[str, tuple[str, int]] = {
    "u8": ("<B", 1),
    "s8": ("<b", 1),
    "u16le": ("<H", 2),
    "s16le": ("<h", 2),
    "u32le": ("<I", 4),
    "u16": (">H", 2),
    "s16": (">h", 2),
    "u32": (">I", 4),
    "s32": (">i", 4),
}


class HostError(RuntimeError):
    pass


def state_file(path: str) -> Path:
    return stored(Path(path), "snes9x")


def encode_frame(pixels: np.ndarray) -> bytes:
    h, w = pixels.shape[:2]
    return FRAME_MAGIC + struct.pack("<HH", h, w) + pixels.tobytes()


def pack_state(core_state: bytes, pixels: np.ndarray) -> bytes:
    return STATE_MAGIC + struct.pack("<I", len(core_state)) + core_state + encode_frame(pixels)


def unpack_state(data: bytes) -> tuple[bytes, np.ndarray]:
    if data[:4] != STATE_MAGIC:
        raise HostError("savestate não é do Snes9x direto")
    (size,) = struct.unpack_from("<I", data, 4)
    core_state = data[8 : 8 + size]
    frame = data[8 + size :]
    if frame[:4] != FRAME_MAGIC:
        raise HostError("savestate sem a tela")
    h, w = struct.unpack_from("<HH", frame, 4)
    pixels = np.frombuffer(frame[8:], dtype=np.uint8, count=h * w * 3).reshape(h, w, 3).copy()
    return core_state, pixels


class Host:
    def __init__(
        self, core: LibretroCore, write_frame: Callable[[bytes], int], player: int, rom_hash: str
    ) -> None:
        self.core, self.write_frame, self.player, self.rom_hash = core, write_frame, player, rom_hash
        self.running = True

    def hello(self) -> str:
        return f"HELLO {p.PROTOCOL_VERSION} {self.player} SNES {self.rom_hash} {self.core.frame_count}"

    def _shot(self) -> int:
        return self.write_frame(encode_frame(self.core.frame))

    def _fields(self, items: list[str]) -> list[int]:
        out = []
        for item in items:
            try:
                domain, addr, kind = item.split(":")
                fmt, size = READERS[kind]
                address = int(addr)
            except (ValueError, KeyError) as exc:
                raise HostError(f"campo inválido: {item}") from exc
            if domain != "WRAM":
                raise HostError(f"domínio {domain} não existe no Snes9x direto (só WRAM)")
            out.append(struct.unpack(fmt, self.core.ram(address, size))[0])
        return out

    def _segments(self, args: list[str], count: int) -> list[tuple[int, int]]:
        segments = []
        for k in range(count):
            mask, rep = int(args[2 * k]), int(args[2 * k + 1])
            if not 1 <= rep <= 16:
                raise HostError("trecho inválido")
            segments.append((to_libretro_mask(mask, SNES_BUTTONS), rep))
        return segments

    def handle(self, message: str) -> str:
        parts = message.split()
        op, rid, args = parts[0], parts[1] if len(parts) > 1 else "0", parts[2:]
        try:
            return self._dispatch(op, rid, args)
        except (HostError, ValueError, OSError, RuntimeError) as exc:
            return f"ERR {rid} {exc}"

    def _dispatch(self, op: str, rid: str, args: list[str]) -> str:
        core = self.core
        if op == "STEP":
            mask, rep, want = int(args[0]), int(args[1]), int(args[2])
            if not 1 <= rep <= 16:
                raise HostError("STEP inválido")
            core.run(rep, to_libretro_mask(mask, SNES_BUTTONS), video_last=want == 1)
            return f"OK {rid} {core.frame_count} 0 {self._shot() if want == 1 else 0}"
        if op == "RUN":
            want, count = int(args[0]), int(args[1])
            if not 1 <= count <= p.MAX_SEGMENTS or len(args) < 2 + 2 * count:
                raise HostError("RUN inválido")
            segments = self._segments(args[2:], count)
            fields = args[2 + 2 * count :]
            self._fields(fields)
            for i, (held, rep) in enumerate(segments):
                core.run(rep, held, video_last=want == 1 and i == len(segments) - 1)
            values = self._fields(fields)
            head = f"RUN {rid} {core.frame_count} 0 {self._shot() if want == 1 else 0}"
            return head + "".join(f" {v}" for v in values)
        if op == "READ":
            return f"VAL {rid} " + " ".join(str(v) for v in self._fields(args))
        if op == "DUMP":
            domain, address, length = args[0], int(args[1]), int(args[2])
            if domain != "WRAM" or not 1 <= length <= 0x10000:
                raise HostError("DUMP inválido")
            return f"VAL {rid} {core.ram(address, length).hex()}"
        if op == "LOAD":
            target = state_file(args[0])
            if not target.is_file():
                raise HostError(f"savestate não carregou: falta {target.name} em {STATE_FOLDER}/")
            core_state, pixels = unpack_state(target.read_bytes())
            core.load(core_state)
            core.held, core.frame = 0, pixels
            return f"OK {rid} {core.frame_count} 0 {self._shot()}"
        if op == "SAVE":
            target = state_file(args[0])
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_bytes(pack_state(core.save(), core.frame))
            tmp.replace(target)
            return f"VAL {rid} ok"
        if op == "SPEED":
            percent = int(args[0])
            if not 1 <= percent <= 6400:
                raise HostError("SPEED inválido")
            return f"VAL {rid} {percent}"
        if op == "QUIT":
            self.running = False
            core.held = 0
            return f"VAL {rid} bye"
        raise HostError(f"operação desconhecida {op}")


def serve(host: Host, port: int) -> None:
    conn = socket.create_connection(("127.0.0.1", port))
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    decoder = p.FrameDecoder()
    conn.sendall(p.frame(host.hello()))
    while host.running:
        chunk = conn.recv(1 << 16)
        if not chunk:
            break
        for message in decoder.feed(chunk):
            conn.sendall(p.frame(host.handle(message)))
            if not host.running:
                break
    conn.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="snes_gym.retro.host")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--mmf", required=True)
    ap.add_argument("--rom", type=Path, required=True)
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--system-dir", type=Path, required=True)
    ap.add_argument("--player", type=int, default=1)
    args = ap.parse_args(argv)
    view = mmap.mmap(-1, FRAME_BYTES, tagname=args.mmf)

    def write_frame(data: bytes) -> int:
        view.seek(0)
        view.write(data)
        return len(data)

    core = LibretroCore(args.core, args.rom, args.system_dir, player=args.player)
    core.run(1, 0)  # o Lua do EmuHawk só fala depois do primeiro quadro; a mesma entrada cai no mesmo quadro
    serve(Host(core, write_frame, args.player, sha1_of(args.rom).upper()), args.port)
    view.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
