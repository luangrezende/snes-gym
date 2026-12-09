"""Protocolo texto entre o Python e src/lua/bridge.lua.

Enquadramento do BizHawk nos dois sentidos: ``b"<n> " + payload``, n = bytes do payload em base 10. Payload ASCII,
campos separados por espaço. Frames não passam por aqui: vão pela memória nomeada (--mmf).
"""

from __future__ import annotations

from dataclasses import dataclass

from snes_gym.game import SNES_BUTTONS

PROTOCOL_VERSION = 3
# A ponte 2 não tem RUN: o link cai para STEP + READ.
ACCEPTED_PROTOCOLS = (2, 3)
MAX_SEGMENTS = 16
MAX_MESSAGE_BYTES = 1 << 20


class ProtocolError(RuntimeError):
    pass


def frame(payload: str) -> bytes:
    data = payload.encode("utf-8")
    if len(data) > MAX_MESSAGE_BYTES:
        raise ProtocolError("mensagem grande demais")
    return f"{len(data)} ".encode("ascii") + data


class FrameDecoder:
    """Separa mensagens de um fluxo TCP que pode chegar fragmentado ou agrupado."""

    def __init__(self) -> None:
        self._buf = bytearray()

    def feed(self, chunk: bytes) -> list[str]:
        self._buf.extend(chunk)
        out: list[str] = []
        while True:
            space = self._buf.find(b" ")
            if space < 0:
                if len(self._buf) > 12:
                    raise ProtocolError("prefixo de tamanho inválido")
                return out
            head = bytes(self._buf[:space])
            if not head.isdigit():
                raise ProtocolError(f"prefixo de tamanho inválido: {head[:16]!r}")
            size = int(head)
            if size > MAX_MESSAGE_BYTES:
                raise ProtocolError("mensagem grande demais")
            end = space + 1 + size
            if len(self._buf) < end:
                return out
            out.append(self._buf[space + 1 : end].decode("utf-8", errors="replace"))
            del self._buf[:end]


def encode_buttons(buttons: dict[str, bool]) -> int:
    """O bit i da máscara é o botão i de SNES_BUTTONS (mesma ordem da tabela BUTTONS do bridge.lua)."""
    mask = 0
    for name, pressed in buttons.items():
        if name not in SNES_BUTTONS:
            raise ProtocolError(f"botão desconhecido no SNES: {name}")
        if pressed:
            mask |= 1 << SNES_BUTTONS.index(name)
    return mask


@dataclass(frozen=True, slots=True)
class Hello:
    protocol: int
    player: int
    system_id: str
    rom_hash: str
    emu_frame: int


@dataclass(frozen=True, slots=True)
class StepReply:
    request_id: int
    emu_frame: int
    lagged: bool
    shot_bytes: int


def step_command(request_id: int, mask: int, repeat: int, shot: bool) -> str:
    if not 1 <= repeat <= 16:
        raise ProtocolError("repeat deve ficar entre 1 e 16")
    return f"STEP {request_id} {mask} {repeat} {int(shot)}"


@dataclass(frozen=True, slots=True)
class RunReply:
    request_id: int
    emu_frame: int
    lagged: bool
    shot_bytes: int
    values: tuple[float, ...]


def run_command(
    request_id: int, segments: list[tuple[int, int]], fields: list[tuple[str, int, str]], shot: bool
) -> str:
    """Trechos (máscara, quadros) em sequência, depois a RAM e a tela do quadro final, numa ida só."""
    if not 1 <= len(segments) <= MAX_SEGMENTS:
        raise ProtocolError(f"RUN aceita de 1 a {MAX_SEGMENTS} trechos")
    if any(not 1 <= repeat <= 16 for _, repeat in segments):
        raise ProtocolError("repeat deve ficar entre 1 e 16")
    parts = [f"RUN {request_id} {int(shot)} {len(segments)}"]
    parts += [f"{mask} {repeat}" for mask, repeat in segments]
    parts += [f"{d}:{a}:{k}" for d, a, k in fields]
    return " ".join(parts)


def read_command(request_id: int, fields: list[tuple[str, int, str]]) -> str:
    return f"READ {request_id} " + " ".join(f"{d}:{a}:{k}" for d, a, k in fields)


def parse_hello(message: str) -> Hello:
    parts = message.split(" ")
    if len(parts) != 6 or parts[0] != "HELLO":
        raise ProtocolError(f"handshake inesperado: {message[:80]!r}")
    proto, player, emu_frame = int(parts[1]), int(parts[2]), int(parts[5])
    if proto not in ACCEPTED_PROTOCOLS:
        raise ProtocolError(f"versão do protocolo Lua {proto} fora de {ACCEPTED_PROTOCOLS}")
    return Hello(proto, player, parts[3], parts[4], emu_frame)


def parse_reply(message: str, expected_id: int) -> StepReply | RunReply | str:
    """StepReply para OK, RunReply para RUN, o texto para VAL; ERR vira ProtocolError."""
    parts = message.split(" ")
    kind = parts[0]
    if kind == "ERR":
        raise ProtocolError(
            f"Lua recusou o pedido {parts[1] if len(parts) > 1 else '?'}: {' '.join(parts[2:])}"
        )
    if len(parts) < 2 or not parts[1].isdigit():
        raise ProtocolError(f"resposta sem id: {message[:80]!r}")
    rid = int(parts[1])
    if rid != expected_id:
        raise ProtocolError(f"resposta do pedido {rid}, esperava {expected_id}")
    if kind == "OK":
        if len(parts) != 5:
            raise ProtocolError(f"OK: esperava 5 campos, veio {len(parts)}")
        try:
            _, emu_frame, lagged, shot = (int(p) for p in parts[1:])
        except ValueError as exc:
            raise ProtocolError("OK: campo não numérico") from exc
        return StepReply(rid, emu_frame, bool(lagged), shot)
    if kind == "RUN":
        if len(parts) < 5:
            raise ProtocolError(f"RUN: esperava ao menos 5 campos, veio {len(parts)}")
        try:
            emu_frame, lagged, shot = (int(x) for x in parts[2:5])
            values = tuple(float(x) for x in parts[5:])
        except ValueError as exc:
            raise ProtocolError("RUN: campo não numérico") from exc
        return RunReply(rid, emu_frame, bool(lagged), shot, values)
    if kind == "VAL":
        return " ".join(parts[2:])
    raise ProtocolError(f"tipo de resposta desconhecido: {kind}")
