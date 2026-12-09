"""Núcleo libretro (Snes9x) carregado por ctypes: um por processo, porque o núcleo guarda estado global.

Vídeo só no quadro em que alguém vai olhar a tela (o núcleo pula o desenho nos outros), áudio desligado.
"""

from __future__ import annotations

import ctypes as C
from pathlib import Path

import numpy as np

ENV_GET_CAN_DUPE = 3
ENV_GET_SYSTEM_DIRECTORY = 9
ENV_SET_PIXEL_FORMAT = 10
ENV_GET_SAVE_DIRECTORY = 31
ENV_GET_INPUT_BITMASKS = 51 | 0x10000
ENV_GET_AUDIO_VIDEO_ENABLE = 47 | 0x10000
DEVICE_JOYPAD = 1
JOYPAD_MASK = 256
MEMORY_SYSTEM_RAM = 2
PIXEL_RGB565, PIXEL_XRGB8888, PIXEL_0RGB1555 = 2, 1, 0

# Bit i da máscara do protocolo é SNES_BUTTONS[i]; o valor é o id do botão no libretro.
LIBRETRO_IDS = {
    "Up": 4,
    "Down": 5,
    "Left": 6,
    "Right": 7,
    "B": 0,
    "A": 8,
    "Y": 1,
    "X": 9,
    "L": 10,
    "R": 11,
    "Select": 2,
    "Start": 3,
}


class _GameInfo(C.Structure):
    _fields_ = [("path", C.c_char_p), ("data", C.c_void_p), ("size", C.c_size_t), ("meta", C.c_char_p)]


_ENV = C.CFUNCTYPE(C.c_bool, C.c_uint, C.c_void_p)
_VIDEO = C.CFUNCTYPE(None, C.c_void_p, C.c_uint, C.c_uint, C.c_size_t)
_SAMPLE = C.CFUNCTYPE(None, C.c_int16, C.c_int16)
_BATCH = C.CFUNCTYPE(C.c_size_t, C.c_void_p, C.c_size_t)
_POLL = C.CFUNCTYPE(None)
_STATE = C.CFUNCTYPE(C.c_int16, C.c_uint, C.c_uint, C.c_uint, C.c_uint)


class CoreError(RuntimeError):
    pass


def to_libretro_mask(mask: int, buttons: tuple[str, ...]) -> int:
    out = 0
    for i, name in enumerate(buttons):
        if mask >> i & 1:
            out |= 1 << LIBRETRO_IDS[name]
    return out


def expand_rgb565(px: np.ndarray) -> np.ndarray:
    """RGB565 -> RGB8 com as cores do EmuHawk: o SNES tem 5 bits por canal e o núcleo libretro inventa o sexto bit do
    verde; o EmuHawk não, então o verde volta a 5 bits antes de expandir."""
    r = (px >> 11) & 0x1F
    g = (px >> 6) & 0x1F
    b = px & 0x1F
    return np.stack([(r << 3) | (r >> 2), (g << 3) | (g >> 3), (b << 3) | (b >> 2)], axis=-1).astype(np.uint8)


class LibretroCore:
    def __init__(self, dll: Path, rom: Path, system_dir: Path, player: int = 1) -> None:
        self.lib = C.CDLL(str(dll))
        self.port = player - 1
        self.held = 0
        self.want_video = True
        self.frame = np.zeros((224, 256, 3), np.uint8)
        self.frame_count = 0
        self.pixel_format = PIXEL_0RGB1555
        system_dir.mkdir(parents=True, exist_ok=True)
        self._system_dir = str(system_dir).encode()
        self._callbacks = (
            _ENV(self._environment),
            _VIDEO(self._video),
            _SAMPLE(lambda _l, _r: None),
            _BATCH(lambda _d, n: n),
            _POLL(lambda: None),
            _STATE(self._input),
        )
        lib = self.lib
        lib.retro_set_environment(self._callbacks[0])
        lib.retro_set_video_refresh(self._callbacks[1])
        lib.retro_set_audio_sample(self._callbacks[2])
        lib.retro_set_audio_sample_batch(self._callbacks[3])
        lib.retro_set_input_poll(self._callbacks[4])
        lib.retro_set_input_state(self._callbacks[5])
        lib.retro_init()
        data = rom.read_bytes()
        self._rom = C.create_string_buffer(data, len(data))
        info = _GameInfo(str(rom).encode(), C.cast(self._rom, C.c_void_p), len(data), None)
        if not lib.retro_load_game(C.byref(info)):
            raise CoreError(f"o núcleo não abriu a ROM {rom.name}")
        lib.retro_get_memory_data.restype = C.c_void_p
        lib.retro_get_memory_size.restype = C.c_size_t
        lib.retro_serialize_size.restype = C.c_size_t
        lib.retro_serialize.restype = C.c_bool
        lib.retro_unserialize.restype = C.c_bool
        self._ram = lib.retro_get_memory_data(MEMORY_SYSTEM_RAM)
        self.ram_size = int(lib.retro_get_memory_size(MEMORY_SYSTEM_RAM))
        if not self._ram or not self.ram_size:
            raise CoreError("o núcleo não expõe a WRAM")

    def _environment(self, cmd: int, data: int) -> bool:
        if cmd == ENV_SET_PIXEL_FORMAT:
            self.pixel_format = C.cast(data, C.POINTER(C.c_int))[0]
            return self.pixel_format in (PIXEL_RGB565, PIXEL_XRGB8888)
        if cmd == ENV_GET_CAN_DUPE:
            C.cast(data, C.POINTER(C.c_bool))[0] = True
            return True
        if cmd == ENV_GET_INPUT_BITMASKS:
            return True
        if cmd in (ENV_GET_SYSTEM_DIRECTORY, ENV_GET_SAVE_DIRECTORY):
            C.cast(data, C.POINTER(C.c_char_p))[0] = self._system_dir
            return True
        if cmd == ENV_GET_AUDIO_VIDEO_ENABLE:
            if data:
                C.cast(data, C.POINTER(C.c_int))[0] = 1 if self.want_video else 0
            return True
        return False

    def _video(self, data: int, width: int, height: int, pitch: int) -> None:
        if not data or not self.want_video:
            return
        if self.pixel_format == PIXEL_XRGB8888:
            buf = (C.c_uint32 * (pitch // 4 * height)).from_address(data)
            px = np.frombuffer(buf, dtype=np.uint32).reshape(height, pitch // 4)[:, :width]
            self.frame = np.stack([(px >> 16) & 0xFF, (px >> 8) & 0xFF, px & 0xFF], axis=-1).astype(np.uint8)
        else:
            buf = (C.c_uint16 * (pitch // 2 * height)).from_address(data)
            self.frame = expand_rgb565(
                np.frombuffer(buf, dtype=np.uint16).reshape(height, pitch // 2)[:, :width]
            )

    def _input(self, port: int, device: int, _index: int, button: int) -> int:
        if port != self.port or device != DEVICE_JOYPAD:
            return 0
        if button == JOYPAD_MASK:
            return self.held
        return self.held >> button & 1

    def run(self, frames: int, held: int, *, video_last: bool = True) -> None:
        self.held = held
        for k in range(frames):
            self.want_video = video_last and k == frames - 1
            self.lib.retro_run()
            self.frame_count += 1
        self.want_video = True

    def ram(self, address: int, length: int) -> bytes:
        if address < 0 or address + length > self.ram_size:
            raise CoreError(f"WRAM {address:#x}+{length} fora de {self.ram_size:#x}")
        return C.string_at(self._ram + address, length)

    def save(self) -> bytes:
        size = int(self.lib.retro_serialize_size())
        buf = C.create_string_buffer(size)
        if not self.lib.retro_serialize(buf, size):
            raise CoreError("o núcleo não gravou o estado")
        return buf.raw

    def load(self, state: bytes) -> None:
        buf = C.create_string_buffer(state, len(state))
        if not self.lib.retro_unserialize(buf, len(state)):
            raise CoreError("o núcleo recusou o estado")
