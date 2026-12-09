"""Host do Snes9x direto contra um núcleo falso (mock de infraestrutura): protocolo, savestate e máscara de botões."""

import numpy as np
import pytest

from snes_gym.bridge.link import decode_png
from snes_gym.game import SNES_BUTTONS
from snes_gym.retro import host as h
from snes_gym.retro.core import LIBRETRO_IDS, expand_rgb565, to_libretro_mask


class FakeCore:
    def __init__(self) -> None:
        self.memory = bytearray(0x20000)
        self.frame = np.zeros((224, 256, 3), np.uint8)
        self.frame_count = 0
        self.held = 0
        self.runs: list[tuple[int, int, bool]] = []

    def run(self, frames: int, held: int, *, video_last: bool = True) -> None:
        self.held = held
        self.runs.append((frames, held, video_last))
        self.frame_count += frames
        self.memory[0x10] = (self.memory[0x10] + frames) & 0xFF

    def ram(self, address: int, length: int) -> bytes:
        return bytes(self.memory[address : address + length])

    def save(self) -> bytes:
        return bytes(self.memory[:32]) + self.frame_count.to_bytes(4, "little")

    def load(self, state: bytes) -> None:
        self.memory[:32] = state[:32]
        self.frame_count = int.from_bytes(state[32:36], "little")


def make_host():
    core = FakeCore()
    written: list[bytes] = []
    host = h.Host(core, lambda data: written.append(data) or len(data), 1, "abc")
    return host, core, written


def test_every_protocol_button_maps_to_its_libretro_id():
    for i, name in enumerate(SNES_BUTTONS):
        assert to_libretro_mask(1 << i, SNES_BUTTONS) == 1 << LIBRETRO_IDS[name]


def test_step_runs_the_frames_with_the_buttons_and_writes_the_screen_only_when_asked():
    host, core, written = make_host()
    b = SNES_BUTTONS.index("B")
    assert host.handle(f"STEP 7 {1 << b} 4 0") == "OK 7 4 0 0"
    assert core.runs[-1] == (4, 1 << LIBRETRO_IDS["B"], False) and written == []
    reply = host.handle(f"STEP 8 {1 << b} 2 1").split()
    assert reply[:4] == ["OK", "8", "6", "0"] and int(reply[4]) == len(written[-1])


def test_run_reads_the_fields_after_all_segments():
    host, core, _ = make_host()
    reply = host.handle("RUN 3 0 2 0 4 0 3 WRAM:16:u8 WRAM:16:u16le")
    assert reply == "RUN 3 7 0 0 7 7"
    assert [r[2] for r in core.runs] == [False, False]


def test_the_screen_comes_back_as_a_raw_frame_the_link_decodes():
    pixels = np.arange(224 * 256 * 3, dtype=np.uint32).astype(np.uint8).reshape(224, 256, 3)
    assert np.array_equal(decode_png(h.encode_frame(pixels)), pixels)


def test_save_and_load_bring_back_ram_frame_count_and_screen(tmp_path):
    host, core, _ = make_host()
    core.run(9, 0)
    core.frame[:] = 200
    asked = tmp_path / "states" / "ki-01.State"
    assert host.handle(f"SAVE 1 {asked}") == "VAL 1 ok"
    assert (tmp_path / "states" / "snes9x" / "ki-01.State").is_file() and not asked.exists()
    core.run(5, 0)
    core.frame[:] = 0
    assert host.handle(f"LOAD 2 {asked}").split()[:3] == ["OK", "2", "9"]
    assert core.memory[0x10] == 9 and int(core.frame.max()) == 200


def test_loading_a_state_that_snes9x_never_saved_is_an_error_not_a_crash(tmp_path):
    host, _, _ = make_host()
    reply = host.handle(f"LOAD 4 {tmp_path / 'ki-02.State'}")
    assert reply.startswith("ERR 4") and "snes9x" in reply
    (tmp_path / "snes9x").mkdir()
    (tmp_path / "snes9x" / "ki-02.State").write_bytes(b"BizHawk")
    assert host.handle(f"LOAD 5 {tmp_path / 'ki-02.State'}").startswith("ERR 5")


def test_only_wram_is_readable_and_unknown_ops_are_refused():
    host, _, _ = make_host()
    assert host.handle("READ 1 CARTRAM:0:u8").startswith("ERR 1")
    assert host.handle("DUMP 2 WRAM 16 2") == "VAL 2 0000"
    assert host.handle("POKE 3 1").startswith("ERR 3")
    assert host.handle("QUIT 9") == "VAL 9 bye" and not host.running


def test_hello_follows_the_bridge_protocol():
    host, _, _ = make_host()
    assert host.hello().split()[0] == "HELLO" and host.hello().split()[2:5] == ["1", "SNES", "abc"]


@pytest.mark.parametrize(
    ("value", "rgb"),
    [
        (0x0000, (0, 0, 0)),
        (0xFFFF, (255, 251, 255)),
        (0x0400, (0, 130, 0)),
        (0x0420, (0, 130, 0)),
        (0xF800, (255, 0, 0)),
    ],
)
def test_colors_match_what_emuhawk_shows_for_the_same_snes_color(value, rgb):
    assert tuple(expand_rgb565(np.array([[value]], np.uint16))[0, 0]) == rgb
