"""Lado Python da ponte contra um par TCP roteirizado. Não é o EmuHawk: a integração real fica em test_emulator."""

import json
import socket
import threading
import time

import cv2
import numpy as np
import pytest

from snes_gym.bridge import protocol as p
from snes_gym.bridge.link import BizHawkLink, LinkError


def _png(h=24, w=32):
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :, 2] = 200
    return cv2.imencode(".png", img)[1].tobytes()


class ScriptedLua(threading.Thread):
    def __init__(self, port, replies, hello="HELLO 2 1 SNES ABC 0", hello_delay=0.0):
        super().__init__(daemon=True)
        self.port, self.replies, self.hello, self.hello_delay = port, replies, hello, hello_delay
        self.received: list[str] = []

    def run(self):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        dec = p.FrameDecoder()
        time.sleep(self.hello_delay)
        s.sendall(p.frame(self.hello))
        for reply in self.replies:
            msgs: list[str] = []
            while not msgs:
                msgs = dec.feed(s.recv(4096))
            self.received.extend(msgs)
            s.sendall(p.frame(reply.format(id=msgs[0].split(" ")[1])))
        s.close()


def _connect(replies, **kw):
    png = _png()
    link = BizHawkLink(frame_reader=lambda n: png[:n], timeout_s=5)
    lua = ScriptedLua(link.port, [r.replace("{size}", str(len(png))) for r in replies], **kw)
    lua.start()
    link.accept(timeout_s=5)
    return link, lua


def test_step_sends_the_snes_mask_and_decodes_the_frame():
    link, lua = _connect(["OK {id} 4 0 {size}", "VAL {id} bye"])
    frame = link.step({"Right": True, "B": True}, repeat=4)
    assert frame.pixels.shape == (24, 32, 3) and frame.pixels[0, 0].tolist() == [200, 0, 0]
    assert frame.emu_frame == 4
    link.close()
    lua.join(5)
    mask = (1 << p.SNES_BUTTONS.index("Right")) | (1 << p.SNES_BUTTONS.index("B"))
    assert lua.received[0] == f"STEP 1 {mask} 4 1"
    assert lua.received[1].startswith("QUIT")


def test_read_memory_batches_fields_in_one_request():
    link, lua = _connect(["VAL {id} 3 129 -1", "VAL {id} bye"])
    assert link.read_memory([("WRAM", 0x10C0, "u8"), ("WRAM", 0x10C1, "u8"), ("WRAM", 2, "s8")]) == [
        3,
        129,
        -1,
    ]
    link.close()
    lua.join(5)
    assert lua.received[0] == "READ 1 WRAM:4288:u8 WRAM:4289:u8 WRAM:2:s8"


def test_lua_error_becomes_protocol_error():
    link, _ = _connect(["ERR {id} savestate não carregou", "VAL {id} bye"])
    with pytest.raises(p.ProtocolError, match="savestate"):
        link.load_state("x.State")
    link.close()


def test_old_lua_protocol_is_refused():
    png = _png()
    link = BizHawkLink(frame_reader=lambda n: png[:n], timeout_s=5)
    ScriptedLua(link.port, [], hello="HELLO 1 1 SNES ABC 0").start()
    with pytest.raises(p.ProtocolError, match="versão"):
        link.accept(timeout_s=5)
    link.close()


def test_savestate_path_with_space_is_refused_before_sending():
    link, _ = _connect(["VAL {id} bye"])
    with pytest.raises(LinkError, match="espaço"):
        link.save_state("C:/com espaço/x.State")
    link.close()


def test_decoder_handles_fragmented_and_grouped_messages():
    dec = p.FrameDecoder()
    data = p.frame("OK 1 2 0 3") + p.frame("VAL 2 x")
    assert dec.feed(data[:3]) == []
    assert dec.feed(data[3:]) == ["OK 1 2 0 3", "VAL 2 x"]
    with pytest.raises(p.ProtocolError):
        p.FrameDecoder().feed(b"abc def")


def test_unknown_button_is_refused():
    with pytest.raises(p.ProtocolError):
        p.encode_buttons({"Z": True})


def test_emuhawk_config_starts_every_instance_at_normal_speed(tmp_path):
    from snes_gym.bridge.launcher import emuhawk_config

    emuhawk = tmp_path / "BizHawk-2.11.1" / "EmuHawk.exe"
    target = tmp_path / "emuhawk.ini"
    target.write_text(json.dumps({"SpeedPercent": 800, "Unthrottled": True, "Outro": 1}), encoding="utf-8")

    emuhawk_config(emuhawk, target, sound=True)

    data = json.loads(target.read_text(encoding="utf-8"))
    assert (data["SpeedPercent"], data["Unthrottled"], data["SoundEnabled"], data["Outro"]) == (
        100,
        False,
        True,
        1,
    )


class _DroppedConnection:
    def recv(self, _size):
        raise ConnectionResetError(10054, "conexão anulada pelo host remoto")

    def sendall(self, _data):
        raise ConnectionResetError(10054, "conexão anulada pelo host remoto")


@pytest.mark.parametrize("fail_on", ["send", "receive"])
def test_emulator_that_dies_mid_request_becomes_a_link_error_the_training_can_recover(fail_on):
    link, lua = _connect([])
    lua.join(5)
    dropped = _DroppedConnection()
    if fail_on == "receive":
        dropped.sendall = lambda _data: None
    link._conn = dropped
    with pytest.raises(LinkError, match="caiu"):
        link.step({"Right": True})


def test_hidden_emulator_keeps_minimizing_windows_that_open_after_the_connection(monkeypatch):
    from snes_gym.bridge import launcher

    shown = iter([0, 0, 1, 0, 1])
    calls = []

    def fake(pid):
        calls.append(pid)
        return next(shown, 0)

    monkeypatch.setattr(launcher, "minimize_windows", fake)
    launcher.keep_minimized(42, seconds=0.2, poll_s=0.01).join(timeout=5)
    assert len(calls) >= 5 and set(calls) == {42}


def test_run_sends_every_segment_and_the_fields_in_one_request_and_reads_ram_and_screen_of_the_last_frame():
    link, lua = _connect(["RUN {id} 7 0 {size} 3 -1", "VAL {id} bye"], hello="HELLO 3 1 SNES ABC 0")
    frame, values = link.run(
        [({"Down": True}, 2), ({"Down": True, "Right": True}, 3)], [("WRAM", 2, "u8"), ("WRAM", 9, "s8")]
    )
    link.close()
    lua.join(5)
    down, right = 1 << p.SNES_BUTTONS.index("Down"), 1 << p.SNES_BUTTONS.index("Right")
    assert lua.received[0] == f"RUN 1 1 2 {down} 2 {down | right} 3 WRAM:2:u8 WRAM:9:s8"
    assert (frame.emu_frame, frame.pixels.shape, values) == (7, (24, 32, 3), [3.0, -1.0])


def test_run_with_a_protocol_2_bridge_falls_back_to_step_per_segment_and_one_read():
    link, lua = _connect(["OK {id} 2 0 {size}", "OK {id} 5 0 {size}", "VAL {id} 4", "VAL {id} bye"])
    frame, values = link.run([({"B": True}, 2), ({}, 3)], [("WRAM", 1, "u8")])
    link.close()
    lua.join(5)
    assert [m.split(" ")[0] for m in lua.received] == ["STEP", "STEP", "READ", "QUIT"]
    assert (frame.emu_frame, values) == (5, [4.0])


def test_run_reply_with_the_wrong_number_of_values_is_a_link_error():
    link, _ = _connect(["RUN {id} 7 0 {size} 3", "VAL {id} bye"], hello="HELLO 3 1 SNES ABC 0")
    with pytest.raises(LinkError, match="valores"):
        link.run([({}, 1)], [("WRAM", 2, "u8"), ("WRAM", 9, "s8")])
    link.close()


def test_run_command_refuses_too_many_segments_or_a_bad_repeat_before_sending():
    with pytest.raises(p.ProtocolError):
        p.run_command(1, [(0, 1)] * (p.MAX_SEGMENTS + 1), [], True)
    with pytest.raises(p.ProtocolError):
        p.run_command(1, [(0, 17)], [], True)


def test_emuhawk_config_turns_rewind_off_and_keeps_the_other_rewind_settings(tmp_path):
    from snes_gym.bridge.launcher import emuhawk_config

    emuhawk = tmp_path / "BizHawk-2.11.1" / "EmuHawk.exe"
    target = tmp_path / "emuhawk.ini"
    target.write_text(json.dumps({"Rewind": {"Enabled": True, "BufferSize": 512}}), encoding="utf-8")

    emuhawk_config(emuhawk, target)

    assert json.loads(target.read_text(encoding="utf-8"))["Rewind"] == {"Enabled": False, "BufferSize": 512}


def test_hello_that_comes_after_the_request_timeout_still_connects_and_requests_keep_their_own_timeout():
    png = _png()
    link = BizHawkLink(frame_reader=lambda n: png[:n], timeout_s=0.2)
    lua = ScriptedLua(link.port, ["VAL {id} bye"], hello="HELLO 3 1 SNES ABC 0", hello_delay=0.6)
    lua.start()
    assert link.accept(timeout_s=5).protocol == 3
    assert link._conn.gettimeout() == 0.2
    link.close()


def test_emuhawk_config_pins_snes9x_and_turns_on_its_second_controller_only_for_two_players(tmp_path):
    from snes_gym.bridge.launcher import SNES9X_CORE, emuhawk_config

    emuhawk = tmp_path / "BizHawk-2.11.1" / "EmuHawk.exe"
    one, two = tmp_path / "emuhawk.ini", tmp_path / "emuhawk-2p.ini"
    two.write_text(
        json.dumps({"CoreSyncSettings": {SNES9X_CORE: {"LeftPort": 1, "RightPort": 0}}}), encoding="utf-8"
    )

    emuhawk_config(emuhawk, one)
    emuhawk_config(emuhawk, two, right_port=True)

    single, versus = (json.loads(p.read_text(encoding="utf-8")) for p in (one, two))
    assert single["PreferredCores"]["SNES"] == versus["PreferredCores"]["SNES"] == "Snes9x"
    assert "CoreSyncSettings" not in single
    assert versus["CoreSyncSettings"] == {SNES9X_CORE: {"LeftPort": 1, "RightPort": 1}}


def test_set_speed_fails_when_the_emulator_keeps_another_speed():
    link, lua = _connect(["VAL {id} 3200", "VAL {id} 100", "VAL {id} bye"])

    link.set_speed(3200)
    with pytest.raises(LinkError, match="3200"):
        link.set_speed(3200)
    link.close()
    lua.join(timeout=5)

    assert lua.received[:2] == ["SPEED 1 3200", "SPEED 2 3200"]
