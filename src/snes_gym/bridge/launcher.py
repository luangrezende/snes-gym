from __future__ import annotations

import contextlib
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from snes_gym.bridge.link import BizHawkLink
from snes_gym.paths import BRIDGE_LUA, data_home

SNES9X_CORE = "BizHawk.Emulation.Cores.Nintendo.SNES9X.Snes9x"
LIVE_EXE = "EmuHawkLive.exe"
ABOVE_NORMAL_PRIORITY = 0x00008000
BELOW_NORMAL_PRIORITY = 0x00004000


def _set_priority(priority: int) -> None:
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.SetPriorityClass(kernel.GetCurrentProcess(), priority)


def raise_priority() -> None:
    """Com o treino ocupando todos os núcleos, a live precisa passar na frente para o vídeo não engasgar."""
    _set_priority(ABOVE_NORMAL_PRIORITY)


def lower_priority() -> None:
    _set_priority(BELOW_NORMAL_PRIORITY)


def priority_flags(*, live: bool, hidden: bool) -> int:
    if sys.platform != "win32":
        return 0
    return ABOVE_NORMAL_PRIORITY if live else BELOW_NORMAL_PRIORITY if hidden else 0


def live_executable(emuhawk: Path) -> Path:
    """Cópia do EmuHawk só para a live. Os emuladores do treino abrem a mesma janela com o mesmo título; com outro
    nome de programa, a captura de áudio do OBS acha a live sem confundir com eles."""
    live = emuhawk.with_name(LIVE_EXE)
    for source, target in ((emuhawk, live), (Path(f"{emuhawk}.config"), Path(f"{live}.config"))):
        if not source.is_file():
            continue
        if (
            not target.is_file()
            or target.stat().st_size != source.stat().st_size
            or (target.stat().st_mtime < source.stat().st_mtime)
        ):
            shutil.copy2(source, target)
    return live


def _kill_with_parent(process: subprocess.Popen[bytes]) -> object | None:
    """Job Object do Windows que encerra o EmuHawk quando este processo acabar: worker morto à força não deixa
    emulador órfão. Devolve o handle do job (manter vivo)."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class IoCounters(ctypes.Structure):
        _fields_ = [
            (n, ctypes.c_ulonglong)
            for n in ("Read", "Write", "Other", "ReadTransfer", "WriteTransfer", "OtherTransfer")
        ]

    class BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimits),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kill_on_job_close = 0x2000
    extended_limit_information = 9
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = ExtendedLimits()
    info.BasicLimitInformation.LimitFlags = kill_on_job_close
    ok = kernel32.SetInformationJobObject(
        wintypes.HANDLE(job), extended_limit_information, ctypes.byref(info), ctypes.sizeof(info)
    )
    handle = wintypes.HANDLE(int(process._handle))  # type: ignore[attr-defined]
    if not ok or not kernel32.AssignProcessToJobObject(wintypes.HANDLE(job), handle):
        kernel32.CloseHandle(wintypes.HANDLE(job))
        return None
    return job


def emuhawk_config(
    emuhawk: Path, target: Path, right_port: bool = False, sound: bool = False, rewind: bool = False
) -> Path | None:
    """Config do EmuHawk só destas instâncias: sem o aviso de Administrador, sem som (menos na live), núcleo SNES
    fixo no Snes9x (savestate de um núcleo não abre no outro) e, no 2P, com o controle 2 ligado. LastWrittenFrom
    igual à versão evita a caixa de config de versão diferente. O EmuHawk grava a velocidade ao sair, então toda
    instância começa em 100% e o treino pede a dele."""
    version = re.search(r"(\d+\.\d+(?:\.\d+)?)$", emuhawk.parent.name)
    if version is None:
        return None
    data: dict[str, object] = {}
    if target.is_file():
        with contextlib.suppress(ValueError):
            data = json.loads(target.read_text(encoding="utf-8"))
    before = json.dumps(data, sort_keys=True)
    data.update(
        {
            "LastWrittenFrom": version.group(1),
            "SkipSuperuserPrivsCheck": True,
            "SoundEnabled": sound,
            "SpeedPercent": 100,
            "Unthrottled": False,
        }
    )
    # O rewind do BizHawk guarda o estado do core a cada poucos quadros: custa CPU por quadro e ninguém aqui volta
    # no tempo (nem pode, contra humano).
    stored = data.get("Rewind")
    data["Rewind"] = {**(stored if isinstance(stored, dict) else {}), "Enabled": rewind}
    preferred = data.get("PreferredCores")
    data["PreferredCores"] = {**(preferred if isinstance(preferred, dict) else {}), "SNES": "Snes9x"}
    if right_port:
        sync = data.setdefault("CoreSyncSettings", {})
        assert isinstance(sync, dict)
        sync[SNES9X_CORE] = {**sync.get(SNES9X_CORE, {}), "RightPort": 1}
    if json.dumps(data, sort_keys=True) != before:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return target


SW_SHOWMINNOACTIVE = 7


def minimize_windows(pid: int) -> int:
    """Minimiza sem tirar o foco as janelas do processo. Minimizado, o EmuHawk pula o desenho da janela
    (AutoMinimizeSkipping) e corre mais; o quadro da IA vem do buffer do core e continua o mesmo."""
    if sys.platform != "win32":
        return 0
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    found: list[int] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd: int, _: int) -> bool:
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
            found.append(hwnd)
        return True

    user32.EnumWindows(each, 0)
    for hwnd in found:
        user32.ShowWindow(hwnd, SW_SHOWMINNOACTIVE)
    return len(found)


def keep_minimized(pid: int, seconds: float = 20.0, poll_s: float = 0.25) -> threading.Thread:
    """O EmuHawk pode abrir a janela depois de aceitar a conexão, ou abrir outra: vigia por um tempo e minimiza
    o que aparecer, sem segurar quem abriu."""

    def watch() -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            minimize_windows(pid)
            time.sleep(poll_s)

    thread = threading.Thread(target=watch, name=f"minimize-{pid}", daemon=True)
    thread.start()
    return thread


@dataclass(slots=True)
class EmuHawkInstance:
    """Uma instância isolada: porta, memória nomeada e pasta próprias. Só encerra o processo que abriu.

    Sem ROM o EmuHawk roda o NullEmulator: serve para provar a ponte, não o jogo."""

    emuhawk: Path
    rom: Path | None
    workdir: Path
    player: int = 1
    timeout_ms: int = 5000
    two_player: bool = False
    sound: bool = False
    hidden: bool = False
    link: BizHawkLink | None = field(default=None, init=False)
    process: subprocess.Popen[bytes] | None = field(default=None, init=False)
    job: object | None = field(default=None, init=False)

    def command(self, port: int, mmf_name: str, config: Path | None) -> list[str]:
        args = [
            str(self.emuhawk),
            "--socket-ip=127.0.0.1",
            f"--socket-port={port}",
            f"--mmf={mmf_name}",
            f"--lua={BRIDGE_LUA}",
            f"--userdata=player:{self.player};timeout_ms:{self.timeout_ms};sound:{int(self.sound)}",
        ]
        if config is not None:
            args.append(f"--config={config}")
        if self.rom is not None:
            args.append(str(self.rom))
        return args

    def start(self, connect_timeout_s: float = 90.0) -> BizHawkLink:
        if not self.emuhawk.is_file():
            raise FileNotFoundError(f"EmuHawk não encontrado: {self.emuhawk}")
        if self.rom is not None and not self.rom.is_file():
            raise FileNotFoundError(f"ROM não encontrada: {self.rom}")
        self.workdir.mkdir(parents=True, exist_ok=True)
        name = "emuhawk-2p.ini" if self.two_player else "emuhawk-live.ini" if self.sound else "emuhawk.ini"
        config = emuhawk_config(
            self.emuhawk, data_home() / "emu" / name, right_port=self.two_player, sound=self.sound
        )
        mmf_name = f"snes-gym-{uuid.uuid4().hex[:12]}"
        link = BizHawkLink(mmf_name=mmf_name)
        args = self.command(link.port, mmf_name, config)
        if self.sound and not self.two_player:
            args[0] = str(live_executable(self.emuhawk))
        with (self.workdir / "emuhawk.log").open("ab") as log:
            self.process = subprocess.Popen(
                args,
                cwd=self.emuhawk.parent,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=priority_flags(live=self.sound and not self.two_player, hidden=self.hidden),
            )
        self.job = _kill_with_parent(self.process)
        try:
            link.accept(timeout_s=connect_timeout_s)
        except Exception:
            link.close()
            self.stop()
            raise
        self.link = link
        if self.hidden:
            keep_minimized(self.process.pid)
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
