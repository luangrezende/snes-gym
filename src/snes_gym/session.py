from __future__ import annotations

from pathlib import Path

from snes_gym import statefiles
from snes_gym.bridge.launcher import EmuHawkInstance
from snes_gym.env import GameEnv
from snes_gym.game import GameDefinition, GameError
from snes_gym.paths import Settings
from snes_gym.retro.instance import RetroInstance
from snes_gym.retro.local import LocalInstance
from snes_gym.statefiles import BACKENDS, FOLDER, stored


def snes9x_blockers(game: GameDefinition) -> list[str]:
    """O Snes9x direto lê savestates só de `snes9x/`, num formato só dele: as largadas de onde o treino parte têm de
    existir lá. O que a campanha grava em pleno treino (fase nova, checkpoint, achado, célula) vai para lá sozinho."""
    names = list(game.start_states)
    if game.campaign.levels:
        names += list(game.campaign.levels[0].states)
    return [
        f"falta {name} em states/{FOLDER}/"
        for name in dict.fromkeys(names)
        if not stored(game.state_path(name), "snes9x").is_file()
    ]


def emuhawk() -> Path:
    path = Settings.load().emuhawk()
    if path is None:
        raise GameError("EmuHawk não configurado (snes-gym config set --emuhawk)")
    return path


def instance(
    game: GameDefinition,
    workdir: Path,
    *,
    player: int = 1,
    timeout_ms: int = 5000,
    sound: bool = False,
    hidden: bool = False,
    backend: str = "",
    in_process: bool = False,
) -> EmuHawkInstance | RetroInstance | LocalInstance:
    """`backend` vazio segue SNES_GYM_BACKEND; `snes9x` é o núcleo direto, sem janela nem som, só para treino.
    `in_process` carrega o núcleo neste processo (um por processo)."""
    if not game.rom or not Path(game.rom).is_file():
        raise GameError(f"{game.name}: ROM não encontrada ({game.rom or 'não definida'})")
    chosen = backend or statefiles.backend()
    if chosen not in BACKENDS:
        raise GameError(f"backend {chosen}: use {' ou '.join(BACKENDS)}")
    if chosen == "snes9x":
        if sound:
            raise GameError("o Snes9x direto não tem som: a live usa o EmuHawk")
        core = Settings.load().snes9x_core()
        if core is None:
            raise GameError("núcleo Snes9x não configurado (snes-gym config set --snes9x-core)")
        if in_process:
            return LocalInstance(core, Path(game.rom), workdir, player=player)
        return RetroInstance(core, Path(game.rom), workdir, player=player, hidden=hidden)
    if in_process:
        raise GameError("só o Snes9x direto roda no mesmo processo (--backend snes9x)")
    return EmuHawkInstance(
        emuhawk(), Path(game.rom), workdir, player=player, timeout_ms=timeout_ms, sound=sound, hidden=hidden
    )


def open_env(
    game: GameDefinition,
    workdir: Path,
    *,
    speed_percent: int | None = None,
    max_steps: int | None = None,
    sound: bool = False,
    hidden: bool = False,
    backend: str = "",
    in_process: bool = False,
) -> tuple[EmuHawkInstance | RetroInstance | LocalInstance, GameEnv]:
    """EmuHawk com a ROM do jogo, conferida pelo SHA-1 que o core calcula, e o ambiente de treino ligado nele."""
    inst = instance(game, workdir, sound=sound, hidden=hidden, backend=backend, in_process=in_process)
    link = inst.start()
    try:
        assert link.hello is not None
        if link.hello.system_id != "SNES":
            raise GameError(f"a ROM abriu como {link.hello.system_id}, não SNES")
        if game.rom_sha1 and link.hello.rom_hash.lower() != game.rom_sha1:
            raise GameError(
                "a ROM aberta não é a do jogo (SHA-1 diferente): os endereços da RAM não valem para ela"
            )
        link.set_speed(speed_percent or game.speed_percent)
        return inst, GameEnv(link, game, max_steps=max_steps)
    except Exception:
        inst.stop()
        raise
