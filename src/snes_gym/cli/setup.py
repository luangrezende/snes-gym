"""Ambiente e jogos: doctor, config, criação/importação/checagem de jogos e prova da ponte sem ROM."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

from snes_gym import __version__
from snes_gym import game as g
from snes_gym.cli.common import EXIT_BLOCKED, EXIT_FAIL, EXIT_OK, blocked, emit
from snes_gym.paths import Settings, data_home, game_dir, games_dir, instance_dir
from snes_gym.worker import percentile


def _gpu() -> str:
    if not shutil.which("nvidia-smi"):
        return "nvidia-smi ausente"
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    return out.stdout.strip() or out.stderr.strip()


def _torch() -> str:
    if importlib.util.find_spec("torch") is None:
        return "não instalado (uv sync --extra ml)"
    import torch

    return f"{torch.__version__} cuda={'sim' if torch.cuda.is_available() else 'não'}"


def game_summary(path: Path) -> dict[str, Any]:
    try:
        game = g.load(path)
    except g.GameError as exc:
        return {"id": path.parent.name, "name": path.parent.name, "problems": [str(exc)], "ready": False}
    from snes_gym.training.rival import current

    champ = current(game)
    problems = game.check()
    return {
        "id": game.id,
        "name": game.name,
        "rom": game.rom,
        "actions": len(game.actions),
        "rewards": sum(t.enabled for t in game.rewards),
        "start_states": len(set(game.start_states)),
        "problems": problems,
        "ready": not problems,
        "champion": champ["metrics_view"] | {"version": champ["version"]} if champ else None,
    }


def cmd_doctor(args: argparse.Namespace) -> int:
    emu = Settings.load().emuhawk()
    games = [game_summary(p) for p in g.list_games(games_dir())]
    report = {
        "snes_gym": __version__,
        "python": platform.python_version(),
        "data": str(data_home()),
        "gpu": _gpu(),
        "torch": _torch(),
        "emuhawk": str(emu) if emu else "BLOCKED: não configurado (snes-gym config set --emuhawk)",
        "snes9x_core": str(
            Settings.load().snes9x_core() or "não configurado (snes-gym config set --snes9x-core)"
        ),
        "games": f"{len(games)} ({sum(x['ready'] for x in games)} prontos para treinar)",
    }
    emit(report, args.json)
    return EXIT_OK if emu else EXIT_BLOCKED


def cmd_config_set(args: argparse.Namespace) -> int:
    settings = Settings.load()
    if args.emuhawk:
        path = Path(args.emuhawk)
        if not path.is_file():
            print(f"EmuHawk não encontrado: {path}", file=sys.stderr)
            return EXIT_FAIL
        settings.emuhawk_path = str(path.resolve())
    if args.snes9x_core:
        path = Path(args.snes9x_core)
        if not path.is_file():
            print(f"núcleo Snes9x não encontrado: {path}", file=sys.stderr)
            return EXIT_FAIL
        settings.snes9x_core_path = str(path.resolve())
    print(f"salvo em {settings.save()}")
    return EXIT_OK


def slug(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_name.lower()).strip("-")[:40] or "jogo"


def cmd_game_list(args: argparse.Namespace) -> int:
    rows = [game_summary(p) for p in g.list_games(games_dir())]
    if args.json:
        emit(rows, True)
    else:
        for r in rows:
            state = "pronto" if r["ready"] else "; ".join(r["problems"])
            print(f"{r['id']:<20} {r['name']:<30} {state}")
    return EXIT_OK


def _create(raw: dict[str, Any], rom: Path | None, game_id: str, force: bool) -> Path:
    target = game_dir(game_id) / "game.json"
    if target.exists() and not force:
        raise g.GameError(f"o jogo '{game_id}' já existe ({target})")
    raw = {**raw, "format": g.FORMAT, "id": game_id}
    if rom is not None:
        if not rom.is_file():
            raise g.GameError(f"ROM não encontrada: {rom}")
        sha1 = g.sha1_of(rom)
        if raw.get("rom_sha1") and raw["rom_sha1"].lower() != sha1:
            raise g.GameError("a ROM não é a mesma em que o preset foi verificado (SHA-1 diferente)")
        raw["rom"], raw["rom_sha1"] = str(rom.resolve()), sha1
    g.parse(raw)
    g.write_json_atomic(target, raw)
    (target.parent / "states").mkdir(exist_ok=True)
    return target


def cmd_game_new(args: argparse.Namespace) -> int:
    raw: dict[str, Any] = {
        "name": args.name,
        "viewport": [0, 0, 1, 1],
        "perception": {"width": 96, "height": 84, "grayscale": True, "stack": 4},
        "actions": [{"name": "nada", "buttons": []}],
        "rewards": [{"id": "time", "label": "Tempo", "kind": "step", "weight": -0.01}],
    }
    try:
        path = _create(raw, Path(args.rom), args.id or slug(args.name), args.force)
    except g.GameError as exc:
        emit({"status": "FAIL", "reason": str(exc)}, args.json)
        return EXIT_FAIL
    emit({"status": "ok", "id": path.parent.name, "path": str(path)}, args.json)
    return EXIT_OK


def cmd_game_import(args: argparse.Namespace) -> int:
    preset = Path(args.preset)
    raw = json.loads(preset.read_text(encoding="utf-8"))
    try:
        path = _create(
            raw, Path(args.rom) if args.rom else None, args.id or raw.get("id", slug(preset.stem)), args.force
        )
    except g.GameError as exc:
        emit({"status": "FAIL", "reason": str(exc)}, args.json)
        return EXIT_FAIL
    emit({"status": "ok", "id": path.parent.name, "path": str(path)}, args.json)
    return EXIT_OK


def cmd_game_check(args: argparse.Namespace) -> int:
    path = game_dir(args.id) / "game.json"
    if not path.is_file():
        return blocked(f"jogo '{args.id}' não existe", args.json)
    summary = game_summary(path)
    emit(summary, args.json)
    return EXIT_OK if summary["ready"] else EXIT_BLOCKED


def cmd_bridge_smoke(args: argparse.Namespace) -> int:
    """EmuHawk real sem ROM (NullEmulator): prova socket, Lua, frameadvance e captura; o jogo não é testado."""
    from snes_gym.bridge.launcher import EmuHawkInstance

    emu = Settings.load().emuhawk()
    if emu is None:
        return blocked("EmuHawk não configurado", args.json)
    inst = EmuHawkInstance(emu, None, instance_dir("smoke"), player=2)
    started = time.perf_counter()
    link = inst.start(connect_timeout_s=120)
    connect_s = time.perf_counter() - started
    rtts: list[float] = []
    try:
        frame = None
        for _ in range(args.steps):
            frame = link.step({}, repeat=1)
            rtts.append(link.last_rtt_ms)
        assert frame is not None
        report = {
            "status": "PASS (ponte real com NullEmulator; jogo não testado)",
            "connect_s": round(connect_s, 2),
            "frame": f"{frame.pixels.shape[1]}x{frame.pixels.shape[0]}",
            "steps": len(rtts),
            "rtt_ms_p50": round(statistics.median(rtts), 2),
            "rtt_ms_p95": round(percentile(rtts, 0.95), 2),
        }
    finally:
        inst.stop()
    emit(report, args.json)
    return EXIT_OK


def register(sub: Any) -> None:
    sub.add_parser("doctor", help="diagnóstico do ambiente").set_defaults(func=cmd_doctor)

    config = sub.add_parser("config", help="configuração local").add_subparsers(dest="action", required=True)
    cs = config.add_parser("set", help="caminho do EmuHawk e do núcleo Snes9x (libretro) do treino rápido")
    cs.add_argument("--emuhawk")
    cs.add_argument("--snes9x-core")
    cs.set_defaults(func=cmd_config_set)

    game = sub.add_parser("game", help="jogos").add_subparsers(dest="action", required=True)
    game.add_parser("list", help="jogos e o que falta para treinar").set_defaults(func=cmd_game_list)
    gn = game.add_parser("new", help="cria um jogo a partir de uma ROM")
    gn.add_argument("--name", required=True)
    gn.add_argument("--rom", required=True)
    gn.add_argument("--id", default="")
    gn.add_argument("--force", action="store_true")
    gn.set_defaults(func=cmd_game_new)
    gi = game.add_parser("import", help="cria um jogo a partir de um preset (configs/games)")
    gi.add_argument("preset")
    gi.add_argument("--rom", default="")
    gi.add_argument("--id", default="")
    gi.add_argument("--force", action="store_true")
    gi.set_defaults(func=cmd_game_import)
    gc = game.add_parser("check", help="valida a definição e diz o que falta para treinar")
    gc.add_argument("id")
    gc.set_defaults(func=cmd_game_check)

    bridge = sub.add_parser("bridge", help="ponte com o EmuHawk").add_subparsers(dest="action", required=True)
    bs = bridge.add_parser("smoke", help="EmuHawk real sem ROM: socket, Lua, frameadvance, captura")
    bs.add_argument("--steps", type=int, default=300)
    bs.set_defaults(func=cmd_bridge_smoke)
