"""Cópia isolada de um jogo para experimento: mesmo game.json e largadas, outro id, sem Rival. Treinos de braços
diferentes rodam ao mesmo tempo sem dividir game.json, largadas automáticas nem campeão; o original não muda.

    uv run python tools/experiment_game.py sf2t sf2tx-ctl --set campaign.target=Sagat --set campaign.review_share=0

`--set caminho=valor` troca um campo (valor em JSON; texto sem aspas vale como texto)."""

from __future__ import annotations

import argparse
import json
import shutil

from snes_gym.game import load_game, parse, write_json_atomic
from snes_gym.paths import data_home


def value(text: str) -> object:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("target")
    ap.add_argument("--set", action="append", default=[], metavar="CAMINHO=VALOR")
    args = ap.parse_args()
    source = load_game(args.source)
    assert source.path is not None
    folder = data_home() / "games" / args.target
    if folder.exists():
        raise SystemExit(f"{folder} já existe: experimento novo pede id novo")
    raw = json.loads(source.path.read_text(encoding="utf-8"))
    raw["id"] = args.target
    raw["name"] = f"{raw.get('name', args.source)} ({args.target})"
    for item in args.set:
        path, _, text = item.partition("=")
        node = raw
        *parents, leaf = path.split(".")
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value(text)
    folder.mkdir(parents=True)
    shutil.copytree(source.path.parent / "states", folder / "states")
    parse(raw, folder / "game.json")
    write_json_atomic(folder / "game.json", raw)
    print(f"{args.target}: {folder}")


if __name__ == "__main__":
    main()
