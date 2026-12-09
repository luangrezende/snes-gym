"""Avalia um modelo luta a luta contra cada adversário da campanha, com intervalo de confiança: é a régua para dizer
se um treino melhorou ou esqueceu alguém. Fora do treino, com ambientes em paralelo.

    uv run python tools/eval_opponents.py sf2t <model.zip> --fights 20 --envs 8 --out eval.json
    uv run python tools/eval_opponents.py sf2t <model.zip> --levels Sagat,Vega --fights 50 --mode argmax

Modo `sample` sorteia a ação pelas probabilidades da rede (como o treino e a live); `argmax` pega a mais provável.
O jogo é determinístico: em argmax, lutas da mesma largada se repetem iguais e não contam como amostras
independentes (o relatório diz quantas largadas distintas houve)."""

from __future__ import annotations

import argparse
import json
import math
import queue
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from snes_gym.game import load_game, parse, write_json_atomic
from snes_gym.session import open_env
from snes_gym.training.widen import load_game_policy


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half)


REVIEW_FLOOR = 0.1


def review_weight(win_rate: float) -> float:
    """Quem ela já domina ainda revisa um pouco: esquecer também é perder."""
    return round(max(REVIEW_FLOOR, 1.0 - win_rate), 2)


def write_review_weights(game: Any, weights: dict[str, float]) -> None:
    assert game.path is not None
    raw = json.loads(game.path.read_text(encoding="utf-8"))
    raw["campaign"]["review_weights"] = weights
    parse(raw, game.path)
    write_json_atomic(game.path, raw)


def fight(env: Any, model: Any, lock: threading.Lock, mode: str, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    prev = dict(env.last_values)
    dealt = taken = steps = 0.0
    done = False
    info: dict[str, Any] = {}
    while not done:
        with lock, torch.no_grad():
            tensor, _ = model.policy.obs_to_tensor(obs)
            probs = model.policy.get_distribution(tensor).distribution.probs[0].cpu().numpy()
        action = (
            int(probs.argmax()) if mode == "argmax" else int(rng.choice(len(probs), p=probs / probs.sum()))
        )
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
        v = env.last_values
        if prev.get("p1hp", 0) > 0 and prev.get("p2hp", 0) > 0:
            dealt += max(0.0, prev["p2hp"] - v["p2hp"])
            taken += max(0.0, prev["p1hp"] - v["p1hp"])
        prev = dict(v)
        steps += 1
    v = env.last_values
    return {
        "outcome": info.get("outcome", "truncated"),
        "won": info.get("outcome") == "finished",
        "rounds_won": int(v.get("p1wins", 0)),
        "rounds_lost": int(v.get("p2wins", 0)),
        "dealt": dealt,
        "taken": taken,
        "steps": int(steps),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game")
    ap.add_argument("model")
    ap.add_argument("--levels", default="", help="nomes separados por vírgula (padrão: todos)")
    ap.add_argument("--fights", type=int, default=20)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--mode", choices=("sample", "argmax"), default="sample")
    ap.add_argument("--seed", type=int, default=1000, help="semente base: luta i usa seed + i")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--review-weights",
        action="store_true",
        help="grava campaign.review_weights no game.json: 1 - vitórias, com piso (revisão vai a quem ela mais perde)",
    )
    args = ap.parse_args()

    game = load_game(args.game)
    wanted = {x.strip() for x in args.levels.split(",") if x.strip()}
    levels = [lv for lv in game.campaign.levels if not wanted or lv.name in wanted]
    levels = [lv for lv in levels if game.state_path(lv.states[0]).is_file()]
    model = load_game_policy(args.model, game)
    model.policy.to(args.device)
    lock = threading.Lock()
    jobs: queue.Queue[tuple[int, int, str]] = queue.Queue()
    for li, lv in enumerate(levels):
        for i in range(args.fights):
            jobs.put((li, i, lv.states[i % len(lv.states)]))
    results: list[list[dict[str, Any]]] = [[] for _ in levels]
    work = Path(tempfile.mkdtemp(prefix="snesgym-eval-"))
    errors: list[str] = []

    def worker(slot: int) -> None:
        inst, env = open_env(game, work / f"emu-{slot}", max_steps=game.evaluation.max_steps, hidden=True)
        try:
            while True:
                try:
                    li, i, state = jobs.get_nowait()
                except queue.Empty:
                    return
                env.start_pool = [state]
                outcome = fight(env, model, lock, args.mode, args.seed + i)
                outcome["state"] = state
                results[li].append(outcome)
        except Exception as exc:  # o relatório diz que a avaliação ficou incompleta, sem esconder o motivo
            errors.append(f"{type(exc).__name__}: {exc}")
        finally:
            inst.stop()

    started = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(s,)) for s in range(args.envs)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    report: dict[str, Any] = {
        "game": game.id,
        "model": args.model,
        "mode": args.mode,
        "fights_per_level": args.fights,
        "seed": args.seed,
        "minutes": round((time.perf_counter() - started) / 60, 1),
        "errors": errors,
        "levels": [],
    }
    print(
        f"{'adversário':<10} {'n':>3} {'vitórias':>8} {'IC 95%':>13} {'rounds':>7} {'dano':>5} {'sofrido':>7}"
    )
    for lv, rows in zip(levels, results, strict=True):
        n, wins = len(rows), sum(r["won"] for r in rows)
        low, high = wilson(wins, n)
        entry = {
            "level": lv.name,
            "n": n,
            "wins": wins,
            "win_rate": round(wins / n, 3) if n else None,
            "wilson95": [round(low, 3), round(high, 3)],
            "distinct_states": len({r["state"] for r in rows}),
            "rounds_won_mean": round(float(np.mean([r["rounds_won"] for r in rows])), 2) if n else None,
            "dealt_mean": round(float(np.mean([r["dealt"] for r in rows])), 1) if n else None,
            "taken_mean": round(float(np.mean([r["taken"] for r in rows])), 1) if n else None,
            "fights": rows,
        }
        report["levels"].append(entry)
        if n:
            print(
                f"{lv.name:<10} {n:>3} {wins / n:>8.0%} {f'{low:.0%}–{high:.0%}':>13} "
                f"{entry['rounds_won_mean']:>7} {entry['dealt_mean']:>5.0f} {entry['taken_mean']:>7.0f}"
            )
    if errors:
        print("erros:", errors)
    if args.review_weights and not errors:
        weights = {e["level"]: review_weight(e["win_rate"]) for e in report["levels"] if e["n"]}
        write_review_weights(game, weights)
        print("review_weights:", weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
