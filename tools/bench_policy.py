"""Mede o lado da rede, sem emulador: forward da policy por tamanho de lote na CPU e na CUDA (com a cópia do lote) e
uma atualização PPO inteira com dados sorteados no formato do modelo, por tamanho de minibatch.

    uv run python tools/bench_policy.py <model.zip> --out policy.json

O update roda sem teto de KL (todas as épocas): é o custo máximo de uma atualização; o treino real corta antes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


class Shapes(gym.Env):
    def __init__(self, observation_space: gym.Space, action_space: gym.Space) -> None:
        self.observation_space, self.action_space = observation_space, action_space

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[Any, dict]:
        return self.observation_space.sample(), {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        return self.observation_space.sample(), 0.0, False, False, {}


def percentiles(values: list[float]) -> dict[str, float]:
    a = np.asarray(values) * 1000
    return {"p50_ms": round(float(np.percentile(a, 50)), 3), "p95_ms": round(float(np.percentile(a, 95)), 3)}


def forward(model_path: str, device: str, batches: list[int], repeats: int) -> dict[str, Any]:
    model = PPO.load(model_path, device=device)
    space = model.observation_space
    out = {}
    for batch in batches:
        obs = np.stack([space.sample() for _ in range(batch)])
        times = []
        for i in range(repeats + 10):
            start = time.perf_counter()
            with torch.no_grad():
                tensor, _ = model.policy.obs_to_tensor(obs)
                actions, _, _ = model.policy(tensor)
                actions.cpu().numpy()
            if i >= 10:
                times.append(time.perf_counter() - start)
        out[str(batch)] = percentiles(times)
    return out


def update(model_path: str, envs: int, n_steps: int, batch: int, epochs: int, repeats: int) -> dict[str, Any]:
    loaded = PPO.load(model_path, device="cpu")
    vec = DummyVecEnv([lambda: Shapes(loaded.observation_space, loaded.action_space)] * envs)
    model = PPO(
        "CnnPolicy", vec, n_steps=n_steps, batch_size=batch, n_epochs=epochs, device="cuda", verbose=0
    )
    model.policy.load_state_dict(loaded.policy.state_dict())
    from stable_baselines3.common.logger import configure

    model.set_logger(configure(None, []))
    buffer = model.rollout_buffer
    rng = np.random.default_rng(0)
    times = []
    for _ in range(repeats):
        buffer.reset()
        for _ in range(n_steps):
            obs = np.stack([loaded.observation_space.sample() for _ in range(envs)])
            buffer.add(
                obs,
                rng.integers(loaded.action_space.n, size=(envs, 1)),
                rng.normal(size=envs).astype(np.float32),
                np.zeros(envs, dtype=bool),
                torch.zeros(envs),
                torch.full((envs,), -4.0),
            )
        buffer.compute_returns_and_advantage(torch.zeros(envs), np.zeros(envs, dtype=bool))
        torch.cuda.synchronize()
        start = time.perf_counter()
        model.train()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    gradient_steps = epochs * (envs * n_steps // batch)
    best = min(times)
    return {
        "envs": envs,
        "n_steps": n_steps,
        "batch_size": batch,
        "epochs": epochs,
        "gradient_steps": gradient_steps,
        "update_s": [round(t, 3) for t in times],
        "ms_per_gradient_step": round(best * 1000 / gradient_steps, 3),
        "samples_per_s": round(envs * n_steps * epochs / best, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--batches", default="1,4,8,16,32")
    ap.add_argument("--minibatches", default="128,256,512,1024")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--n-steps", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    batches = [int(b) for b in args.batches.split(",")]
    result: dict[str, Any] = {
        "model": args.model,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_threads": torch.get_num_threads(),
        "forward_cpu": forward(args.model, "cpu", batches, 200),
        "forward_cuda": forward(args.model, "cuda", batches, 200),
        "updates": [],
    }
    print("forward cpu", result["forward_cpu"], flush=True)
    print("forward cuda", result["forward_cuda"], flush=True)
    for batch in (int(b) for b in args.minibatches.split(",")):
        run = update(args.model, args.envs, args.n_steps, batch, args.epochs, args.repeats)
        result["updates"].append(run)
        print(
            f"minibatch {batch}: update {min(run['update_s'])} s, {run['gradient_steps']} passos de gradiente, "
            f"{run['ms_per_gradient_step']} ms/passo",
            flush=True,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
