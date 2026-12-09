"""Telemetria do treino em arquivos que o app lê (versão 2), na pasta do run:
- meta.json: jogo, ações, viewport, orçamento;
- live.json: último passo amostrado (frame do emulador, entrada da rede, probabilidades, recompensa por termo, sinais
  da RAM), trocado de forma atômica algumas vezes por segundo;
- episodes.jsonl: uma linha por episódio; updates.jsonl: uma linha por atualização do PPO;
- reward-changes.jsonl: cada mudança de recompensa aplicada ao vivo;
- emulators.jsonl: cada EmuHawk que parou de responder e foi reaberto;
- campaign.jsonl: largadas gravadas no caminho (publicadas, repetidas, descartadas por morte), fase seguinte gravada
  e ações acrescentadas ao modelo retomado.
Um arquivo `stop` na pasta pede para o treino parar e salvar.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from snes_gym.env import GameEnv
from snes_gym.game import GameDefinition, write_json_atomic
from snes_gym.training.screens import ScreenWriter
from snes_gym.worker import png_b64, rgb_png, stacked_png

TELEMETRY_VERSION = 2


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"v": TELEMETRY_VERSION, "t": time.time(), **payload}, ensure_ascii=False) + "\n")


def locked_log(path: Path) -> Callable[[dict[str, Any]], None]:
    """Linha por evento, de várias threads (um emulador por thread no treino)."""
    lock = threading.Lock()

    def log(payload: dict[str, Any]) -> None:
        with lock:
            append_jsonl(path, payload)

    return log


@torch.inference_mode()
def policy_view(model: Any, obs: np.ndarray) -> tuple[list[float], float]:
    """Probabilidade de cada ação e valor estimado para uma observação, pela própria policy."""
    tensor, _ = model.policy.obs_to_tensor(obs)
    probs = model.policy.get_distribution(tensor).distribution.probs[0].detach().cpu().numpy()
    return probs.astype(float).tolist(), float(model.policy.predict_values(tensor)[0].item())


def attention_map(model: Any, obs: np.ndarray) -> np.ndarray:
    """Onde a última camada convolucional da policy mais acende (0 a 1), na grade dela."""
    from stable_baselines3.common.preprocessing import preprocess_obs

    policy = model.policy
    extractor = policy.features_extractor if policy.share_features_extractor else policy.pi_features_extractor
    tensor, _ = policy.obs_to_tensor(obs)
    with torch.no_grad():
        pixels = preprocess_obs(tensor, policy.observation_space, normalize_images=policy.normalize_images)
        heat = extractor.cnn[:-1](pixels)[0].mean(0).cpu().numpy()
    low, high = float(heat.min()), float(heat.max())
    return (heat - low) / (high - low) if high > low else np.zeros_like(heat)


class NetworkView:
    """Recorte da rede que decide agora: canais da última convolução → neurônios da camada densa → ações mais
    prováveis, cada ligação pesando quanto empurrou o destino neste quadro (peso × ativação, de -1 a 1). Neurônios e
    canais saem pela influência média recente, para o desenho não pular de neurônio a cada quadro."""

    def __init__(self, inputs: int = 6, hidden: int = 10, outputs: int = 4, keep: float = 0.95) -> None:
        self.inputs, self.hidden, self.outputs, self.keep = inputs, hidden, outputs, keep
        self._hidden_score: torch.Tensor | None = None
        self._input_score: torch.Tensor | None = None

    def _smooth(self, old: torch.Tensor | None, now: torch.Tensor) -> torch.Tensor:
        return now if old is None or old.shape != now.shape else self.keep * old + (1 - self.keep) * now

    @torch.inference_mode()
    def __call__(
        self, model: Any, obs: np.ndarray, probs: list[float], action: int, labels: list[str]
    ) -> dict:
        from stable_baselines3.common.preprocessing import preprocess_obs

        policy = model.policy
        extractor = policy.features_extractor
        dense = getattr(extractor, "linear", None)
        if not policy.share_features_extractor or len(policy.mlp_extractor.policy_net) or dense is None:
            return {}
        tensor, _ = policy.obs_to_tensor(obs)
        pixels = preprocess_obs(tensor, policy.observation_space, normalize_images=policy.normalize_images)
        conv = extractor.cnn[:-1](pixels)[0]
        hidden = dense(conv.reshape(1, -1))[0]
        weights = policy.action_net.weight

        ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[: self.outputs]
        if action not in ranked:
            ranked[-1] = action
        out = torch.tensor(ranked, device=hidden.device)
        self._hidden_score = self._smooth(self._hidden_score, (weights[out] * hidden).abs().sum(0))
        hid = torch.sort(torch.topk(self._hidden_score, min(self.hidden, hidden.numel())).indices).values

        channels = conv.shape[0]
        push = (dense[0].weight[hid].view(len(hid), channels, -1) * conv.view(1, channels, -1)).sum(-1)
        self._input_score = self._smooth(self._input_score, push.abs().sum(0))
        ins = torch.sort(torch.topk(self._input_score, min(self.inputs, channels)).indices).values

        to_hidden = push[:, ins].T
        to_output = (weights[out][:, hid] * hidden[hid]).T
        level = conv.mean((1, 2))

        def scaled(t: torch.Tensor, top: torch.Tensor | None = None) -> list:
            peak = float((t.abs().max() if top is None else top).clamp(min=1e-9))
            return np.round((t / peak).clamp(-1, 1).cpu().numpy(), 2).tolist()

        return {
            "inputs": scaled(level[ins], level.max()),
            "hidden": scaled(hidden[hid], hidden.max()),
            "outputs": [{"label": labels[i], "p": round(probs[i], 3), "chosen": i == action} for i in ranked],
            "to_hidden": scaled(to_hidden),
            "to_output": scaled(to_output),
        }


def attention_png(model: Any, obs: np.ndarray) -> str:
    return png_b64(np.round(255 * attention_map(model, obs)).astype(np.uint8))


def sample_action(probs: list[float], rng: np.random.Generator) -> int:
    """Sorteia a ação pelas probabilidades da policy, como o treino joga."""
    p = np.asarray(probs, dtype=np.float64)
    return int(rng.choice(len(p), p=p / p.sum()))


def decision(
    game: GameDefinition,
    action: int,
    probs: list[float],
    value: float,
    info: dict[str, Any],
    episode_terms: dict[str, float],
    episode: int,
    step: int,
) -> dict[str, Any]:
    labels = [a.name for a in game.actions]
    return {
        "episode": episode,
        "step": step,
        "action": action,
        "action_label": labels[action],
        "buttons": list(game.actions[action].buttons),
        "probs": [{"label": lbl, "p": round(p, 4)} for lbl, p in zip(labels, probs, strict=True)],
        "value": round(value, 3),
        "reward_terms": {k: round(v, 4) for k, v in info.get("reward_terms", {}).items()},
        "episode_terms": {k: round(v, 3) for k, v in episode_terms.items()},
        "progress": round(float(info.get("progress", 0.0)), 2),
        "signals": {k: round(float(v), 3) for k, v in info.get("signals", {}).items()},
        "active": list(info.get("active", [])),
        "flags": list(info.get("flags", [])),
        "emu_frame": int(info.get("emu_frame", 0)),
    }


def write_meta(run_dir: Path, game: GameDefinition, payload: dict[str, Any]) -> None:
    write_json_atomic(
        run_dir / "meta.json",
        {
            "v": TELEMETRY_VERSION,
            "game": game.id,
            "game_name": game.name,
            "method": "PPO",
            "started": time.time(),
            "actions": [a.name for a in game.actions],
            "progress_label": game.progress.label if game.progress.value else "",
            "viewport": game.viewport.as_list(),
            "rewards": {
                t.id: {"label": t.label, "weight": t.weight, "enabled": t.enabled} for t in game.rewards
            },
            **payload,
        },
    )


class TelemetryCallback(BaseCallback):
    def __init__(
        self,
        run_dir: Path,
        env: GameEnv,
        envs: list[GameEnv] | None = None,
        hz: float = 4.0,
        deadline: float | None = None,
    ) -> None:
        super().__init__()
        self.run_dir, self.env, self.interval, self.deadline = run_dir, env, 1.0 / hz, deadline
        self.envs = envs or [env]
        self.screens = ScreenWriter(env.game.id, max_hz=30.0)
        self.episode = 0
        self.step_in_episode = [0]
        self.terms: list[dict[str, float]] = [{}]
        self.term_steps: list[dict[str, int]] = [{}]
        self.errors = 0
        self.last_error = ""
        self._last = 0.0
        self._t0 = time.perf_counter()
        self._steps0 = 0
        self._revision = 0
        self._rollout_started = 0.0
        self._rollout_ended = 0.0
        self._last_update_s: float | None = None
        self._updates_before: float | None = None

    def _safe(self, write: Any, *args: Any) -> None:
        """Falha de telemetria (arquivo preso pelo leitor, disco) vai para o relatório; o treino segue."""
        try:
            write(*args)
        except OSError as exc:
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"

    def _on_training_start(self) -> None:
        self._steps0 = self.model.num_timesteps
        n = self.training_env.num_envs
        self.step_in_episode, self.terms, self.term_steps = (
            [0] * n,
            [{} for _ in range(n)],
            [{} for _ in range(n)],
        )
        episodes = self.run_dir / "episodes.jsonl"
        self.episode = sum(1 for _ in episodes.open(encoding="utf-8")) if episodes.is_file() else 0

    def _reward_revision(self) -> int:
        live = self.env.live
        if live is None or live.revision == self._revision:
            return self._revision
        self._revision = live.revision
        self._safe(
            append_jsonl,
            self.run_dir / "reward-changes.jsonl",
            {
                "revision": live.revision,
                "timesteps": int(self.model.num_timesteps),
                "rewards": {t.id: {"weight": t.weight, "enabled": t.enabled} for t in self.env.game.rewards},
            },
        )
        return self._revision

    def _on_step(self) -> bool:
        infos = self.locals["infos"]
        actions = np.asarray(self.locals["actions"]).reshape(len(infos), -1)[:, 0]
        revision = self._reward_revision()
        for i, info in enumerate(infos):
            self._track(i, info, revision)
        self.screens.write([e.last_frame.pixels for e in self.envs if e.last_frame is not None])
        now = time.perf_counter()
        if now - self._last >= self.interval:
            self._last = now
            self._write_live(int(actions[0]), infos[0], now, revision)
        for i, info in enumerate(infos):
            if "episode" in info or "emulator_restart" in info:
                self.step_in_episode[i] = 0
                self.terms[i], self.term_steps[i] = {}, {}
        if (self.run_dir / "stop").exists():
            return False
        return self.deadline is None or time.monotonic() < self.deadline

    def _track(self, i: int, info: dict[str, Any], revision: int) -> None:
        self.step_in_episode[i] += 1
        for k in info.get("active", ()):
            self.term_steps[i][k] = self.term_steps[i].get(k, 0) + 1
        for k, v in info.get("reward_terms", {}).items():
            self.terms[i][k] = self.terms[i].get(k, 0.0) + float(v)
        if "episode" not in info:
            return
        self._safe(
            append_jsonl,
            self.run_dir / "episodes.jsonl",
            {
                "episode": self.episode,
                "timesteps": int(self.model.num_timesteps),
                "reward": round(float(info["episode"]["r"]), 3),
                "steps": int(info["episode"]["l"]),
                "progress": round(float(info.get("progress", 0.0)), 2),
                "outcome": info.get("outcome", ""),
                "terms": {k: round(v, 3) for k, v in self.terms[i].items()},
                "term_steps": dict(self.term_steps[i]),
                "start": info.get("start", ""),
                "persona": (getattr(self.envs[i].pool_fn, "badge", None) or {}).get("id", ""),
                "reward_revision": revision,
            },
        )
        self.episode += 1

    def _write_live(self, action: int, info: dict[str, Any], now: float, revision: int) -> None:
        obs = self.locals["obs_tensor"][0].detach().cpu().numpy().astype(np.uint8)
        probs, value = policy_view(self.model, obs)
        frame = self.env.last_frame
        live = self.env.live
        payload = {
            "v": TELEMETRY_VERSION,
            "t": time.time(),
            "timesteps": int(self.model.num_timesteps),
            "steps_per_s": round((self.model.num_timesteps - self._steps0) / max(now - self._t0, 1e-9), 1),
            "net_shape": list(obs.shape),
            "net_png": stacked_png(
                obs[: self.env.game.perception.shape[0]], self.env.game.perception.grayscale
            ),
            "raw_png": rgb_png(frame.pixels) if frame is not None else None,
            "viewport": self.env.game.viewport.as_list(),
            "reward_revision": revision,
            "reward_error": live.error if live else None,
            "screens": 0 if self.screens.disabled else len(self.envs),
            "roles": [getattr(e.pool_fn, "role_now", None) for e in self.envs],
            "personas": [getattr(e.pool_fn, "badge", None) for e in self.envs],
            **decision(
                self.env.game,
                action,
                probs,
                value,
                info,
                self.terms[0],
                self.episode,
                self.step_in_episode[0],
            ),
        }
        self._safe(write_json_atomic, self.run_dir / "live.json", payload)

    def _on_training_end(self) -> None:
        self.screens.close()

    def _on_rollout_start(self) -> None:
        now = time.perf_counter()
        if self._rollout_ended:
            self._last_update_s = now - self._rollout_ended
        self._rollout_started = now

    def _on_rollout_end(self) -> None:
        """Os valores train/ são da atualização anterior; update_s também. epochs_run sai do contador do SB3, que
        só avança nas épocas que o teto de KL deixou terminar."""
        self._rollout_ended = time.perf_counter()
        values = {
            k.split("/", 1)[1]: float(v)
            for k, v in self.model.logger.name_to_value.items()
            if k.startswith("train/")
        }
        timing: dict[str, float] = {"collect_s": round(self._rollout_ended - self._rollout_started, 3)}
        if self._last_update_s is not None:
            timing["update_s"] = round(self._last_update_s, 3)
        updates = values.get("n_updates")
        if updates is not None and self._updates_before is not None:
            timing["epochs_run"] = updates - self._updates_before
        if updates is not None:
            self._updates_before = updates
        if values:
            self._safe(
                append_jsonl,
                self.run_dir / "updates.jsonl",
                {"timesteps": int(self.model.num_timesteps), **values, **timing},
            )
