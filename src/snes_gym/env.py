from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import gymnasium as gym
import numpy as np

from snes_gym import game as g
from snes_gym.bridge.link import Frame
from snes_gym.expr import Expr
from snes_gym.perception import FrameStack, preprocess
from snes_gym.reward import RewardEngine


class EmulatorLink(Protocol):
    def step(self, buttons: dict[str, bool], repeat: int = 1) -> Frame: ...

    def load_state(self, path: str) -> Frame: ...

    def read_memory(self, fields: list[tuple[str, int, str]]) -> list[float]: ...


class SignalReader:
    """Lê os sinais de RAM num pedido só e calcula os derivados na ordem em que foram declarados."""

    def __init__(self, signals: list[g.Signal]) -> None:
        self._memory = [s for s in signals if s.address is not None]
        self._fields = [(s.domain, int(s.address), s.kind) for s in self._memory if s.address is not None]
        self._derived = [(s.name, Expr(s.expr)) for s in signals if s.expr]

    @property
    def fields(self) -> list[tuple[str, int, str]]:
        return self._fields

    def read(self, link: EmulatorLink) -> dict[str, float]:
        return self.derive(link.read_memory(self._fields))

    def derive(self, raw: list[float]) -> dict[str, float]:
        values = dict(zip((s.name for s in self._memory), raw, strict=True))
        for name, expr in self._derived:
            values[name] = expr(values)
        return values


class LiveRewards:
    """Relê o game.json enquanto o treino roda. Sinais, pesos, termos e campanha valem no passo seguinte; progresso
    e fim de episódio no próximo reset. Definição inválida não derruba o treino: a anterior continua e o erro fica em
    `error`."""

    def __init__(
        self, path: Path, on_change: Callable[[g.GameDefinition], None], interval_s: float = 0.5
    ) -> None:
        self.path, self.on_change, self.interval_s = path, on_change, interval_s
        self.revision = 0
        self.error: str | None = None
        self._stamp = self._mtime()
        self._checked = time.monotonic()

    def _mtime(self) -> float:
        try:
            return self.path.stat().st_mtime
        except OSError:
            return 0.0

    def poll(self) -> None:
        now = time.monotonic()
        if now - self._checked < self.interval_s:
            return
        self._checked = now
        stamp = self._mtime()
        if stamp == self._stamp:
            return
        self._stamp = stamp
        try:
            definition = g.load(self.path)
        except (g.GameError, OSError) as exc:
            self.error = str(exc)
            return
        self.error = None
        self.revision += 1
        self.on_change(definition)


class GameEnv(gym.Env[np.ndarray, int]):
    """Treino controlado: reset por savestate e velocidade acima de 100%. Nunca usar numa partida contra humano.

    A observação é só a pilha de frames da viewport; os sinais da RAM vão em `info` para recompensa e auditoria."""

    metadata = {"render_modes": []}

    def __init__(self, link: EmulatorLink, game: g.GameDefinition, *, max_steps: int | None = None) -> None:
        if not game.start_states:
            raise g.GameError("o jogo precisa de ao menos uma largada (savestate)")
        if not game.actions:
            raise g.GameError("o jogo precisa de ao menos uma ação")
        self.link, self.game = link, game
        self.max_steps = max_steps or game.max_steps
        self.observation_space = gym.spaces.Box(0, 255, game.obs_shape, dtype=np.uint8)
        self._persona_ids = [p.id for p in game.personas]
        _, height, width = game.obs_shape
        self._planes = np.zeros((len(self._persona_ids), height, width), np.uint8)
        self.action_space = gym.spaces.Discrete(len(game.actions))
        self.signals = SignalReader(game.signals)
        self.engine = RewardEngine(game)
        self.live: LiveRewards | None = None
        self.start_pool = list(game.start_states)
        self.pool_fn: Callable[[], list[str]] | None = None
        self.on_finish: Callable[[GameEnv], None] | None = None
        self.on_step: Callable[[GameEnv, dict[str, Any]], None] | None = None
        self.start_state = ""
        self._stack = FrameStack(game.perception)
        self._steps = 0
        self.on_frame: Callable[[Frame], None] | None = None
        self.last_frame: Frame | None = None
        self.last_values: dict[str, float] = {}
        self._start_name = ""

    def watch_definition(self, path: Path) -> LiveRewards:
        def apply(definition: g.GameDefinition) -> None:
            self.signals = SignalReader(definition.signals)
            self.game.signals = definition.signals
            self.engine.set_rewards(definition.rewards)
            self.engine.set_ending(definition.progress, definition.end)
            self.game.rewards = definition.rewards
            self.game.campaign = definition.campaign
            self.game.personas = definition.personas

        self.live = LiveRewards(path, apply)
        return self.live

    @property
    def steps(self) -> int:
        return self._steps

    def _wear(self, persona: g.Persona | None) -> None:
        """Plano aceso só no da personalidade da tentativa (id que não existia ao abrir o ambiente não acende nenhum);
        os pesos dela valem já nesta tentativa."""
        self._planes[:] = 0
        self.engine.set_persona(dict(persona.weights) if persona else {})
        if persona is not None and persona.id in self._persona_ids:
            self._planes[self._persona_ids.index(persona.id)] = 255

    def _with_persona(self, frames: np.ndarray) -> np.ndarray:
        return np.concatenate((frames, self._planes)) if len(self._planes) else frames

    def _observe(self, frame: Frame) -> np.ndarray:
        return preprocess(frame.pixels, self.game.viewport, self.game.perception)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        pool = (self.pool_fn() if self.pool_fn else None) or self.start_pool
        name = pool[int(self.np_random.integers(len(pool)))]
        return self.begin(name, self.link.load_state(str(self.game.state_path(name))))

    def _level_scope(self, name: str) -> str:
        if not self.game.campaign.levels:
            return ""
        from snes_gym import campaign

        level = campaign.level_index(self.game, name)
        return "" if level is None else str(level)

    def begin(self, name: str, frame: Frame) -> tuple[np.ndarray, dict[str, Any]]:
        """Episódio novo a partir do quadro atual: depois de carregar a largada ou de entrar na fase seguinte."""
        self.last_frame = frame
        self.last_values = self.signals.read(self.link)
        patient = bool(getattr(self.pool_fn, "patient", False))
        self.engine.reset(self.last_values, scope=self._level_scope(name), patient=patient)
        self._wear(getattr(self.pool_fn, "persona_now", None))
        self.start_state = name
        self._start_name = Path(name).stem
        self._steps = 0
        return self._with_persona(self._stack.reset(self._observe(frame))), {"start": self._start_name}

    def press(self, buttons: tuple[str, ...], steps: int, until: str = "", every: int = 0) -> bool:
        """Aperta botões fora do episódio (mapa, menu): não pontua nem conta passo. Com `until`, solta assim que a
        expressão vale e devolve se ela chegou a valer. Com `every`, toca os botões um passo a cada `every`."""
        held = {b: b in buttons for b in g.SNES_BUTTONS}
        released = dict.fromkeys(g.SNES_BUTTONS, False)
        stop = Expr(until) if until else None
        frame = self.last_frame
        reached = stop is None
        for i in range(steps):
            frame = self._advance(held if not every or i % every == 0 else released)
            if stop is not None and stop(self.signals.read(self.link)):
                reached = True
                break
        assert frame is not None
        self.last_frame = frame
        return reached

    def play(self, player: Callable[[np.ndarray], int], steps: int, until: str = "") -> bool:
        """Como `press`, mas a cada passo `player` escolhe a ação vendo a observação de sempre."""
        stop = Expr(until) if until else None
        assert self.last_frame is not None
        obs = self._with_persona(self._stack.push(self._observe(self.last_frame)))
        reached = stop is None
        for _ in range(steps):
            self.last_frame, values = self._act(int(player(obs)))
            obs = self._with_persona(self._stack.push(self._observe(self.last_frame)))
            if stop is not None and stop(values):
                reached = True
                break
        return reached

    def _act(self, action: int) -> tuple[Frame, dict[str, float]]:
        """Uma ação inteira e os sinais do quadro final. Sem quem precise ver cada quadro, vai num pedido só."""
        segments = self.game.inputs(action)
        run = getattr(self.link, "run", None)
        if self.on_frame is None and run is not None:
            frame, raw = run(segments, self.signals.fields)
            return frame, self.signals.derive(raw)
        for buttons, frames in segments:
            frame = self._advance(buttons, frames)
        return frame, self.signals.read(self.link)

    def _advance(self, buttons: dict[str, bool], frames: int | None = None) -> Frame:
        frames = frames or self.game.action_repeat
        if self.on_frame is None:
            return self.link.step(buttons, frames)
        frame: Frame | None = None
        for _ in range(frames):
            frame = self.link.step(buttons, 1)
            self.on_frame(frame)
        assert frame is not None
        return frame

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.live is not None:
            self.live.poll()
        held = self.game.buttons(int(action))
        frame, self.last_values = self._act(int(action))
        self.last_frame = frame
        pressed = {f"pressed_{b}": float(on) for b, on in held.items()}
        result = self.engine.step({**self.last_values, **pressed})
        self._steps += 1
        terminated = result.outcome in ("finished", "failed")
        truncated = not terminated and (result.outcome == "timeout" or self._steps >= self.max_steps)
        climb = self.game.campaign.checkpoint_climb
        up = self.engine.record_best(climb) if climb else 0.0
        info: dict[str, Any] = {
            "reward_terms": result.terms,
            "active": sorted(result.active),
            "flags": sorted(result.flags),
            # Com checkpoint_climb a distância soma a subida: poço vertical, onde x não anda, também é avanço.
            "progress": self.engine.best_progress + up,
            "up": up,
            "signals": self.last_values,
            "emu_frame": frame.emu_frame,
            "start": self._start_name,
        }
        if terminated or truncated:
            info["outcome"] = result.outcome or "truncated"
        if result.outcome == "finished" and self.on_finish is not None:
            self.on_finish(self)
        if self.on_step is not None:
            self.on_step(self, info)
        return (
            self._with_persona(self._stack.push(self._observe(frame))),
            result.total,
            terminated,
            truncated,
            info,
        )
