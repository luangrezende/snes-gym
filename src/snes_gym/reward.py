"""Recompensa auditável por termo, calculada dos sinais da RAM a cada passo.

Tipos de termo (peso x quantidade):
- progress: avanço novo além do melhor já alcançado (ir e voltar não paga);
- milestone: cada múltiplo de `every` do progresso cruzado pela primeira vez (checkpoint, volta);
- regress: quanto andou para trás;
- stall: por passo, depois de `steps` passos sem avanço novo;
- step: por passo, sempre ou enquanto `when` for verdadeiro (tempo, fora da pista); com `value`, paga o valor da
  expressão em vez de 1 (perto de inimigo pesa mais quanto mais perto);
- delta: variação de `value` desde o passo anterior, só ganho, só perda ou as duas (pontos, vidas); com `repeat`,
  pesa mais quando muda de novo onde já mudou (perder o parceiro sempre no mesmo inimigo);
- chain: golpe em sequência; cada subida de `value` (dano causado) até `steps` passos depois da anterior emenda a
  sequência e paga o tamanho dela menos 1 (2º golpe 1, 3º 2, ... até CHAIN_CAP), onde `when` valer; queda de `value`
  zera a sequência; com `growth`, cada golpe a mais multiplica o anterior (2º 1, 3º growth, 4º growth², ... até
  CHAIN_GROWTH_CAP);
- miss: uma vez por tentativa (`when`) que não teve acerto (`until`) em até `steps` passos; acerto atrasado
  (projétil, golpe que demora a sair) não conta como erro;
- visit: cada célula nova (lado `every`) das posições `at` visitada no episódio, em qualquer direção, onde `when`
  valer (caminho que desce ou volta, poço); com `shared`, só a célula que nenhum ambiente do treino viu ainda naquela
  fase (novidade do treino, não da tentativa), e só essa conta como movimento para o parado;
- end: uma vez, quando o episódio acaba com o `outcome` do termo; com `value`, paga o valor da expressão nesse
  passo (terminar com o parceiro, terminar cedo); com `repeat`, pesa mais quando acaba de novo onde já acabou
  (morrer sempre no mesmo inimigo). A memória do `repeat` atravessa episódios e recargas de peso.
Com `hold_when` verdadeiro o avanço é consumido sem pagar progress nem milestone (cortar caminho pela areia), salvo
nos termos com `ignore_hold`.
"""

from __future__ import annotations

import json
import math
import threading
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from snes_gym.expr import Expr
from snes_gym.game import EndRule, GameDefinition, Progress, RewardTerm, write_json_atomic

SAVE_EVERY = 25
CHAIN_CAP = 8
CHAIN_GROWTH_CAP = 32


class SharedCells:
    """Células de `visit` com `shared` já vistas por qualquer ambiente do processo, por termo e escopo (a fase). Com
    `load`, ficam num arquivo e valem depois do reinício do treino; sem isso, o reinício pagaria de novo tudo que já
    foi visto."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seen: dict[str, set[tuple[int, ...]]] = {}
        self._path: Path | None = None
        self._unsaved = 0

    def load(self, path: Path, write: bool = True) -> None:
        """Só um processo grava (o treino); a live lê para não mostrar como novidade o que o treino já viu."""
        with self._lock:
            self._path = path if write else None
            if path.is_file():
                raw = json.loads(path.read_text(encoding="utf-8")).get("cells", {})
                for key, cells in raw.items():
                    self._seen.setdefault(key, set()).update(tuple(c) for c in cells)

    def claim(self, key: str, cell: tuple[int, ...]) -> bool:
        """True só para o primeiro ambiente que chega na célula."""
        with self._lock:
            seen = self._seen.setdefault(key, set())
            if cell in seen:
                return False
            seen.add(cell)
            self._unsaved += 1
            if self._unsaved >= SAVE_EVERY:
                self._write()
            return True

    def save(self) -> None:
        with self._lock:
            self._write()

    def _write(self) -> None:
        self._unsaved = 0
        if self._path is not None:
            cells = {key: sorted(list(c) for c in seen) for key, seen in self._seen.items()}
            write_json_atomic(self._path, {"cells": cells})


SHARED_CELLS = SharedCells()


def novelty_path(game: GameDefinition) -> Path:
    return game.states_dir / "novelty.json"


@dataclass(slots=True)
class StepResult:
    terms: dict[str, float]
    active: set[str]
    flags: set[str]
    outcome: str | None = None

    @property
    def total(self) -> float:
        return float(sum(self.terms.values()))


@dataclass(slots=True)
class _Compiled:
    term: RewardTerm
    when: Expr | None
    value: Expr | None
    at: tuple[Expr, ...] = ()
    until: Expr | None = None


def _compile(terms: list[RewardTerm]) -> list[_Compiled]:
    return [
        _Compiled(
            t,
            Expr(t.when) if t.when else None,
            Expr(t.value) if t.value else None,
            tuple(Expr(a) for a in (t.repeat.at if t.repeat else t.at)),
            Expr(t.until) if t.until else None,
        )
        for t in terms
        if t.enabled
    ]


@dataclass(slots=True)
class _ProgressState:
    origin: float = 0.0
    last: float = 0.0
    odometer: float = 0.0
    best: float = 0.0
    since_best: int = 0


@dataclass(slots=True)
class _Record:
    last: float
    odometer: float = 0.0
    best: float = 0.0


class RewardEngine:
    def __init__(self, game: GameDefinition, shared: SharedCells | None = None) -> None:
        self._shared = shared or SHARED_CELLS
        self._scope = ""
        self._patient = False
        self._persona: dict[str, float] = {}
        self._progress_cfg = game.progress
        self._progress = Expr(game.progress.value) if game.progress.value else None
        self._hold = Expr(game.progress.hold_when) if game.progress.hold_when else None
        self._end = [(Expr(r.when), r) for r in game.end]
        self._terms = _compile(game.rewards)
        self._p = _ProgressState()
        self._previous: dict[str, float] = {}
        self._records: dict[str, _Record] = {}
        self._start: dict[str, float] = {}
        self._prev: dict[str, float] = {}
        self._repeats: dict[str, deque[tuple[float, ...]]] = {}
        self._visited: dict[str, set[tuple[int, ...]]] = {}
        self._tries: dict[str, deque[int]] = {}
        self._chains: dict[str, tuple[int, int]] = {}
        self._pending: tuple[Expr | None, Expr | None, list[tuple[Expr, EndRule]]] | None = None
        self.steps = 0

    def set_persona(self, weights: Mapping[str, float]) -> None:
        """Multiplicador por recompensa da personalidade que joga a tentativa; vazio, todas valem o peso do jogo."""
        self._persona = dict(weights)

    def set_rewards(self, terms: list[RewardTerm]) -> None:
        """Troca pesos e termos no meio do episódio; o progresso acumulado e o estado dos deltas continuam."""
        self._terms = _compile(terms)

    def set_ending(self, progress: Progress, end: list[EndRule]) -> None:
        """Vale a partir do próximo reset: mudar a régua do progresso no meio do episódio pagaria um salto falso."""
        self._progress_cfg = progress
        self._pending = (
            Expr(progress.value) if progress.value else None,
            Expr(progress.hold_when) if progress.hold_when else None,
            [(Expr(r.when), r) for r in end],
        )

    @property
    def has_progress(self) -> bool:
        return self._progress is not None

    @property
    def best_progress(self) -> float:
        """Avanço válido máximo desde o reset, na unidade do progresso do jogo."""
        return self._p.best

    def record_best(self, tid: str) -> float:
        """Quanto o termo `record` `tid` já subiu acima da largada neste episódio."""
        rec = self._records.get(tid)
        return rec.best if rec else 0.0

    def progress_of(self, values: Mapping[str, float]) -> float | None:
        return self._progress(self._env(values)) if self._progress else None

    def reset(self, values: Mapping[str, float], scope: str = "", patient: bool = False) -> None:
        """`patient`: a tentativa não acaba por `stuck_steps`; o resto das regras vale igual."""
        self._scope, self._patient = scope, patient
        if self._pending is not None:
            self._progress, self._hold, self._end = self._pending
            self._pending = None
        self._start = {f"{k}_start": v for k, v in values.items()}
        self._prev = {f"{k}_prev": v for k, v in values.items()}
        start = self._progress(self._env(values)) if self._progress else 0.0
        self._p = _ProgressState(origin=start, last=start)
        self._previous = {}
        self._records = {}
        self._tries = {}
        self._chains = {}
        self.steps = 0
        # Regra de fim que já vale na largada (o "fim de fase" da fase anterior ao entrar na seguinte pelo mapa) só
        # conta depois de ficar falsa uma vez.
        first = self._env(values)
        self._armed = [not e(first) for e, _ in self._end]
        self._visited = {c.term.id: {self._cell(c, first)} for c in self._terms if c.term.kind == "visit"}

    def _env(self, values: Mapping[str, float]) -> dict[str, float]:
        return {**values, **self._start, **self._prev, "progress": self._p.best, "steps": float(self.steps)}

    def step(self, values: Mapping[str, float]) -> StepResult:
        self.steps += 1
        env = self._env(values)
        flags: set[str] = set()
        active: set[str] = set()
        p = self._p
        delta = gained = 0.0
        before = p.origin + p.best
        held = False
        if self._progress is not None:
            now = self._progress(env)
            delta = now - p.last
            p.last = now
            if abs(delta) > self._progress_cfg.max_jump:
                flags.add("discontinuity")
                delta = 0.0
            p.odometer += delta
            if p.odometer > p.best:
                gained = p.odometer - p.best
                p.best = p.odometer
                p.since_best = 0
                held = bool(self._hold and self._hold(env))
                if held:
                    flags.add("progress_held")
            else:
                p.since_best += 1
            env["progress"] = p.best
        after = p.origin + p.best
        records = {
            c.term.id: self._record(c.term.id, c.value(env))
            for c in self._terms
            if c.term.kind == "record" and c.value is not None
        }
        visits = {c.term.id: self._visit(c, env) for c in self._terms if c.term.kind == "visit"}
        # Só célula que o treino nunca viu conta como avanço: a já conhecida, revisitada a cada tentativa, deixava
        # nadar em volta do perigo sem nunca chegar ao corte por parado.
        novel = any(visits[c.term.id] for c in self._terms if c.term.kind == "visit" and c.term.shared)
        if any(gain > 0 for gain in records.values()) or novel:
            p.since_best = 0

        outcome = None
        for i, (e, r) in enumerate(self._end):
            holds = e(env)
            if not self._armed[i]:
                self._armed[i] = not holds
            elif holds and outcome is None:
                outcome = r.outcome
        if (
            outcome is None
            and not self._patient
            and self._progress_cfg.stuck_steps
            and p.since_best >= self._progress_cfg.stuck_steps
        ):
            outcome = "timeout"

        terms: dict[str, float] = {}
        for c in self._terms:
            t = c.term
            amount = 0.0
            if t.kind == "progress":
                amount = 0.0 if held and not t.ignore_hold else gained
            elif t.kind == "milestone":
                crossed = max(0, math.floor(after / t.every)) - max(0, math.floor(before / t.every))
                amount = 0.0 if held and not t.ignore_hold else float(crossed)
            elif t.kind == "regress":
                amount = -delta if delta < 0 else 0.0
            elif t.kind == "stall":
                amount = 1.0 if p.since_best >= t.steps else 0.0
            elif t.kind == "step":
                gate = c.when is None or c.when(env)
                amount = (float(c.value(env)) if c.value is not None else 1.0) if gate else 0.0
            elif t.kind == "delta":
                assert c.value is not None
                current = c.value(env)
                change = current - self._previous.get(t.id, current)
                self._previous[t.id] = current
                if t.clip == "gain":
                    change = max(change, 0.0)
                elif t.clip == "loss":
                    change = min(change, 0.0)
                amount = change if c.when is None or c.when(env) else 0.0
                if t.repeat and amount:
                    amount *= self._repeat_factor(c, env)
            elif t.kind == "record":
                gain = records.get(t.id, 0.0)
                amount = gain if c.when is None or c.when(env) else 0.0
            elif t.kind == "visit":
                amount = visits.get(t.id, 0.0)
            elif t.kind == "miss":
                amount = self._miss(c, env)
            elif t.kind == "chain":
                amount = self._chain(c, env)
            elif t.kind == "end" and outcome == t.outcome:
                amount = c.value(env) if c.value is not None else 1.0
                if t.repeat:
                    amount *= self._repeat_factor(c, env)
            if amount:
                terms[t.id] = t.weight * amount * self._persona.get(t.id, 1.0)
                if t.kind in ("step", "stall", "regress", "miss"):
                    active.add(t.id)
        self._prev = {f"{k}_prev": v for k, v in values.items()}
        return StepResult(terms, active, flags, outcome)

    def _chain(self, c: _Compiled, env: Mapping[str, float]) -> float:
        assert c.value is not None
        current = c.value(env)
        before = self._previous.get(c.term.id, current)
        self._previous[c.term.id] = current
        length, last = self._chains.get(c.term.id, (0, 0))
        if current < before:
            self._chains[c.term.id] = (0, 0)
            return 0.0
        if current == before or (c.when is not None and not c.when(env)):
            return 0.0
        length = length + 1 if length and self.steps - last <= c.term.steps else 1
        self._chains[c.term.id] = (length, self.steps)
        if c.term.growth:
            return float(min(c.term.growth ** (length - 2), CHAIN_GROWTH_CAP)) if length > 1 else 0.0
        return float(min(length - 1, CHAIN_CAP))

    def _miss(self, c: _Compiled, env: Mapping[str, float]) -> float:
        tries = self._tries.setdefault(c.term.id, deque())
        assert c.until is not None and c.when is not None
        if c.until(env):
            tries.clear()
        if c.when(env):
            tries.append(self.steps)
        missed = 0
        while tries and self.steps - tries[0] >= c.term.steps:
            tries.popleft()
            missed += 1
        return float(missed)

    def _cell(self, c: _Compiled, env: Mapping[str, float]) -> tuple[int, ...]:
        return tuple(math.floor(e(env) / c.term.every) for e in c.at)

    def _visit(self, c: _Compiled, env: Mapping[str, float]) -> float:
        seen = self._visited.setdefault(c.term.id, set())
        cell = self._cell(c, env)
        if cell in seen:
            return 0.0
        seen.add(cell)
        if c.when is not None and not c.when(env):
            return 0.0
        if c.term.shared and not self._shared.claim(f"{c.term.id}:{self._scope}", cell):
            return 0.0
        return 1.0

    def _repeat_factor(self, c: _Compiled, env: Mapping[str, float]) -> float:
        rep = c.term.repeat
        assert rep is not None
        here = tuple(e(env) for e in c.at)
        past = self._repeats.get(c.term.id)
        if past is None or past.maxlen != rep.window:
            past = self._repeats[c.term.id] = deque(past or (), maxlen=rep.window)
        near = sum(
            1
            for where in past
            if len(where) == len(here)
            and all(abs(a - b) <= rep.radius for a, b in zip(where, here, strict=True))
        )
        past.append(here)
        return 1.0 + min(rep.max, rep.add * near)

    def _record(self, tid: str, current: float) -> float:
        """Quanto o valor passou do máximo do episódio, somando só os passos contínuos: salto acima do max_jump do
        progresso (morte, troca de sala) não conta, e voltar a um ponto já alcançado não paga de novo."""
        r = self._records.get(tid)
        if r is None:
            self._records[tid] = _Record(last=current)
            return 0.0
        delta = current - r.last
        r.last = current
        jump = self._progress_cfg.max_jump
        if jump and abs(delta) > jump:
            delta = 0.0
        r.odometer += delta
        if r.odometer <= r.best:
            return 0.0
        gain = r.odometer - r.best
        r.best = r.odometer
        return gain
