"""Definição de um jogo de SNES: ROM, ações (botões reais), visão da rede, sinais da RAM, recompensas e fim de episódio.

Fica em `<dados>/games/<id>/game.json`, editado pelo app; o treino relê as recompensas enquanto roda. Os sinais da RAM
servem só para recompensar e avaliar: a rede recebe apenas os pixels da viewport.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from snes_gym.expr import Expr, ExpressionError
from snes_gym.paths import game_dir

FORMAT = 1
SNES_BUTTONS: tuple[str, ...] = (
    "Up",
    "Down",
    "Left",
    "Right",
    "B",
    "A",
    "Y",
    "X",
    "L",
    "R",
    "Select",
    "Start",
)
MEMORY_KINDS = ("u8", "s8", "u16le", "s16le", "u32le", "u16", "s16", "u32", "s32")
TERM_KINDS = (
    "progress",
    "milestone",
    "regress",
    "stall",
    "step",
    "delta",
    "record",
    "visit",
    "miss",
    "chain",
    "end",
)
OUTCOMES = ("finished", "failed")
MAX_HOLD_FRAMES = 16
PRESSED_NAMES = {f"pressed_{b}" for b in SNES_BUTTONS}
BUILTIN_NAMES = {"progress", "steps"} | PRESSED_NAMES
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class GameError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Rect:
    """Região normalizada (0..1) do frame, independente da resolução do core."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if not (0.0 <= self.x0 < self.x1 <= 1.0 and 0.0 <= self.y0 < self.y1 <= 1.0):
            raise GameError(f"viewport inválida: {self.as_list()}")

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        return (
            round(self.x0 * width),
            round(self.y0 * height),
            round(self.x1 * width),
            round(self.y1 * height),
        )

    def as_list(self) -> list[float]:
        return [self.x0, self.y0, self.x1, self.y1]


@dataclass(frozen=True, slots=True)
class Perception:
    width: int = 96
    height: int = 72
    grayscale: bool = True
    stack: int = 4

    def __post_init__(self) -> None:
        if not (16 <= self.width <= 256 and 16 <= self.height <= 224):
            raise GameError("resolução da rede entre 16 e 256 x 16 e 224")
        if not 1 <= self.stack <= 8:
            raise GameError("quadros empilhados entre 1 e 8")

    @property
    def shape(self) -> tuple[int, int, int]:
        """CHW que a policy recebe: canais = quadros x cor."""
        return (self.stack * (1 if self.grayscale else 3), self.height, self.width)


@dataclass(frozen=True, slots=True)
class Hold:
    buttons: tuple[str, ...]
    frames: int


@dataclass(frozen=True, slots=True)
class Action:
    name: str
    buttons: tuple[str, ...]
    sequence: tuple[Hold, ...] = ()


@dataclass(frozen=True, slots=True)
class Signal:
    """Valor lido da RAM (address) ou calculado de outros sinais (expr)."""

    name: str
    address: int | None = None
    kind: str = "u8"
    domain: str = "WRAM"
    expr: str = ""


@dataclass(frozen=True, slots=True)
class Progress:
    """Quanto o jogador avançou. Só o avanço além do melhor já alcançado rende; saltos maiores que max_jump são
    descartados (passar a linha de ré, teleporte)."""

    value: str = ""
    label: str = "progresso"
    max_jump: float = 1e9
    hold_when: str = ""
    stuck_steps: int = 0


@dataclass(frozen=True, slots=True)
class Repeat:
    """Termo de fim que fica mais caro quando o episódio acaba de novo perto (em todos os `at`, até `radius`) de onde
    acabou antes: cada repetição nas últimas `window` soma `add` x peso, até `max` x peso a mais."""

    at: tuple[str, ...]
    radius: float = 48.0
    add: float = 0.5
    max: float = 1.0
    window: int = 100


@dataclass(frozen=True, slots=True)
class RewardTerm:
    id: str
    label: str
    kind: str
    weight: float
    enabled: bool = True
    when: str = ""
    value: str = ""
    every: float = 1.0
    clip: str = "both"
    steps: int = 60
    outcome: str = "finished"
    ignore_hold: bool = False
    repeat: Repeat | None = None
    at: tuple[str, ...] = ()
    shared: bool = False
    until: str = ""
    growth: float = 0.0


@dataclass(frozen=True, slots=True)
class EndRule:
    when: str
    outcome: str = "finished"


@dataclass(frozen=True, slots=True)
class Evaluation:
    episodes: int = 3
    max_steps: int = 3000
    penalty_term: str = ""
    penalty_seconds_per_percent: float = 0.0


@dataclass(frozen=True, slots=True)
class Live:
    """`intro` são as telas do próprio jogo (logos, menu, seleção) que a live atravessa ao abrir na primeira fase sem
    retomada, a partir de `intro_state`, gravado logo depois de ligar o console. `game_over_back`: quando o `on_loss`
    não acha o continue do jogo (game over), a live volta tantas fases em vez de repetir a mesma. `game_over`, no lugar
    dele, são as telas do próprio jogo do game over até a primeira luta de uma partida nova, sem carregar savestate: a
    live sofre a derrota inteira e a fase sai do adversário na tela (`when` das fases)."""

    min_progress: float = 0.0
    from_start: bool = False
    on_loss: tuple[Press, ...] = ()
    intro: tuple[Press, ...] = ()
    intro_state: str = ""
    game_over_back: int = 0
    game_over: tuple[Press, ...] = ()


MOVE_KINDS = ("special", "finisher")


@dataclass(frozen=True, slots=True)
class Move:
    """Golpe que a live registra quando `when` (sinais da RAM, também `_prev`) passa a valer: só para mostrar, nunca
    recompensa. A finalização (`finisher`) acerta no próprio passo, porque o `when` dela já descreve o golpe que
    derrubou: o adversário no fim da barra não perde mais vida."""

    name: str
    when: str
    kind: str = "special"


@dataclass(frozen=True, slots=True)
class Combo:
    """Golpes que tiram vida (`dealt` sobe) com no máximo `gap` passos entre um e outro formam um combo; combo com
    `min_hits` golpes ou mais é registrado pela live; `taken` (dano sofrido) subir encerra o combo. Medido só pelo dano,
    não pelo contador do jogo."""

    dealt: str
    gap: int = 5
    min_hits: int = 2
    taken: str = ""


@dataclass(frozen=True, slots=True)
class Press:
    """Botões segurados por `steps` passos; com `until` (expressão dos sinais da RAM) solta assim que ela vale. Com
    `play`, quem aperta é a rede, passo a passo (a live a deixa jogar a fase bônus); sem jogador, não aperta nada. Com
    `every`, os botões são tocados um passo a cada `every` (menu que só lê o botão quando ele desce)."""

    buttons: tuple[str, ...]
    steps: int
    until: str = ""
    play: bool = False
    every: int = 0


@dataclass(frozen=True, slots=True)
class Level:
    """`enter`, quando houver, substitui o `between` da campanha para entrar nesta fase pelo mapa. `when` (sinais da
    RAM) reconhece a fase na tela, para jogo que sorteia a ordem (adversários de luta)."""

    name: str
    states: tuple[str, ...]
    enter: tuple[Press, ...] = ()
    when: str = ""


@dataclass(frozen=True, slots=True)
class Campaign:
    """Fases em ordem. A primeira largada de cada fase é o começo dela; as outras só servem ao treino. `between` é o
    que se aperta depois de terminar uma fase para entrar na seguinte pelo próprio jogo (mapa, menu); `enter_check` é o
    que se aperta depois disso para conferir que entrou numa fase: se o progresso não andar, a largada não é gravada.
    `checkpoint_every` > 0 grava uma largada nova a cada tanto de progresso na fase que o Rival ainda não passa;
    `checkpoint_climb` (id de uma recompensa `record`, a altura) com `checkpoint_climb_every` grava também a cada tanto
    de subida, para o poço vertical onde o progresso não anda. `focus_share` é a fração das tentativas da fase em treino
    que larga das `focus_count` largadas mais adiantadas dela (o trecho onde ela trava).
    `start_share` é a fração das tentativas da fase em treino que larga do começo dela, que é por onde a live e o
    Rival jogam; 0 sorteia o começo como qualquer outra largada. `ahead_share` é a fração que treina as fases depois
    da fronteira que já têm largada gravada; `review_share`, a que revisa as fases antes dela. Quando um emulador
    ganha uma das recompensas de `event_terms` (um achado raro, como pegar o parceiro), o estado de `event_lead`
    passos antes vira largada da fase e `event_share` das tentativas dela larga desses achados. Onde as mortes do treino
    se juntam num trecho da fase, `death_share` das tentativas larga das largadas logo antes dele: morte concentrada
    pede prática ali, não pena maior, que ensina a se esconder; `death_gap` é a distância mínima (progresso mais subida)
    entre essas largadas e o trecho, para ela chegar nele com o impulso do próprio jogo. `archive_term` (id de uma
    recompensa `visit`) liga o arquivo de células (`archive.py`): até `archive_variants` estados por célula e o papel
    `archive`, que larga das menos praticadas a até `archive_back` da mais adiantada. `roles` dá um papel fixo a cada emulador do treino,
    em ciclo: `start` (começo da fase), `hotspot` (logo antes de onde mais morre), `found` (achados), `furthest`
    (largadas mais adiantadas), `archive` (arquivo de células), `explore` (as mesmas largadas de `furthest`, sem o corte de `progress.stuck_steps`:
    fica procurando caminho ali até morrer ou acabar o tempo), `level:<fase>` (só aquela fase, onde quer que esteja a
    fronteira), `review` (fases vencidas), `ahead` (fases depois da
    fronteira) ou `mix` (o sorteio com as frações acima); papel sem largada usa `mix`. A rede é uma só: o papel muda onde pratica, não o objetivo. `advance` "rival" só avança a fronteira quando o Rival passa da fase;
    "reached" avança assim que alguém (treino ou live) termina a fase e grava a largada da seguinte. Com `follow_live`,
    o treino pratica a fase em que a live está (a da última retomada gravada) em vez da fronteira. `measured_since`
    (data ISO local no game.json, segundos aqui) descarta, na escolha da melhor versão e no tamanho estimado de fase
    ainda não terminada, as tentativas anteriores a ela: medidas com uma régua que se provou errada.
    `review_weights` (nome da fase → peso ≥ 0) divide a revisão entre as fases vencidas: quem ela mais perde pratica
    mais (`tools/eval_opponents.py --review-weights` escreve a partir da avaliação); fase sem peso fica com 1.
    `target` (nome de fase) fixa a fase em treino, acima de `follow_live` e da fronteira: o treino não depende da
    live para saber onde praticar."""

    levels: tuple[Level, ...] = ()
    between: tuple[Press, ...] = ()
    checkpoint_every: float = 0.0
    enter_check: tuple[Press, ...] = ()
    start_share: float = 0.0
    ahead_share: float = 0.0
    advance: str = "rival"
    measured_since: float = 0.0
    checkpoint_climb: str = ""
    checkpoint_climb_every: float = 0.0
    focus_share: float = 0.0
    focus_count: int = 2
    review_share: float = 0.25
    event_terms: tuple[str, ...] = ()
    event_share: float = 0.0
    event_lead: int = 45
    death_share: float = 0.2
    roles: tuple[str, ...] = ()
    death_gap: float = 0.0
    archive_term: str = ""
    archive_variants: int = 3
    archive_back: float = 800.0
    follow_live: bool = False
    review_weights: tuple[tuple[str, float], ...] = ()
    target: str = ""

    def level_of(self, state: str) -> int | None:
        return next((i for i, lv in enumerate(self.levels) if state in lv.states), None)


@dataclass(frozen=True, slots=True)
class Persona:
    """Personalidade de emuladores do treino: onde larga (`role`, um papel de `campaign.roles`) e quanto vale cada
    recompensa para ela (`weights`: multiplicador por id de recompensa; o que falta vale 1). A rede recebe um plano
    por personalidade junto com os quadros e sabe qual está jogando; sem personalidade (live, avaliação, Rival) os
    planos ficam zerados e ela joga do jeito comum. Personalidade nova entra no fim da lista: o plano dela nasce
    zerado na rede retomada. `color` (#rrggbb) só marca o emulador na tela."""

    id: str
    label: str
    role: str = "mix"
    weights: tuple[tuple[str, float], ...] = ()
    color: str = ""

    def multiplier(self, term: str) -> float:
        return dict(self.weights).get(term, 1.0)


@dataclass(frozen=True, slots=True)
class Versus:
    state: str
    player: int = 2
    viewport: Rect = field(default_factory=lambda: Rect(0.0, 0.5, 1.0, 1.0))
    right_port: bool = True


@dataclass(slots=True)
class GameDefinition:
    id: str
    name: str
    rom: str = ""
    rom_sha1: str = ""
    notes: str = ""
    speed_percent: int = 800
    action_repeat: int = 4
    max_steps: int = 3000
    viewport: Rect = field(default_factory=lambda: Rect(0.0, 0.0, 1.0, 1.0))
    perception: Perception = field(default_factory=Perception)
    actions: list[Action] = field(default_factory=list)
    signals: list[Signal] = field(default_factory=list)
    progress: Progress = field(default_factory=Progress)
    rewards: list[RewardTerm] = field(default_factory=list)
    end: list[EndRule] = field(default_factory=list)
    start_states: list[str] = field(default_factory=list)
    evaluation: Evaluation = field(default_factory=Evaluation)
    versus: Versus | None = None
    live: Live = field(default_factory=Live)
    campaign: Campaign = field(default_factory=Campaign)
    personas: tuple[Persona, ...] = ()
    moves: tuple[Move, ...] = ()
    combo: Combo | None = None
    path: Path | None = None

    @property
    def folder(self) -> Path:
        return self.path.parent if self.path else game_dir(self.id)

    @property
    def states_dir(self) -> Path:
        return self.folder / "states"

    def state_path(self, name: str) -> Path:
        return self.states_dir / name

    @property
    def obs_shape(self) -> tuple[int, int, int]:
        """CHW que a policy recebe: os quadros da percepção e um plano por personalidade."""
        channels, height, width = self.perception.shape
        return (channels + len(self.personas), height, width)

    def persona(self, pid: str) -> Persona | None:
        return next((p for p in self.personas if p.id == pid), None)

    def buttons(self, index: int) -> dict[str, bool]:
        if not 0 <= index < len(self.actions):
            raise IndexError(f"ação {index} fora do espaço (0..{len(self.actions) - 1})")
        pressed = set(self.actions[index].buttons)
        return {b: b in pressed for b in SNES_BUTTONS}

    def inputs(self, index: int) -> list[tuple[dict[str, bool], int]]:
        """O que o controle segura em cada trecho da ação e por quantos quadros."""
        action = self.actions[index] if 0 <= index < len(self.actions) else None
        if action is None or not action.sequence:
            return [(self.buttons(index), self.action_repeat)]
        return [({b: b in hold.buttons for b in SNES_BUTTONS}, hold.frames) for hold in action.sequence]

    def signal_names(self) -> set[str]:
        return expression_names(self.signals)

    def check(self) -> list[str]:
        """Problemas que impedem treinar; lista vazia = pronto."""
        problems: list[str] = []
        if not self.rom or not Path(self.rom).is_file():
            problems.append("ROM não encontrada")
        elif self.rom_sha1 and sha1_of(Path(self.rom)) != self.rom_sha1.lower():
            problems.append("a ROM não é a mesma em que os endereços foram verificados (SHA-1 diferente)")
        if not self.actions:
            problems.append("nenhuma ação definida")
        if not any(t.enabled for t in self.rewards):
            problems.append("nenhuma recompensa ligada")
        if not self.start_states:
            problems.append("nenhuma largada (savestate) definida")
        for name in dict.fromkeys(self.start_states):
            if not self.state_path(name).is_file():
                problems.append(f"largada ausente: {name}")
        if self.campaign.levels and not self.state_path(self.campaign.levels[0].states[0]).is_file():
            problems.append(f"largada ausente: {self.campaign.levels[0].states[0]}")
        return problems


def sha1_of(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rect(raw: Any, what: str) -> Rect:
    if not isinstance(raw, list) or len(raw) != 4:
        raise GameError(f"{what}: esperava [x0, y0, x1, y1]")
    return Rect(*(float(v) for v in raw))


def _address(raw: Any) -> int:
    if isinstance(raw, int):
        return raw
    text = str(raw).strip().lower()
    return int(text, 16) if text.startswith("0x") else int(text)


def expression_names(signals: list[Signal]) -> set[str]:
    """Sinais, nomes do motor, o valor de cada sinal na largada (`lives_start`) e no passo anterior (`lives_prev`),
    para regras relativas."""
    names = {s.name for s in signals}
    return names | {f"{n}_start" for n in names} | {f"{n}_prev" for n in names} | BUILTIN_NAMES


def _expr(source: str, known: set[str], where: str) -> None:
    try:
        Expr(source).check_names(known)
    except ExpressionError as exc:
        raise GameError(f"{where}: {exc}") from exc


def parse_signals(raw: list[dict[str, Any]]) -> list[Signal]:
    signals: list[Signal] = []
    known = set(BUILTIN_NAMES)
    for item in raw:
        name = str(item.get("name", ""))
        if not _NAME.match(name) or name in known:
            raise GameError(f"sinal com nome inválido ou repetido: '{name}'")
        if item.get("expr"):
            _expr(str(item["expr"]), known, f"sinal {name}")
            signals.append(Signal(name, expr=str(item["expr"])))
        else:
            kind = str(item.get("kind", "u8"))
            if kind not in MEMORY_KINDS:
                raise GameError(f"sinal {name}: tipo {kind} (use {', '.join(MEMORY_KINDS)})")
            signals.append(Signal(name, _address(item["address"]), kind, str(item.get("domain", "WRAM"))))
        known.add(name)
    return signals


def parse_rewards(raw: list[dict[str, Any]], signals: list[Signal], has_progress: bool) -> list[RewardTerm]:
    known = expression_names(signals)
    terms: list[RewardTerm] = []
    seen: set[str] = set()
    for item in raw:
        tid = str(item.get("id", ""))
        if not _NAME.match(tid) or tid in seen:
            raise GameError(f"recompensa com id inválido ou repetido: '{tid}'")
        seen.add(tid)
        term = RewardTerm(
            id=tid,
            label=str(item.get("label") or tid),
            kind=str(item.get("kind", "")),
            weight=float(item.get("weight", 0.0)),
            enabled=bool(item.get("enabled", True)),
            when=str(item.get("when", "")),
            value=str(item.get("value", "")),
            every=float(item.get("every", 1.0)),
            clip=str(item.get("clip", "both")),
            steps=int(item.get("steps", 60)),
            outcome=str(item.get("outcome", "finished")),
            ignore_hold=bool(item.get("ignore_hold", False)),
            repeat=_repeat(item.get("repeat"), tid),
            at=tuple(str(a) for a in item.get("at", [])),
            shared=bool(item.get("shared", False)),
            until=str(item.get("until", "")),
            growth=float(item.get("growth", 0.0)),
        )
        if term.kind not in TERM_KINDS:
            raise GameError(f"recompensa {tid}: tipo '{term.kind}' (use {', '.join(TERM_KINDS)})")
        if term.kind in ("progress", "milestone", "regress", "stall") and not has_progress:
            raise GameError(f"recompensa {tid}: '{term.kind}' precisa do progresso definido")
        if term.kind == "milestone" and term.every <= 0:
            raise GameError(f"recompensa {tid}: 'every' precisa ser positivo")
        if term.kind == "delta":
            if not term.value:
                raise GameError(f"recompensa {tid}: 'delta' precisa de value")
            if term.clip not in ("both", "gain", "loss"):
                raise GameError(f"recompensa {tid}: clip é both, gain ou loss")
        if term.kind == "record" and not term.value:
            raise GameError(f"recompensa {tid}: 'record' precisa de value")
        if term.kind == "end" and term.outcome not in (*OUTCOMES, "timeout"):
            raise GameError(f"recompensa {tid}: outcome é finished, failed ou timeout")
        if term.kind == "visit":
            if not term.at:
                raise GameError(f"recompensa {tid}: 'visit' precisa de 'at' (ex.: [\"x\", \"y\"])")
            if term.every < 1:
                raise GameError(f"recompensa {tid}: 'visit' precisa de 'every' (tamanho da célula) >= 1")
        if term.kind == "chain":
            if not term.value:
                raise GameError(f"recompensa {tid}: 'chain' precisa de value (o dano causado)")
            if not 1 <= term.steps <= 60:
                raise GameError(
                    f"recompensa {tid}: 'chain' precisa de 'steps' (intervalo entre golpes) entre 1 e 60"
                )
        if term.growth and (term.kind != "chain" or not 1 < term.growth <= 4):
            raise GameError(f"recompensa {tid}: 'growth' só vale em chain, maior que 1 e até 4")
        if term.kind == "miss":
            if not term.when or not term.until:
                raise GameError(f"recompensa {tid}: 'miss' precisa de when (a tentativa) e until (o acerto)")
            if term.steps < 1:
                raise GameError(f"recompensa {tid}: 'miss' precisa de 'steps' (janela) >= 1")
        elif term.until:
            raise GameError(f"recompensa {tid}: 'until' só vale em termo de tentativa sem acerto (miss)")
        if term.shared and term.kind != "visit":
            raise GameError(f"recompensa {tid}: 'shared' só vale em termo de visita (visit)")
        if term.repeat and term.kind not in ("end", "delta"):
            raise GameError(
                f"recompensa {tid}: 'repeat' só vale em termo de fim (end) ou de variação (delta)"
            )
        for source in (term.when, term.value, term.until, *term.at, *(term.repeat.at if term.repeat else ())):
            if source:
                _expr(source, known, f"recompensa {tid}")
        terms.append(term)
    return terms


def _sequence(item: dict[str, Any], name: str) -> tuple[Hold, ...]:
    if "sequence" not in item:
        return ()
    raw = list(item.get("sequence") or [])
    if not raw:
        raise GameError(f"ação '{name}': sequência vazia")
    holds = []
    for part in raw:
        buttons = tuple(str(b) for b in part.get("buttons", []))
        unknown = [b for b in buttons if b not in SNES_BUTTONS]
        if unknown:
            raise GameError(f"ação '{name}': botão desconhecido {unknown}")
        frames = int(part.get("frames", 1))
        if not 1 <= frames <= MAX_HOLD_FRAMES:
            raise GameError(f"ação '{name}': quadros de cada trecho entre 1 e {MAX_HOLD_FRAMES}")
        holds.append(Hold(buttons, frames))
    return tuple(holds)


def _repeat(raw: Any, tid: str) -> Repeat | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise GameError(f"recompensa {tid}: 'repeat' é um objeto")
    at = tuple(str(a) for a in raw.get("at", []))
    if not at:
        raise GameError(f"recompensa {tid}: 'repeat' precisa de 'at' (onde comparar, ex.: [\"x\", \"y\"])")
    rep = Repeat(
        at=at,
        radius=float(raw.get("radius", 48.0)),
        add=float(raw.get("add", 0.5)),
        max=float(raw.get("max", 1.0)),
        window=int(raw.get("window", 100)),
    )
    if rep.radius <= 0 or rep.add < 0 or rep.max < 0 or rep.window < 1:
        raise GameError(f"recompensa {tid}: 'repeat' pede radius > 0, add e max >= 0 e window >= 1")
    return rep


def parse(raw: dict[str, Any], path: Path | None = None) -> GameDefinition:
    if raw.get("format", FORMAT) != FORMAT:
        raise GameError(f"formato {raw.get('format')} não suportado (esperava {FORMAT})")
    gid = str(raw.get("id", ""))
    if not _ID.match(gid):
        raise GameError("id: letras minúsculas, números e hífen (até 40)")
    signals = parse_signals(list(raw.get("signals", [])))
    known = expression_names(signals)
    progress_raw = raw.get("progress") or {}
    progress = Progress(
        value=str(progress_raw.get("value", "")),
        label=str(progress_raw.get("label", "progresso")),
        max_jump=float(progress_raw.get("max_jump", 1e9)),
        hold_when=str(progress_raw.get("hold_when", "")),
        stuck_steps=int(progress_raw.get("stuck_steps", 0)),
    )
    for source in (progress.value, progress.hold_when):
        if source:
            _expr(source, known - {"progress"}, "progresso")
    actions = []
    for item in raw.get("actions", []):
        buttons = tuple(str(b) for b in item.get("buttons", []))
        unknown = [b for b in buttons if b not in SNES_BUTTONS]
        if unknown:
            raise GameError(f"ação '{item.get('name')}': botão desconhecido {unknown}")
        name = str(item.get("name") or "+".join(buttons) or "nada")
        actions.append(Action(name, buttons, _sequence(item, name)))
    end = []
    for item in raw.get("end", []):
        rule = EndRule(str(item.get("when", "")), str(item.get("outcome", "finished")))
        if rule.outcome not in OUTCOMES:
            raise GameError("fim de episódio: outcome é finished ou failed")
        _expr(rule.when, known, "fim de episódio")
        end.append(rule)
    ev = raw.get("evaluation") or {}
    vs = raw.get("versus")
    perception = raw.get("perception") or {}
    game = GameDefinition(
        id=gid,
        name=str(raw.get("name") or gid),
        rom=str(raw.get("rom", "")),
        rom_sha1=str(raw.get("rom_sha1", "")).lower(),
        notes=str(raw.get("notes", "")),
        speed_percent=int(raw.get("speed_percent", 800)),
        action_repeat=int(raw.get("action_repeat", 4)),
        max_steps=int(raw.get("max_steps", 3000)),
        viewport=_rect(raw.get("viewport", [0, 0, 1, 1]), "viewport"),
        perception=Perception(
            int(perception.get("width", 96)),
            int(perception.get("height", 72)),
            bool(perception.get("grayscale", True)),
            int(perception.get("stack", 4)),
        ),
        actions=actions,
        signals=signals,
        progress=progress,
        rewards=parse_rewards(list(raw.get("rewards", [])), signals, bool(progress.value)),
        end=end,
        start_states=[str(s) for s in raw.get("start_states", [])],
        evaluation=Evaluation(
            int(ev.get("episodes", 3)),
            int(ev.get("max_steps", raw.get("max_steps", 3000))),
            str(ev.get("penalty_term", "")),
            float(ev.get("penalty_seconds_per_percent", 0.0)),
        ),
        versus=Versus(
            str(vs["state"]),
            int(vs.get("player", 2)),
            _rect(vs.get("viewport", [0, 0.5, 1, 1]), "versus.viewport"),
            bool(vs.get("right_port", True)),
        )
        if vs
        else None,
        live=Live(
            float((raw.get("live") or {}).get("min_progress", 0.0)),
            bool((raw.get("live") or {}).get("from_start", False)),
            _presses(raw.get("live") or {}, "on_loss"),
            _presses(raw.get("live") or {}, "intro"),
            str((raw.get("live") or {}).get("intro_state", "")),
            int((raw.get("live") or {}).get("game_over_back", 0)),
            _presses(raw.get("live") or {}, "game_over"),
        ),
        campaign=parse_campaign(raw.get("campaign") or {}),
        moves=tuple(
            Move(str(m.get("name", "")), str(m.get("when", "")), str(m.get("kind", "special")))
            for m in raw.get("moves", [])
        ),
        combo=Combo(
            str(cb.get("dealt", "")),
            int(cb.get("gap", 5)),
            int(cb.get("min_hits", 2)),
            str(cb.get("taken", "")),
        )
        if (cb := raw.get("combo"))
        else None,
        path=path,
    )
    game.personas = parse_personas(list(raw.get("personas", [])), {t.id for t in game.rewards})
    names = set(ROLES) | {p.id for p in game.personas} | {LEVEL_ROLE + lv.name for lv in game.campaign.levels}
    unknown_roles = [r for r in game.campaign.roles if r not in names]
    if unknown_roles:
        raise GameError(
            f"campanha: roles desconhecidos {unknown_roles}; use {ROLES}, o id de uma personalidade"
            f" ou {LEVEL_ROLE}<nome de uma fase>"
        )
    if not 1 <= game.action_repeat <= 16:
        raise GameError("action_repeat entre 1 e 16")
    if not 1 <= game.speed_percent <= 6400:
        raise GameError("speed_percent entre 1 e 6400")
    if game.live.min_progress < 0:
        raise GameError("live.min_progress não pode ser negativo")
    if game.live.on_loss and not game.campaign.levels:
        raise GameError(
            "live.on_loss precisa de campanha: é como a live segue na mesma fase depois de perder"
        )
    for move in game.moves:
        if not move.name or not move.when:
            raise GameError("golpe: name e when são obrigatórios")
        if move.kind not in MOVE_KINDS:
            raise GameError(f"golpe {move.name}: kind é {' ou '.join(MOVE_KINDS)}")
        _expr(move.when, {n for s in game.signals for n in (s.name, f"{s.name}_prev")}, f"golpe {move.name}")
    if len({m.name for m in game.moves}) != len(game.moves):
        raise GameError("golpes com o mesmo nome")
    if game.combo is not None:
        if game.combo.min_hits < 2:
            raise GameError("combo.min_hits a partir de 2")
        if not 1 <= game.combo.gap <= 60:
            raise GameError("combo.gap entre 1 e 60 passos")
        _expr(game.combo.dealt, {s.name for s in game.signals}, "combo.dealt")
        if game.combo.taken:
            _expr(game.combo.taken, {s.name for s in game.signals}, "combo.taken")
    if game.live.game_over_back and not (game.live.on_loss and game.live.from_start and game.campaign.levels):
        raise GameError("live.game_over_back pede live.on_loss, live.from_start e campanha")
    if game.live.game_over and not (game.live.on_loss and game.campaign.levels):
        raise GameError("live.game_over pede live.on_loss e campanha")
    if game.live.game_over and game.live.game_over_back:
        raise GameError("use live.game_over (telas do jogo) ou live.game_over_back (savestate), não os dois")
    if not 0 <= game.live.game_over_back <= max(len(game.campaign.levels) - 1, 0):
        raise GameError("live.game_over_back entre 0 e o número de fases menos 1")
    if bool(game.live.intro) != bool(game.live.intro_state):
        raise GameError("live.intro e live.intro_state andam juntos: as telas partem do console recém-ligado")
    raw_names = {s.name for s in game.signals}
    presses = [*game.live.on_loss, *game.live.intro, *game.live.game_over, *game.campaign.between]
    presses += game.campaign.enter_check
    presses += [p for level in game.campaign.levels for p in level.enter]
    for press in presses:
        if press.until:
            _expr(press.until, raw_names, "until")
    for level in game.campaign.levels:
        if level.when:
            _expr(level.when, raw_names, f"fase {level.name}: when")
    climb = game.campaign.checkpoint_climb
    if climb and not any(t.id == climb and t.kind == "record" for t in game.rewards):
        raise GameError(f"campanha: checkpoint_climb '{climb}' precisa ser o id de uma recompensa record")
    ids = {t.id for t in game.rewards}
    unknown = [t for t in game.campaign.event_terms if t not in ids]
    if unknown:
        raise GameError(f"campanha: event_terms {unknown} não são ids de recompensa")
    cells = game.campaign.archive_term
    if cells and not any(t.id == cells and t.kind == "visit" for t in game.rewards):
        raise GameError(f"campanha: archive_term '{cells}' precisa ser o id de uma recompensa visit")
    return game


ADVANCE = ("rival", "reached")
ROLES = ("mix", "start", "hotspot", "found", "furthest", "review", "ahead", "explore", "archive")
LEVEL_ROLE = "level:"


def parse_campaign(raw: dict[str, Any]) -> Campaign:
    levels: list[Level] = []
    seen: set[str] = set()
    for item in raw.get("levels", []):
        states = tuple(str(s) for s in item.get("states", []))
        if not states:
            raise GameError(f"fase '{item.get('name', '')}': precisa de ao menos uma largada")
        if seen & set(states):
            raise GameError(f"fase '{item.get('name', '')}': largada repetida em outra fase")
        seen |= set(states)
        name = str(item.get("name") or Path(states[0]).stem)
        levels.append(Level(name, states, _presses(item, "enter"), str(item.get("when", "")).strip()))
    every = float(raw.get("checkpoint_every", 0))
    if every < 0:
        raise GameError("campanha: checkpoint_every não pode ser negativo")
    share = float(raw.get("start_share", 0))
    if not 0 <= share < 1:
        raise GameError("campanha: start_share entre 0 e 1 (sem incluir o 1)")
    ahead = float(raw.get("ahead_share", 0))
    if not 0 <= ahead < 1:
        raise GameError("campanha: ahead_share entre 0 e 1 (sem incluir o 1)")
    advance = str(raw.get("advance", "rival"))
    if advance not in ADVANCE:
        raise GameError(f"campanha: advance deve ser um de {ADVANCE}")
    focus = float(raw.get("focus_share", 0))
    if not 0 <= focus < 1:
        raise GameError("campanha: focus_share entre 0 e 1 (sem incluir o 1)")
    focus_count = int(raw.get("focus_count", 2))
    review = float(raw.get("review_share", 0.25))
    if not 0 <= review < 1:
        raise GameError("campanha: review_share entre 0 e 1 (sem incluir o 1)")
    events = tuple(str(t) for t in raw.get("event_terms", []))
    event_share = float(raw.get("event_share", 0))
    if not 0 <= event_share < 1:
        raise GameError("campanha: event_share entre 0 e 1 (sem incluir o 1)")
    event_lead = int(raw.get("event_lead", 45))
    if event_lead < 1:
        raise GameError("campanha: event_lead precisa ser ao menos 1 passo")
    if focus_count < 1:
        raise GameError("campanha: focus_count precisa ser ao menos 1")
    death_share = float(raw.get("death_share", 0.2))
    if not 0 <= death_share < 1:
        raise GameError("campanha: death_share entre 0 e 1 (sem incluir o 1)")
    death_gap = float(raw.get("death_gap", 0))
    if death_gap < 0:
        raise GameError("campanha: death_gap não pode ser negativo")
    archive_variants = int(raw.get("archive_variants", 3))
    archive_back = float(raw.get("archive_back", 800))
    if archive_variants < 1 or archive_back < 0:
        raise GameError("campanha: archive_variants ao menos 1 e archive_back não negativo")
    roles = tuple(str(r) for r in raw.get("roles", []))
    climb = str(raw.get("checkpoint_climb", ""))
    climb_every = float(raw.get("checkpoint_climb_every", 0))
    if climb and climb_every <= 0:
        raise GameError("campanha: checkpoint_climb pede checkpoint_climb_every positivo")
    since = 0.0
    if raw.get("measured_since"):
        try:
            since = datetime.fromisoformat(str(raw["measured_since"])).timestamp()
        except ValueError as exc:
            raise GameError("campanha: measured_since é uma data ISO, como 2026-12-02T18:37") from exc
    return Campaign(
        tuple(levels),
        _presses(raw, "between"),
        every,
        _presses(raw, "enter_check"),
        share,
        ahead,
        advance,
        since,
        climb,
        climb_every,
        focus,
        focus_count,
        review,
        events,
        event_share,
        event_lead,
        death_share,
        roles,
        death_gap,
        str(raw.get("archive_term", "")),
        archive_variants,
        archive_back,
        bool(raw.get("follow_live", False)),
        _review_weights(raw.get("review_weights", {}), levels),
        _target(raw.get("target", ""), levels),
    )


def _target(raw: Any, levels: list[Level]) -> str:
    name = str(raw or "")
    if name and name not in {lv.name for lv in levels}:
        raise GameError(f"campanha: target {name!r} não é uma fase")
    return name


def _review_weights(raw: Any, levels: list[Level]) -> tuple[tuple[str, float], ...]:
    if not isinstance(raw, dict):
        raise GameError("campanha: review_weights é um objeto nome da fase → peso")
    names = {lv.name for lv in levels}
    out = []
    for name, weight in raw.items():
        if name not in names:
            raise GameError(f"campanha: review_weights cita a fase {name!r}, que não existe")
        if not isinstance(weight, int | float) or weight < 0:
            raise GameError(f"campanha: peso de revisão de {name!r} tem que ser um número ≥ 0")
        out.append((str(name), float(weight)))
    return tuple(out)


_PERSONA_ID = re.compile(r"^[a-z][a-z0-9_]{0,23}$")
_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


def parse_personas(raw: list[dict[str, Any]], reward_ids: set[str]) -> tuple[Persona, ...]:
    personas: list[Persona] = []
    for item in raw:
        pid = str(item.get("id", ""))
        if not _PERSONA_ID.match(pid) or pid in ROLES:
            raise GameError(
                f"personalidade '{pid}': id em minúsculas (letras, números, _) e diferente dos papéis"
            )
        if any(p.id == pid for p in personas):
            raise GameError(f"personalidade '{pid}' repetida")
        role = str(item.get("role", "mix"))
        if role not in ROLES:
            raise GameError(f"personalidade '{pid}': role deve ser um de {ROLES}")
        weights = {str(k): float(v) for k, v in (item.get("weights") or {}).items()}
        unknown = [k for k in weights if k not in reward_ids]
        if unknown:
            raise GameError(f"personalidade '{pid}': weights {unknown} não são ids de recompensa")
        if any(v < 0 for v in weights.values()):
            raise GameError(f"personalidade '{pid}': multiplicador não pode ser negativo")
        color = str(item.get("color", ""))
        if color and not _COLOR.match(color):
            raise GameError(f"personalidade '{pid}': color no formato #rrggbb")
        label = str(item.get("label") or pid)
        personas.append(Persona(pid, label, role, tuple(sorted(weights.items())), color))
    return tuple(personas)


def _presses(raw: dict[str, Any], key: str) -> tuple[Press, ...]:
    presses: list[Press] = []
    for item in raw.get(key, []):
        buttons = tuple(str(b) for b in item.get("buttons", []))
        unknown = [b for b in buttons if b not in SNES_BUTTONS]
        if unknown:
            raise GameError(f"campanha: botão desconhecido {unknown}")
        steps = int(item.get("steps", 1))
        if not 1 <= steps <= 1000:
            raise GameError("campanha: steps entre 1 e 1000")
        play = bool(item.get("play", False))
        if play and buttons:
            raise GameError("campanha: passo com play não leva botões (quem aperta é a rede)")
        every = int(item.get("every", 0))
        if every and not (2 <= every <= 120 and buttons):
            raise GameError("campanha: every entre 2 e 120 passos, com botões para tocar")
        presses.append(Press(buttons, steps, str(item.get("until", "")).strip(), play, every))
    return tuple(presses)


def load(path: Path) -> GameDefinition:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise GameError(f"{path.name}: JSON inválido ({exc.msg}, linha {exc.lineno})") from exc
    return parse(raw, path)


def load_game(game_id: str) -> GameDefinition:
    path = game_dir(game_id) / "game.json"
    if not path.is_file():
        raise GameError(f"jogo '{game_id}' não existe em {path.parent}")
    return load(path)


def list_games(root: Path) -> list[Path]:
    return sorted(root.glob("*/game.json")) if root.is_dir() else []


def write_json_atomic(path: Path, payload: dict[str, Any], attempts: int = 10) -> None:
    write_bytes_atomic(path, json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"), attempts)


def write_bytes_atomic(path: Path, data: bytes, attempts: int = 10) -> None:
    """Troca o arquivo inteiro de uma vez; no Windows a troca falha enquanto outro processo lê o destino, então tenta
    de novo por um instante."""
    import time

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    for attempt in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.01 * (attempt + 1))
