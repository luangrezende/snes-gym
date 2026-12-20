# Referência de treino

[Voltar ao SNES Gym](../README.pt-BR.md) · [English](training.md)

## Comandos

```powershell
uv run snes-gym game new --name "Meu Jogo" --rom D:\roms\jogo.sfc   # definição vazia para editar
uv run snes-gym game check dkc                                       # o que falta para treinar
uv run snes-gym baseline dkc                                         # policy aleatória, para referência
uv run snes-gym train dkc --minutes 30                               # 4 EmuHawk por padrão (--envs); --resume champion continua do Rival
uv run snes-gym train-view dkc                                       # todos os emuladores do treino numa página (127.0.0.1:18766)
uv run snes-gym rival dkc                                            # o Rival atual e o histórico
uv run snes-gym live dkc                                             # o Rival ao vivo com o overlay do OBS (docs/LIVE.md)
uv run snes-gym live-session dkc                                     # live que reabre sozinha; live-say / live-goal escrevem nela
```

Dados (configuração, jogos, savestates, treinos, Rivais) ficam em `%LOCALAPPDATA%\SnesGym` ou em `SNES_GYM_HOME`.

## Definição de um jogo

Exemplo e campos no [README em inglês](training.md#a-game-definition); presets completos, com a procedência dos
endereços de RAM, em [`configs/games`](../configs/games).

- **Sinais** leem a WRAM (ou outro domínio do BizHawk) ou derivam de outros sinais numa linguagem de expressão pequena
  (aritmética, comparação, `and`/`or`, `abs`/`min`/`max`; sem `eval`). Regras e termos também veem os botões segurados
  no passo (`pressed_Right`, `pressed_B`…), para regras como empurrar sem sair do lugar.
- **Termos de recompensa**: `progress`, `milestone` (a cada N unidades), `regress`, `stall`, `step` (por passo,
  opcionalmente com `when`; com `value`, paga a expressão em vez de 1), `delta` (variação de uma expressão, ganho/perda),
  `record` (só quando a expressão passa do melhor do episódio, como a altura), `visit` (cada célula nova visitada; com
  `"shared": true`, só a que nenhum emulador do treino viu ainda, e só ela zera o contador de parado), `end` (terminou,
  falhou ou acabou o tempo).
- **Progresso** é um odômetro: saltos maiores que `max_jump` (morte, teleporte) são ignorados; `hold_when` pausa
  (ex.: fora da pista numa corrida).

## Treino de campanha

Um jogo com `campaign.levels` treina fase a fase. Quem termina uma fase grava a largada da seguinte pelo mapa do próprio
jogo, e a fase ainda não vencida ganha largadas no caminho, para praticar o trecho difícil sem refazer o começo. As fases
vencidas ficam com uma parte das tentativas, para a rede (uma só) não esquecer.

- **Papéis** (`campaign.roles`) fixam onde cada emulador larga: começo da fase, largadas mais adiantadas, logo antes de
  onde as mortes se juntam, antes de um achado raro (parceiro, animal, sala bônus), fases vencidas ou o **arquivo de
  células**.
- **Arquivo de células** (`archive_term`, como no Go-Explore): cada célula nova de um termo `visit` em que a IA sobrevive
  um instante vira largada, até `archive_variants` por célula com os inimigos noutra posição; o papel `archive` larga das
  células menos sorteadas e menos visitadas perto da mais adiantada.
- **Personalidades** dão a grupos de emuladores multiplicadores próprios de recompensa (coletor, caçador, apressado,
  explorador); a rede recebe um plano por personalidade e sabe qual está jogando. Live, avaliação e Rival jogam sem
  personalidade. Cada uma tem uma cor que marca o emulador dela na página do treino.
- A pilha de quadros pode crescer e personalidades novas entram no fim ao retomar um treino sem perder o aprendido; o
  mesmo vale para ação nova no fim de `actions`.

## Como funciona

Arquitetura e fluxo de um passo em [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md); live e OBS em [docs/LIVE.md](../docs/LIVE.md); jogo novo passo a passo em [docs/ADDING-A-GAME.md](../docs/ADDING-A-GAME.md). A rede recebe só pixels da
viewport; a RAM serve só à recompensa e às métricas. O EmuHawk aberto pelo motor fica mudo (menos na live) e num Job Object do Windows
(morre junto com quem o abriu). Cada treino termina com avaliação contra o Rival atual; só o melhor é promovido.
