# snes-gym

## Comandos
- Build: `uv sync --extra ml` (motor) e `dotnet build SnesGym.slnx` (desktop, `DOTNET_CLI_USE_MSBUILD_SERVER=0`)
- Testes: `uv run pytest` (com emulador ficam SKIP = BLOCKED sem ROM) e `dotnet test SnesGym.slnx` (inclui render headless em `bin/.../renders`)
- Lint: `uv run ruff check . ; uv run ruff format --check .`; .NET com warnings como erro
- Rodar: `run.cmd` (sync, build Release em `artifacts\build-temp`, troca `artifacts\app` só se compilou e o app está fechado, abre)
- Motor: `snes-gym doctor | config set --emuhawk | game list|new|import|check | bridge smoke | train <jogo> --minutes N |
  eval | baseline | rival`; workers do app: `preview`, `watch`, `live` (overlay do OBS em
  127.0.0.1:18765, `docs/LIVE.md`), `train-view <jogo>` (todos os emuladores do treino numa página, 127.0.0.1:18766),
  `live-session` (live que reabre sozinha; arquivos `restart`/`stop` na pasta da
  live), `live-say <jogo> "texto"` (recado do dono na tela da live; sem texto tira), `live-goal <jogo> 12 20` (meta de
  inscritos; sem números tira), `play` (`stop` na pasta do run para o treino; `--resume champion` continua do Rival)
- Jogo novo: `tools/route.py <jogo> <passos>` (roteiro de botões, sinais, savestate) e `tools/goal_search.py` (chegada por
  busca com savestates); passo a passo em `docs/ADDING-A-GAME.md`
- Não usar `uv add/remove` sem `--extra ml` em seguida: o sync deles tira torch/SB3 do `.venv`
- CI: `.github/workflows/ci.yml` (ruff + pytest sem o extra ml; build e testes .NET)

## Arquitetura e convenções
**Foco do dono: só jogos de SNES.** Jogos em treino: Donkey Kong Country (USA, Rev 2), campanha `dkc` (travada na Coral Capers, fase 4), e Super Mario World (USA), `smw` na Yoshi's Island 1.
Super Mario Kart (`smk`) tem Rival e partida 2P. Detalhe em `docs/ARCHITECTURE.md`.
- Cada jogo é um `game.json` em `<dados>/games/<id>/` (presets em `configs/games/`): ações, viewport, percepção,
  sinais da RAM, progresso, recompensas, fim, largadas, avaliação, versus. Nenhum código por jogo no motor.
- Treino e live releem o game.json pela data, sem parar: sinais, pesos, termos e campanha valem no passo seguinte;
  progresso e fim no próximo episódio. Ações e percepção mudam a rede: só com reinício (ação nova no fim, cinza → cor,
  `stack` maior e personalidade nova no fim retomam sem perder o aprendido, `training/widen.py`).
- Ação nova sempre no fim de `actions` (o treino alarga a rede ao retomar; tirar ou reordenar quebra os modelos).
- Expressões (`expr.py`) interpretadas pela AST com nós permitidos; nunca `eval`.
- `src/lua/bridge.lua` roda no EmuHawk (protocolo v2, só botões SNES); `src/snes_gym/bridge` é o servidor TCP loopback
  + memória nomeada.
- Desktop `src/desktop/SnesGym.Desktop` (.NET 11, Avalonia 12.1.5, tokens do My Buddy copiados) fala com o motor só
  por processo (`snes-gym --json ...`, workers JSON por linha v2) e pelos arquivos do run (telemetria v2). Edita o
  game.json trocando só os campos da tela e valida com `game check` (inválido volta o anterior).
- EmuHawk aberto pelo motor fica num Job Object: morre junto com o worker, nunca órfão.
- Policy só recebe pixels da própria viewport; RAM só na recompensa e nas métricas, nunca na observação.
- Fatos do BizHawk vêm do código-fonte da tag usada (`docs/BIZHAWK.md`), não de suposição.
- Dados locais em `%LOCALAPPDATA%\SnesGym` (ou `SNES_GYM_HOME`); nada disso entra no Git.

## Regras de negócio e restrições
- ROM, BIOS e savestate com material protegido nunca no Git nem baixados de fonte não autorizada.
- Nenhum endereço de RAM sem verificação na ROM em uso (`rom_sha1` e procedência em `notes` do preset).
- Sem escrita na memória do jogo para jogar, sem rewind/savestate/turbo a favor da IA em partida contra humano.
- Mock de emulador só em teste de infraestrutura e rotulado; integração real sem emulador é BLOCKED, nunca PASS.
- Só controlar a porta do jogador da IA (`joypad.set(t, player)`); watchdog solta só essa porta.
