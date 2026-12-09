# Arquitetura

```text
src/
├── lua/bridge.lua            roda dentro do EmuHawk; só mexe na porta de controle da IA
└── snes_gym/
    ├── game.py               definição do jogo (game.json): ações, viewport, percepção, sinais, progresso,
    │                         recompensas, fim, largadas, avaliação, versus; validação e escrita atômica
    ├── expr.py               linguagem de expressão segura (AST, sem eval) dos sinais, condições e valores
    ├── reward.py             motor de recompensa: odômetro de progresso, termos, regras de fim
    ├── perception.py         recorte da viewport, resize, cinza, pilha de quadros
    ├── env.py                ambiente Gymnasium: botões, leitura da RAM em lote, recarga ao vivo do game.json
    ├── session.py            abre o EmuHawk do jogo e confere a ROM (sha1)
    ├── worker.py             canal JSON por linha dos workers do app (protocolo v2)
    ├── live/                 estado do overlay da live, servidor local (127.0.0.1) e a página do OBS
    ├── paths.py              pasta de dados e settings
    ├── bridge/               protocolo v2, servidor TCP loopback, memória nomeada, lançador do EmuHawk
    ├── training/             PPO (SB3), telemetria v2, Rival (avaliação e promoção)
    └── cli/                  setup (doctor, config, game, bridge), run (train, eval, baseline, rival),
                              workers (preview, watch, live, play)
src/desktop/SnesGym.Desktop   app Avalonia: Engine/ (processo do motor, game.json, telemetria, workers), ViewModels, Views
configs/games/                presets de jogo com a procedência dos endereços de RAM
tools/                        route.py (roteiro de botões + sinais), goal_search.py (chegada por busca com savestates),
                              obs_scenes.py e pixel_pad.py (live)
tests/                        pytest (unidade, contrato e emulador real) e xUnit + render headless das telas
```

## Um jogo

Tudo que muda de um jogo para outro está em `<dados>/games/<id>/game.json` (presets em `configs/games/`). O motor
não tem código por jogo. A rede recebe só os pixels da `viewport`; os `signals` da RAM alimentam o progresso, os
termos de recompensa e as regras de fim, nunca a observação.

## Fluxo de um passo de treino

1. `GameEnv.step(a)` → botões da ação `a` → `BizHawkLink.step` manda `STEP id mask repeat 1`.
2. O Lua aplica os botões por `repeat` quadros só na porta da IA, grava o PNG do core na memória nomeada e responde
   `OK id frame lag lagcount bytes`.
3. O Python lê o PNG, recorta a viewport e empilha os quadros → observação.
4. `SignalReader` lê os sinais num só `READ` e calcula os derivados → `RewardEngine.step` → recompensa por termo,
   flags e fim.
5. A cada passo o ambiente confere a data do game.json: sinais, pesos e termos novos valem no passo seguinte; progresso e fim,
   no próximo episódio. Arquivo inválido mantém a definição anterior e o erro aparece na telemetria.

O treino abre `--envs` EmuHawk (4 por padrão), cada um com porta, memória nomeada e pasta próprias. O
`ThreadedVecEnv` dá o passo em todos ao mesmo tempo por threads: a espera pelo frame libera o GIL. A telemetria
conta os episódios de todos, mostra o frame do primeiro e copia o último quadro de cada emulador, a cada passo
(até 30 Hz), para a memória compartilhada `snesgym-<jogo>-treino` (`training/screens.py`: cabeçalho com contador
ímpar durante a escrita, o leitor copia e confere o contador, sem trava entre processos). A live lê, monta uma
faixa e serve em `/treino`. Um juiz em thread avalia cada checkpoint assim que fica
pronto e promove o Rival na hora. EmuHawk que para de responder (`LinkError`) é reaberto e o episódio dele termina
truncado, sem derrubar o treino (`emulators.jsonl`, `emulator_restarts` no relatório); no fim, `promote_run` só avalia o que o juiz ainda não viu. O `watch` segue o checkpoint mais novo do treino em
andamento do jogo (troca entre episódios) e, sem treino, o Rival.

Com `campaign` no game.json o jogo é uma sequência de fases (`campaign.py`). A fronteira é a primeira fase que o Rival
não passa e que já tem largada; as anteriores ficam com `review_share` das tentativas (0,25 por padrão; só as largadas
configuradas delas): a rede é uma só para todos os emuladores, e sem revisão esquece o que a live joga de novo a cada derrota. Com `event_terms`, quando um emulador
ganha uma dessas recompensas raras (o barril do DK, um animal, a sala bônus), o estado de `event_lead` passos antes vira
largada da fase (`-achado-` no nome, `event` no `checkpoints.json`) e `event_share` das tentativas da fase larga dali:
os outros emuladores praticam o que um achou, até 4 por recompensa e fase. Quem termina uma fase sem largada na seguinte aperta `between` no mapa e grava o começo dela; com `enter_check`, a
largada só fica se o progresso andar com esses botões (o mapa pode parar numa cabana ou loja). Fase com `enter`
próprio usa esse caminho no lugar do `between`. Com `advance` "reached", a fronteira é a fase mais adiantada que já tem largada (alguém, treino ou live, terminou a
anterior), sem esperar o Rival. Na live, quem passa segue para a próxima fase e quem perde repete a fase em que está ou
pula para a fronteira, se o treino já está adiante; nunca volta; com `ahead_share`, o treino
pratica também as fases depois da fronteira que já têm largada, para a live não chegar numa fase nunca treinada. Com
`checkpoint_every`, cada emulador grava largadas no caminho da fase fronteira e só as publica se avançar 150 px, sobreviver 90 passos ou terminar
(`checkpoints.json`: fase e progresso de cada uma). Com `start_share`, essa fração das tentativas da fronteira larga do
começo da fase, por onde a live e o Rival jogam (sem ela, com dezenas de largadas no caminho, o começo quase não era
praticado). O Rival é avaliado fase a fase e comparado primeiro pelas fases
passadas; a live joga as fases em ordem. Com `checkpoint_climb` (id de uma recompensa `record`, a altura) e `checkpoint_climb_every`, também grava a cada tanto de subida (chave trecho de x + degrau de subida; o registro guarda `up`), para poço vertical onde x não anda (Coral Capers em x 1792). `focus_share` dá essa fração das tentativas da fase em treino às `focus_count` largadas mais adiantadas dela (mais longe em x; no mesmo x, mais alto), para praticar o trecho onde ela trava. Cada morte do treino nessas fases fica em `deaths.json` (fase, progresso e
subida; as 400 mais novas); quando um trecho de largada junta ao menos 30 mortes e um quarto das da fase, `death_share`
(0,2 por padrão) das tentativas larga das 2 largadas logo antes dele, o começo da fase incluído; `death_gap` exige
essa distância mínima (progresso mais subida) entre a largada e o trecho, para ela chegar nele com o impulso do próprio
jogo. Com `archive_term` (id de uma recompensa `visit`), o arquivo de células (`archive.py`, como no Go-Explore)
grava até `archive_variants` estados em cada célula nova da fase não vencida em que ela sobrevive 60 passos, e o papel
`archive` larga da célula menos sorteada e menos visitada a até `archive_back` da mais adiantada. Morte concentrada pede prática naquele ponto, não pena maior: pena maior ensina a se esconder.
Um termo `visit` com `shared` paga só a célula que nenhum emulador do treino viu ainda naquela fase (`reward.SharedCells`, uma memória
por processo, gravada em `states/novelty.json` pelo treino e só lida pela live): é a novidade do treino, não da tentativa,
e empurra a fronteira onde a recompensa da tentativa estaciona.
Com `roles`, o emulador `i` do treino tem o papel `roles[i % len(roles)]`, relido a cada largada (trocar vale sem reiniciar): `start` (começo da fase fronteira),
`hotspot` (logo antes do ponto quente), `found` (achados), `furthest` (largadas mais adiantadas), `explore` (as
mesmas de `furthest`, sem o corte por ficar sem avançar: procura caminho ali até morrer ou acabar o tempo), `review` (fases
vencidas), `ahead` (fases depois da fronteira) ou `mix` (o sorteio com as frações). Papel sem largada no momento joga
`mix`. O papel muda só onde o emulador pratica.

`roles` também aceita o id de uma personalidade (`personas`: `id`, `label`, `role`, `weights`, `color`): ela
larga onde o `role` dela manda e multiplica cada recompensa pelo `weights` (o que falta vale 1). Objetivo diferente
para a mesma tela só não confunde a rede porque ela recebe, junto com os quadros, um plano por personalidade aceso na
que está jogando; sem personalidade (live, avaliação, Rival) os planos ficam zerados. Personalidade nova entra no fim da
lista: ao retomar, o treino alarga a entrada da rede com pesos zerados e o modelo joga igual até aprender a usá-la. O
papel que valeu (`roles`) e a personalidade (`personas`: nome e cor) vão na telemetria e aparecem sobre cada
quadro da faixa da live e da página do treino.

Ação nova entra sempre no fim da lista de `actions`. Ao retomar um modelo com menos ações, o treino alarga a saída
da rede (`training/widen.py`): as ações antigas ficam como aprendidas e a nova nasce com a chance média, para ser
experimentada. Fora do treino (live, watch, play, avaliação) a ação nova nasce sem chance e o modelo joga como aprendeu.
Do mesmo jeito, `perception.grayscale` de true para false não recomeça do zero: cada canal de quadro cinza da primeira
convolução vira três (R, G, B) com o peso multiplicado por 0,299/0,587/0,114, a conta do cinza do cv2, e a rede começa
decidindo como antes; o treino aprende a usar a cor. De cor para cinza é recusado. No DKC a cor entrou porque o inimigo
roxo da Coral Capers some no cinza sobre a água azul.

Fora do treino a IA também sorteia a ação pelas probabilidades da policy (`watch`, `live`, `play` e a avaliação do
Rival): a ação mais provável sozinha jogava bem pior que o treino. O Rival vale pela mediana de
`evaluation.episodes` tentativas sorteadas; campeão medido do jeito antigo é medido de novo antes da comparação.

## Desktop

O app não importa nada do Python: roda o executável do `.venv` e lê JSON.

- Comandos curtos: `snes-gym --json doctor | game list | game new | game import | game check | config set`.
- Workers `preview`, `watch`, `live` e `play`: uma linha por mensagem (`status`, `hello`, `frame`, `notice`, `error`,
  `stopped`, campo `v` = 2), param com `stop` ou com o fim do stdin. A prévia aceita `save <nome>.State` e
  `load <nome>.State` e relê o game.json quando ele muda.
- Treino: processo destacado; o app acompanha os arquivos do run (`meta.json`, `live.json`, `episodes.jsonl`,
  `updates.jsonl`, `reward-changes.jsonl`) e para gravando `stop` na pasta.
- Edição: o app troca no game.json só os campos que edita (o resto, como `rom_sha1` e `notes`, fica) e valida pelo
  motor; inválido volta o arquivo anterior.

## Live

`live` é o `watch` em tempo real com som e um overlay local para o OBS (`docs/LIVE.md`). Só abre quando o Rival joga
o mínimo do jogo (`live.min_progress` ou terminar a largada). O motor publica o último estado num `LiveBoard`; o
servidor HTTP em 127.0.0.1 serve a página fixa e empurra o estado por SSE. O Rival novo entra no episódio seguinte.

## Partida contra o Rival

`play` abre o EmuHawk com um config próprio que liga o controle 2 do Snes9x, carrega a largada do `versus` e controla
só a porta da IA. O P1 fica com quem joga. A policy recebe a viewport do `versus`, sorteia a ação como no treino e o jogo corre a
100%: sem savestate depois da largada, sem RAM na decisão. Se a resposta atrasar mais que `--watchdog-ms`, o Lua solta
a porta da IA e o jogo segue.

## Decisões

- **Python para ML, .NET só para o desktop**; os dois conversam por processo e arquivo, sem biblioteca compartilhada.
- **Socket para comandos, memória nomeada para quadros**: comando é texto curto; quadro não passa por JSON.
- **Definição de jogo em JSON** editável pelo app e por texto; validação num lugar só (o motor).
- **Expressões interpretadas pela AST** com lista fechada de nós: o game.json vem do usuário e nunca vira código.
- **Sem mock fingindo integração**: `FakeLink` só nos testes de contrato; teste real fica SKIP/BLOCKED sem emulador.
