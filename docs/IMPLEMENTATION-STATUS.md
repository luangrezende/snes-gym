# Estado da implementação

Níveis: PASS (rodou e passou), PASS mock (infra com emulador falso), Validado no app, BLOCKED, NOT RUN.

## Evidência

| O quê | Resultado |
|---|---|
| Motor genérico (`snes_gym`) | jogo inteiro definido em game.json; nenhum código por jogo |
| Ponte com core real (Snes9x) | `repeat=4` avança 4 quadros; leitura de RAM em lote (`READ`) e dump (`DUMP`) |
| Snes9x direto (`retro/`, `--backend snes9x`) | núcleo libretro por ctypes, mesmo protocolo 3; KI: 0 divergência de RAM em 1.019 decisões contra o EmuHawk, tela ±2; sf2t: 0 em 1.493 passos (boot, menu, luta) sem direções opostas juntas (com Esquerda+Direita o EmuHawk diverge; nenhuma ação usa); host testado com núcleo falso (`tests/test_retro_host.py`); treino barrado só sem as largadas em `states/snes9x/` (`snes9x_blockers`) |
| SMK com o motor novo | Rival v4 termina as 5 voltas em 1.193 passos (79,5 s), 8,7% na areia; contador de volta 128→133 observado até a chegada |
| DKC: RAM | `x` 0x088B u16le, `lives` 0x0575 u8, `bananas` 0x0529 u8, achados por dumps da WRAM (procedência no preset) |
| DKC: baselines | aleatória: progresso mediano 1.609 px, 3 de 3 morrem; só correr: 318 px e morre no 1º Gnawty |
| DKC: treino curto real | 11.845 passos em 2 min (98,7 passos/s, CUDA), 41 episódios; mudança de peso aplicada ao vivo (revisão 1 no passo 2.049) |
| DKC: treino de 60 min (1 env) | 349.700 passos a 97 passos/s, 1.784 episódios; mediana por episódio 1.150 → 2.400 px nos últimos 15 min; Rival v4 chega a 3.584 px |
| Treino com 4 envs | `--envs 4` (padrão): 287–307 passos/s no DKC, cerca de 3× o de 1 env; continuando do Rival v4, mediana 2.400–2.500 px |
| SMW: RAM | `x` 0x0094, `y` 0x0096, `anim` 0x0071 (9 = morte), `goal` 0x1493 (254 na fita, x 4824), `exit` 0x0DD5 (1 normal, 128 morte), `lives`, `coins`, `dragon`, `power` conferidos no EmuHawk real (procedência no preset) |
| SMW: baselines | aleatória: progresso mediano 383 px, 3 de 3 morrem; só correr: 76 px e morre no 1º Koopa |
| SMW: chegada da YI1 | PASS real: `tools/goal_search.py` termina a YI1 em 77 rodadas (x 4825, `goal` 255, `exit` 1 no fade) |
| SMW: largadas | `smw-yi1`, `smw-yi2` (level 42) e `smw-yi3` (level 39, gravada pelo caminho do mapa a partir da chegada da YI2) carregam e andam |
| SMW: primeiro treino | aberto (PEND-040): `smw-yi1-zero`, 8 envs, ~480 passos/s, 860 mil passos, 3.494 tentativas, nenhuma chegada; máximo 3.513 px nas primeiras 1.744, depois esperar o tempo acabar virou o desfecho mais comum e a mediana caiu de ~390 para ~290 px; Rival v3 403 px |
| Desktop | Jogos, Configurar (prévia ao vivo, RAM ao vivo, largadas), Treino (decisão, curvas, pesos ao vivo), Assistir, Ambiente |

## Requisitos

| Requisito | Estado | Evidência |
|---|---|---|
| Adicionar jogo, dar nome, ROM | PASS | `game new`, `game import`, tela Jogos |
| Comandos (ações por combinação de botões) | PASS | `test_game.py`, editor de ações |
| Pesos, recompensas e penalidades | PASS | `test_reward.py`, editor de recompensas |
| Ajuste em tempo real | PASS real | recarga do game.json no treino (`test_env.py`; smoke DKC) |
| Ver o que a IA vê em tempo real | Validado no app | prévia, Treino e Assistir mostram o quadro, o recorte e a entrada da rede |
| Assistir segue o treino | PASS real (DKC) | `watch dkc` abriu `dkc-live2/checkpoints/model_300000_steps.zip` com o treino rodando; `test_training.py` |
| Rival por jogo | PASS real | `training/rival.py`; SMK v4, DKC promovido no smoke |
| Partida contra o Rival | PASS real (SMK) | `play` com `versus` |
| Live com overlay do OBS | PASS real (SMK, DKC) | `live smk`: 15,2 passos/s, 3 voltas em 52 s; `live dkc` com o Rival v4 (3.584 ≥ 2.000 px): overlay com controle, evolução do Rival e treino em andamento renderizado no navegador; `test_live.py` |
| Cena do OBS por MCP | BLOCKED | instalar o MCP e guardar a senha do obs-websocket dependem do dono (`docs/LIVE.md`) |
| Tela da live a 60 fps | PASS real (DKC) | `/video` com todo quadro do emulador: 60,3 fps, intervalo p50 16,6 ms, p95 17,4 ms; IA em 15 decisões/s |
| Parceiro no DKC (Pega/Perde Kong) | PASS real | `partner` 0x1276: corrida roteirizada pelo `GameEnv` paga +12 no passo 69 (barril DK) e −12 no 254 (golpe) |
| Inimigo derrotado no DKC | PASS real | `defeats` 0x1E17: replay pelo `GameEnv` paga +3 nos passos 42, 114 e 243 (rolando) e 39 e 109 (pulando), nada quando o inimigo sai da tela (124, 174) |
| Letras KONG no DKC | PASS real | `kong` 0x057F: K 8, O 4, N 2, G 1, conferidos por roteiros com a letra entrando no HUD no mesmo passo; palavra completa (15) paga "Palavra KONG" |
| Sinal novo com o treino rodando | PASS | recarga do game.json relê os sinais; antes um termo com sinal novo derrubava o treino (`test_env.py`) |
| Rival e live sorteando a ação | PASS (unidade) | `sample_action` segue as probabilidades; campeão medido por argmax é medido de novo antes da comparação (`test_training.py`) |
| Fim de fase do DKC | PASS real | `cleared` 0x057D vai a 16 quando o Kong passa da placa EXIT: replay segurando direita termina `finished` com +100; antes, a volta ao mapa (x 0) contava como morte. O x de 0x088B trava em 5120 (câmera) antes da caverna |
| Rival termina a fase | PASS real | depois do fim de fase e das largadas no meio e perto do fim, Rival v7: `finished`, 474 passos, 31,6 s |
| Rambi (Pega animal) | PASS real (DK no Rambi) | `animal` 0x0E67 u16: diferente de 0 só com o DK montado; 0 na Ropey Rampage (541 quadros aleatórios e 4 tentativas do Rival). O 0x12B7 de antes ligava na Ropey sem animal e pagava +15 em 95% das tentativas; trocado, o treino ao vivo foi a 0 pagamentos falsos. Diddy no Rambi e outros animais não conferidos |
| Sala bônus | PASS real | `bonus` 0x0032: 1 só dentro da sala que o Rambi abre; replay paga +40 no passo 141, bananas da sala +80, e o episódio segue depois da sala |
| Fim em dupla e fim rápido | PASS (unidade) | termo `end` com `value`: paga o valor da expressão no passo do fim (`test_reward.py`) |
| Telinhas do treino | PASS real (DKC), 49 fps com 8 emuladores | faixa em JPEG (1 ms por quadro; o PNG levava 26 ms e dava 32 fps); com 8 emuladores o treino dá ~47 passos/s em cada um, que é o teto de quadros novos; com 4, 60,9 fps |
| Campanha de fases (DKC) | PASS (unidade) + real parcial | fronteira = primeira fase que o Rival não passa; quem termina a fase grava a largada da seguinte pelo mapa (Ropey Rampage gravada sozinha às 14:29); Rival comparado por fases passadas; live segue fase a fase |
| Largadas automáticas na fase nova | PASS (unidade) | `checkpoint_every` (DKC 400): grava o estado ao passar de cada trecho e só publica se a IA avançar 150 px, sobreviver 90 passos ou terminar (a vida só cai depois da animação de morte); `checkpoints.json` guarda fase e progresso |
| Live com Rival que passa fase | PASS (unidade) | `levels > 0` libera a live (antes o v8, que passa a Hijinx, era recusado por 845 px na Ropey) |
| Fim que já vale na largada | PASS (unidade) | regra de fim verdadeira no reset só conta depois de ficar falsa: a live entrava na Ropey com `cleared` 16 da Hijinx, "terminava" a Ropey no 1º passo e gravava uma largada falsa da Reptile Rumble (arquivo tirado) |
| Telinhas depois de outro treino | PASS (unidade) | no Windows a memória do treino anterior sobrevive enquanto a live a lê; o treino novo assume a que está parada há mais de 2 s (reserva 16 emuladores) |
| Ação nova sem perder o aprendizado | PASS (unidade) + real | "subir" (Up) na DKC para as cordas da Ropey; treino retomado de 10 para 11 ações sem erro (fase5, 440 passos/s); live com o Rival de 10 ações joga como antes |
| Aviso de ajuste na live | PASS real | Letra KONG 8 → 8,5 no game.json: popup "Peso ajustado: Letra KONG +8 → +8,5" no topo da live em menos de 1 s, e de volta |
| Não esquecer a fase vencida | PASS (unidade) | as fases já vencidas ficam com 25% do sorteio do treino, com todas as largadas delas; antes ficavam ~10% (só o começo) e os candidatos esqueciam a Hijinx (`levels 0` em 6 de 9 avaliações) |
| Logs para ajustar depois | PASS (unidade) + real | treino: `campaign.jsonl` (largada publicada/repetida/descartada com passos sobrevividos, fase seguinte gravada, ações acrescentadas); live: `%LOCALAPPDATA%\SnesGym\live\<jogo>\` com `episodes.jsonl` (fase, largada, resultado, progresso, termos, versão do Rival), `campaign.jsonl` e `reward-changes.jsonl` |
| Treino sobrevive a emulador travado | PASS (unidade) | `LinkError` num EmuHawk reabre só ele e trunca o episódio; o fase9 tinha caído aos 27 min com `timeout esperando o Lua` |
| Live de IA do zero | PASS real | `live dkc --force --model latest` sobre treino sem resume: overlay com 0:03:34 e 297 tentativas da linhagem nova, Rival antigo arquivado em `rival-arquivo-*` |
| Treino pratica o começo da fase | Testado | `start_share` 0,35 no dkc: 17 de 51 tentativas do run novo largaram do começo (antes 18 de 992) |
| Sempre para frente | Validado no app (live) | live passou a fase 1 às 17:13:54 e repetiu a Ropey nas perdas 24–31 (`live/dkc/episodes.jsonl`); overlay "Fase 2: Ropey Rampage 8% · recorde 10%"; `advance` "reached" põe a fronteira na Reptile; pulo da live para a fronteira ao perder: testado, vale ao reabrir |
| Largada da Reptile Rumble pela rota própria | PASS real | gravada às 17:07:16 por um emulador do treino (`next_level` moved 155); carregada: caverna da Reptile, andou 155 px; checkpoints até 3600 px |
| Treino pratica as fases já alcançadas | Testado | `ahead_share` 0,25 no dkc: 23 de 63 tentativas do run novo na Ropey; live repete a fase em que perdeu (vale ao reabrir) |
| Tamanho da fase pelas largadas do caminho | Testado | Ropey sem chegada do começo: 7998 px (auto1609+6389, auto7205+793, auto7606+392); vale na live ao reabrir |
| Largada da fase seguinte conferida | PASS real | `enter_check` Right 60: Ropey anda 172 px, Hijinx 281 px, cabana do Cranky 0 (descartada); antes o B do mapa gravou a Reptile dentro do Cranky |
| Treino novo não reaproveita run antigo | PASS (unidade) | sem `--resume`, tag com `meta.json` já existente é recusada; na live, `--tag live1` pegou a pasta da manhã e a live seguiu o checkpoint velho |
| Personalidades no treino | PASS (unidade) + real | dkc com 5 personalidades (Coletor, Caçador, Apressado, Explorador, Insistente) e sf2t com 3 (Agressivo, Defensivo, Técnico), com multiplicadores próprios e um plano de entrada cada; nome e cor na página do treino e no overlay |
| Torneio, especiais e placar das personalidades no overlay | PASS (unidade) + fake renderizado | `rival.tournament` (linhagem inteira, quarentena fora), `live/specials.py`, `persona` por tentativa no `episodes.jsonl` (vale a partir do próximo treino) |
| Papel `level:<fase>` em `campaign.roles` (emulador que só treina aquela fase) | PASS (unidade) + validado no treino real (sf2t-ken, emulador 8 no Ken) | `campaign.role_pool`, validação em `game.load`; sem largada gravada cai no `mix`; overlay mostra o nome da fase no quadro do emulador |
| Passo `play` na entrada de fase (a rede joga a fase bônus na live) | PASS (unidade) + validado no emulador real (Balrog → bônus → Vega) | `GameEnv.play`, `campaign.enter_next(player=...)`; live passa a própria rede; treino e gravação de largada continuam parados nesse passo |
| Rede neural no overlay | PASS (unidade) + fake renderizado | Canais da convolução → neurônios densos → ações, ligações peso × ativação (`telemetry.NetworkView`, ~3,4 ms por atualização na GPU); entra na live no próximo reinício do worker |
| Recompensa `miss` (tentativa sem acerto na janela) | PASS (unidade) | Cobra a tentativa (`when`) só se o acerto (`until`) não vier em `steps` passos; no sf2t, golpe no vazio sem punir hadouken nem golpe atrasado. Treino e live passam a usar no próximo reinício |
| Pilha de quadros maior sem perder o aprendido | PASS (unidade) + real | DKC retomado de 4 para 8 quadros em cor (`widen_inputs` com `per_frame` 3); quadros antigos na frente até o treino usá-los |
| Página do treino (`train-view`) | Validado no navegador | 12 emuladores numa grade, os do mesmo papel ou personalidade lado a lado; reconecta sozinha depois de reiniciar o servidor |
| Corte por parado só com avanço ou célula nova do treino | PASS (unidade) + real | no topo da Coral o esconder caiu de ~75% para ~20% das tentativas e morrer tentando passou a valer tanto quanto esconder |
| Arquivo de células (Go-Explore) | PASS (unidade) + real | `archive.py`, papel `archive`: no treino real 92 das 155 primeiras tentativas largaram de células; na Coral saturou em 44 células sem nenhuma nova e sem passar de x 1792 (beco com a Squidge no canto de cima) |
| Ponte 3: `RUN` (ação inteira + RAM + tela do último quadro num pedido) | PASS (unidade) + paridade no EmuHawk real | 400 passos idênticos à ponte 2 (`tools/check_bridge_parity.py`); +31% decisões/s com 8 envs; ponte 2 segue aceita (`docs/TRAINING-OPTIMIZATION.md`) |
| Rewind do EmuHawk desligado nas instâncias do motor | PASS (unidade) + medido | −9 a −11% de CPU por quadro emulado |
| Avaliação por adversário com Wilson (`tools/eval_opponents.py`) | real | baseline do sf2t: 20 lutas × 12 adversários em 11,4 min (`artifacts/bench/eval-segueb-sample.json`) |
| `campaign.review_weights` e `campaign.target` | PASS (unidade) | efeito no treino NOT RUN (experimento de curriculum em `docs/TRAINING-OPTIMIZATION.md`) |
| Killer Instinct (`ki`) | real | RAM provada quadro a quadro (procedência no preset); campanha por `tools/fight_campaign.py`; treino `ki-zero` rodando; live abre do boot (`live.intro`), golpes e combo na faixa de baixo (`moves`/`combo`, `live/moves.py`, testado), derrota pelo continue do jogo (Start+Y tocados, `every`) e game over pelas telas do jogo até uma partida nova sem savestate (`live.game_over`), fase pelo adversário na tela (`p2char`, `when`); 11 fases (os 10 lutadores + Eyedol, largadas EmuHawk e Snes9x); vitória e derrota quando a janela Danger acaba (`p1danger`/`p2danger`), finalização paga `finish` e acende o golpe `Finalização` (`kind: finisher`) |
| Velocidade do treino | aberto (PEND-036) | um run nasceu a 174 passos/s (tempo real) em vez de ~440; reiniciar resolveu, causa não achada |
