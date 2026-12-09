# Otimização do treino (sf2t)

Missão: aprender a vencer mais rápido em tempo real, sem dar à rede nada além de pixels. Cada mudança tem hipótese,
medição antes/depois e decisão (KEEP / REVERT / EXPERIMENTAL). Números sem origem não entram: cada linha cita o
artefato em `artifacts/bench/` (fora do Git) e o comando que o gera.

## Condições de medição

- Máquina: Ryzen 7 7800X3D (8 núcleos/16 threads), RTX 4090 24 GB, 32 GB, Windows 11. BizHawk 2.11.1, núcleo SNES
  Snes9x, Python 3.13, torch 2.14.1+cu130, SB3 2.9.2, OpenCV 5.1.
- **Máquina dividida o tempo todo**: outras sessões rodam um LLM local (llama-server, ~6–7 núcleos) e processos `ase`
  (1–5 núcleos). Não houve janela de máquina livre. Por isso a métrica principal de custo é **CPU por decisão**
  (GetProcessTimes do EmuHawk + process_time do Python), que quase não depende da disputa; decisões/s de relógio
  variam ±20% entre rodadas iguais e só valem em pares intercalados.
- Largada fixa `sf2t-11-sagat.State`, ações sorteadas com semente fixa por ambiente (`tools/bench_env.py`).

Unidades: **quadro** = quadro emulado; **decisão** = um passo do ambiente (uma ação da rede, 4 quadros ou a macro
inteira de 7); **update** = uma atualização do PPO.

## Fase 0 — onde vai o tempo

### Um passo do ambiente (1 EmuHawk, `tools/bench_env.py --envs 1`)

| Etapa | p50 | Observação |
|---|---|---|
| STEP 4 quadros, sem tela, a 800% | 8,3 ms | = 4 × 2,08 ms: **teto de velocidade de 800%**, não custo |
| STEP 4 quadros, sem tela, sem teto (6400%) | 4,0–4,9 ms | ~1 ms de relógio por quadro emulado |
| STEP 1 quadro, sem tela, 6400% | 1,06–1,19 ms | custo fixo por pedido (TCP + Lua) ≈ 0,1–0,2 ms |
| Tela (PNG do BizHawk → memória nomeada) | +1,4–1,7 ms por pedido | `comm.mmfScreenshot` só sabe PNG |
| Ler a memória nomeada | 0,04 ms | |
| Decodificar o PNG (OpenCV) | 0,40 ms | |
| READ da RAM (8 sinais) | 0,09–0,11 ms | ida e volta TCP |
| Recorte + redução 96×84 | 0,17–0,20 ms | |
| Processo Python | 0,13–0,2 núcleo por EmuHawk | não é gargalo |
| **EmuHawk** | **1,4–1,9 ms de CPU por quadro** | **gargalo** |

Macros especiais (18 de 81 ações) são 3 trechos: no protocolo antigo, 3 STEP com 3 telas PNG + 1 READ por decisão.

### Rede e update (`tools/bench_policy.py`, GPU dividida com o LLM de outra sessão)

| Medida | Valor |
|---|---|
| Forward CUDA, lote 8 (com cópia CPU↔GPU) | 2,2 ms p50 (lote 1–32: 2,1–2,5 ms) |
| Forward CPU, lote 8 | 2,3 ms p50 (lote 32: 7,2 ms) |
| Update PPO completo (8×1024 amostras, 4 épocas), minibatch 128 / 256 / 512 / 1024 | 3,0 / 2,1 / 2,1 / 1,8 s |
| Coleta de um rollout (8.192 decisões a ~450/s) | ~18 s |

A GPU não limita nada: o update é ~10% do tempo e a inferência ~2 ms por passo do vetor.

### PPO: o teto de KL corta quase todo update (`updates.jsonl` dos runs)

O SB3 instalado para no minibatch em que `approx_kl > 1,5 × target_kl` (0,03). Épocas que de fato rodaram por
update:

| Run | 1 época | 2 | 3 | 4 | clip_fraction (mediana) |
|---|---|---|---|---|---|
| sf2t-placar | 20 | 34 | 7 | 1 | 0,33 |
| sf2t-semhud | 7 | 31 | 13 | 0 | 0,45 |
| sf2t-pesos2 | 119 | 94 | 1 | 0 | 0,37 |

Metade ou mais de cada rollout volta sem gradiente. Desde esta versão, `updates.jsonl` grava `epochs_run`,
`collect_s` e `update_s` por update.

## Fase 1 — ganhos rápidos

| Mudança | Hipótese | Medição | Decisão |
|---|---|---|---|
| Rewind do EmuHawk desligado em toda instância (`launcher.emuhawk_config`) | o rewind (ligado, 512 MB) grava estado a cada poucos quadros | 4 pares intercalados, 1 e 4 envs a 6400%: EmuHawk 1,54–1,67 vs 1,68–1,88 ms CPU/quadro (**−9 a −11%**) | KEEP |
| Ponte 3: operação `RUN` (ação inteira + RAM + tela do quadro final num pedido) | macro deixa de gerar 3 PNG + 4 idas e voltas | 2 pares, 8 envs: **629 / 585 vs 477 / 448 decisões/s (+31%)**, CPU/decisão 8,4–8,7 vs 10,3–10,4 ms (**−17%**). Paridade no EmuHawk real: 400 passos idênticos em quadro, pixels, sinais e recompensa (`tools/check_bridge_parity.py`) | KEEP |
| Velocidade de treino 6400% no sf2t (era 800%) | o teto de 800% faz o EmuHawk esperar | 8 envs: CPU/decisão 9,1–9,7 vs 10,5–11,3 ms | KEEP |
| HELLO espera o prazo de conexão, não o de um pedido | timeouts ao abrir vários EmuHawk juntos | 8 emuladores abrindo juntos falhavam todos ("timeout esperando o Lua"); com a correção, abrem | KEEP |

Ponte 2 continua aceita (o link cai para STEP + READ) e a live, que precisa de cada quadro, segue quadro a quadro.

Avaliados e não feitos:
- PNG fora do caminho: o BizHawk 2.11 não expõe o framebuffer cru ao Lua (`comm.mmfScreenshot` só grava PNG; não há
  domínio de memória com a tela). Só uma ferramenta externa em C# daria o quadro cru; com a ponte 3 a tela custa
  1 PNG por decisão.
- Pré-processamento, recompensa (AST) e GIL: < 1 ms por decisão somados, Python usa ~0,1 núcleo por emulador.
  Não compensa mexer antes do emulador.
- Mais de 8 ambientes: com a CPU dividida, 12 envs não deram mais decisões/s que 8 (pares contraditórios).
  Refazer quando houver máquina livre.

## Fase 7 — régua de avaliação (`tools/eval_opponents.py`)

Avalia um modelo fora do treino, luta a luta contra cada adversário da campanha, com intervalo de Wilson 95%. Modo
`sample` (como treino e live) dá amostras independentes; em `argmax` o jogo é determinístico e lutas da mesma largada se
repetem, por isso o relatório diz quantas largadas distintas houve.

Baseline do sf2t (`runs/sf2t-segueb/model.zip`, 7,6 M passos, `sample`, 20 lutas por adversário, semente 1000, 11,4 min
com 8 envs; `artifacts/bench/eval-segueb-sample.json`):

| Adversário | Vitórias | Wilson 95% | Dano causado / sofrido (média) |
|---|---|---|---|
| Zangief | 17/20 | 0,64–0,95 | 417 / 294 |
| Dhalsim | 20/20 | 0,84–1,00 | 361 / 195 |
| Ryu | 0/20 | 0,00–0,16 | 134 / 364 |
| E. Honda | 3/20 | 0,05–0,36 | 275 / 384 |
| Blanka | 7/20 | 0,18–0,57 | 326 / 400 |
| Guile | 3/20 | 0,05–0,36 | 306 / 384 |
| Ken | 2/20 | 0,03–0,30 | 228 / 368 |
| Chun-Li | 2/20 | 0,03–0,30 | 292 / 388 |
| Balrog | 3/20 | 0,05–0,36 | 328 / 422 |
| Vega | 3/20 | 0,05–0,36 | 307 / 380 |
| Sagat | 0/20 | 0,00–0,16 | 185 / 348 |
| M. Bison | 1/20 | 0,01–0,24 | 230 / 360 |

Leitura: o modelo que treinou semanas no Sagat (follow_live) esqueceu quase todos os adversários do meio, que ele já
tinha vencido para chegar lá. A revisão uniforme (25% das largadas espalhadas por igual) não segura o que foi aprendido.

## Fase 5 — curriculum

| Mudança | Hipótese | Medição | Decisão |
|---|---|---|---|
| `campaign.review_weights` (peso por nível na revisão; 0 tira o nível) e `eval_opponents --review-weights` (peso = 1 − vitórias, piso 0,1) | revisão vai para quem ela mais perde, em vez de por igual | testes de unidade (`tests/test_campaign.py`); efeito no treino NOT RUN (experimento abaixo) | EXPERIMENTAL |
| `campaign.target` (treina um nível fixo, acima de follow_live e da fronteira) | permite treinar e medir um adversário sem mexer na live | testes de unidade | EXPERIMENTAL |
| `tools/experiment_game.py` (cópia isolada `sf2tx-*` do jogo, com estados e modelo) | rodar variantes em paralelo sem tocar no jogo da live | usado na montagem do experimento | KEEP |

Experimento planejado e não rodado (o dono mudou a prioridade para o Killer Instinct): três cópias concorrentes
`sf2tx-ctl` (como está), `sf2tx-cur` (review_weights da baseline) e `sf2tx-b512` (minibatch 512), 4 envs cada, 45 min,
`--no-auto-promote`, retomando do segueb, depois `eval_opponents` de cada uma contra a baseline acima.

## F2 — Snes9x direto (núcleo libretro, sem EmuHawk)

stable-retro não tem wheel para Windows; no lugar dele, o núcleo oficial `snes9x_libretro.dll` (buildbot do libretro,
sha256 `66e49aa2…5e951a80`, em `%LOCALAPPDATA%\SnesGym\emu\snes9x\`) carregado por ctypes num processo por ambiente
(`src/snes_gym/retro/`). O host fala o mesmo protocolo 3 da ponte Lua, então env, campanha e treino não mudam; tela
crua (`RAW3`) em vez de PNG, vídeo só no último quadro de cada decisão, sem áudio.

- Ligar: `snes-gym config set --snes9x-core <dll>` e `snes-gym train <jogo> --backend snes9x` (ou `SNES_GYM_BACKEND`).
  Live, watch, preview e avaliação do Rival seguem no EmuHawk.
- Savestates do Snes9x ficam em `states/snes9x/` (formato próprio, com a tela). Campanha e arquivo de células gravam,
  movem e apagam pelo `statefiles.stored`, que aponta para a pasta do emulador em uso. O treino só recusa jogo sem
  as largadas lá (`session.snes9x_blockers`, chamado pelo `train`; ferramentas abrem o núcleo para gravá-las).
  Largadas: KI (11 lutas) e sf2t (Zangief w0/w43/w97/w151 do console ligado, mesma rota e regra do EmuHawk; lutas
  seguintes pela `fight_campaign.py` com `--max-wait 12000`, porque o bônus do carro passa dos 6.000 quadros, e
  `--fresh` com `p1hp > 0`, porque a Chun-Li acerta o Ryu antes do relógio virar 98; 15 largadas, nomes conferidos
  no quadro).
  DKC e SMW ficam com a sessão deles.
- Paridade no sf2t (`retro_parity.py 400 sf2t`): 0 passo com RAM diferente em 1.493 (boot, menu, seleção, luta) parado
  ou com botões sorteados sem direções opostas; com Esquerda+Direita juntas o x do adversário diverge 5 px no passo
  1.208. Nenhuma das 81 ações aperta opostos, então o treino não sente.
- Paridade com o EmuHawk no KI (power-on, intro da live e 300 passos aleatórios na luta, 1.019 decisões): 0 passo com
  sinal da RAM diferente; tela com diferença máxima de 2 em ≤0,3% dos pixels. Dois acertos foram precisos: o Lua do
  EmuHawk só responde no quadro 1 (o host roda um quadro antes do HELLO; sem isso a CPU adversária decidia diferente) e
  o verde de 6 bits do libretro volta a 5 bits antes de expandir.
- Largadas ki-01..04 do Snes9x: ki-01 pela intro e a regra de largada (primeiro quadro em que segurar direita move; mesmos
  sinais e tela da ki-01 do EmuHawk), ki-02..04 por `tools/fight_campaign.py` com `SNES_GYM_BACKEND=snes9x`
  (Sabrewulf, Thunder, Orchid conferidos no quadro).
- Vazão: núcleo cru 1.374 quadros/s por processo; `tools/bench_env.py ki` com a máquina já a 90% (treino EmuHawk de 8
  envs e live no ar): 192 decisões/s com 1 env, 569 com 4, 571 com 8. O treino EmuHawk do KI fazia ~318 decisões/s com 8.
  Só com a live: 1.219 com 8 envs, 1.313 com 12, 1.282 com 16.
- Treino real, 8 envs, médias dos últimos 8 updates (`updates.jsonl`): ki-zero-c (EmuHawk) coleta 25,4 s + update 2,6 s
  = 293 decisões/s; ki-zero-d (Snes9x, retomado do ki-zero-c) 13,0 s + 1,5 s = 563 decisões/s (1,9×; ≈2.250 quadros/s,
  ~38× o tempo real). Live no ar ao mesmo tempo: 60,2 fps, intervalo p99 36 ms. Agora o teto é o laço Python (rede +
  threads do ThreadedVecEnv): a coleta faz 630 decisões/s contra 1.219 do ambiente sozinho. 150× pede ~9.000 quadros/s.

### Onde vai o tempo da coleta (KI, Snes9x direto, live e treino no ar)

- Threads × processos, só o ambiente (ação sorteada, 8 envs, 150 passos, 4 rodadas intercaladas, `vec_ab.py` no
  scratchpad da sessão): mediana 828 × 874 decisões/s (+5%, rodadas de 595 a 1.137). O passo do ambiente quase não
  segura o GIL: SubprocVecEnv não entra (REJEITADO).
- Rede (CNN do KI, obs 12×84×96, CUDA): 4,0 ms por passo do vetor com 8 envs e 4,4 ms com 16. A coleta é ambiente e
  rede em série (6,6 + 4,0 ms com 8 envs ≈ 755/s; medido 630/s com o buffer do SB3); com 16 envs a conta dá
  12,5 + 4,4 ms ≈ 950/s, porque a rede custa quase o mesmo para o dobro de envs.
- Treino real, mesma carga (live no ar e uma campanha da busca rodando), mediana dos updates depois do 2º: ki-zero-e
  com 8 envs 446 decisões/s (coleta 16,7 s + update 1,7 s por 8.192); ki-zero-f com 16 envs 603 decisões/s (24,0 +
  3,2 s por 16.384), 1,35×. Live a 59,6 fps, p99 25 ms. KEEP 16 envs no KI.
- Perfil do passo (1 env, 2.000 passos, `env_profile.py`): 0,85 ms de Python por passo, 73% no interpretador de
  expressões (recompensas, fim, golpes percorrendo a AST a cada passo). Com 16 envs em threads isso é ~10 ms de GIL
  por passo do vetor. `expr.py` passou a montar closures uma vez por expressão (mesmos nós permitidos, sem `eval`):
  0,59 ms por passo. Treino real, mesma carga (LLM de outra sessão com 4,3 núcleos, máquina em 86%): ki-zero-g 512 →
  ki-zero-h 682 decisões/s (+33%). KEEP.
- 24 envs com as expressões novas (ki-zero-i): 728 decisões/s (+7%, dentro do ruído; o update cresce junto, 2,8 s por
  12.288). Live 60,2 fps, p99 24 ms; RAM livre 6 GB. KEEP 24. Teto desta máquina dividida: ~50× o tempo real (15
  decisões/s); 150× pede ~2.250/s, só com os núcleos do LLM livres.
- `--vec processes` (`training/procvec.py` + `training/envworker.py`): cada env é um processo com o núcleo Snes9x
  carregado nele (`retro/local.py`, o mesmo protocolo do host por chamada direta, sem socket) e o próprio ambiente
  (recompensas, observação, campanha); o treino recebe observação, recompensa e info pelo pipe e a tela por memória
  compartilhada. Paridade com o host: 1.500 de 1.500 passos iguais (sinais, recompensa, observação; `local_check.py`).
  Um processo por env em vez de host + thread: mesma contagem de processos, sem torch neles. Treino real KI, 24 envs,
  alternado na mesma hora (LLM de outra sessão, mais um processo pesado de outra sessão, CPU 84–89%, paginando):
  processos 501 (ki-zero-j) → threads 360 (ki-zero-k, 3 reinícios de emulador) → processos 545 (ki-zero-l) decisões/s,
  ~+45%. Live 58,2–59,3 fps nos dois modos, p99 47–48 ms. KEEP processos no KI. O A/B só do ambiente com 8 envs
  (+5%, acima) era com o interpretador de expressões antigo e sem a rede no laço.

## Fases não feitas

- F3 (perfis de CPU/GPU) e varredura 12/16 envs: precisam de máquina livre; com o LLM de outra sessão, as medidas de
  relógio se contradizem.
- F6 (recorrência / outros algoritmos) e painel Training Performance: depois do experimento de curriculum.

## Killer Instinct na arquitetura nova

Configurado já com tudo acima: ponte 3, 6400%, rewind desligado, 8 envs, `updates.jsonl` com tempo de coleta e update.
Preset `configs/games/killer-instinct.json` (procedência da RAM em `notes`). Campanha montada por
`tools/fight_campaign.py` (vence por busca com savestates e grava a largada da luta seguinte no primeiro quadro em que o
P1 obedece). Primeiro run `ki-zero` (do zero, 120 min, 8 envs, gamma 0,995, máquina dividida e com o construtor da
campanha rodando junto): rollout de 8.192 decisões em 21–29 s de coleta + 3,2–4,1 s de update, 291 decisões/s de
relógio nos 5 primeiros updates, todos com as 4 épocas (`approx_kl` 0,003–0,006). Nas 21 primeiras lutas contra o
Jago espelho: 9 vitórias, 10 derrotas, 2 por tempo (`runs/ki-zero/episodes.jsonl`).

Ajustes do KI no mesmo dia, todos com recarga a quente:
- `follow_live`: com as largadas da campanha gravadas de antemão e `advance: "reached"`, a fronteira pulou para a
  4ª luta (Orchid, 0 vitórias em 36) sem a IA vencer a 1ª; agora o treino pratica a luta em que a live está.
- Vitória exige `p1hp > 0`: no quadro em que as duas vidas zeram, o jogo dá GAME OVER, e o treino pagava +80.
- `campaign.between` espera a luta seguinte (vidas cheias) para a live seguir pelas telas do jogo.
- `live.intro`: a live abre do console ligado (logos, menu, seleção do Jago) antes da 1ª luta (`docs/LIVE.md`).

- `live.on_loss` + `live.game_over`: derrota na live passa pelo continue do jogo (Start+Y tocados a cada 8 passos
  durante a contagem) e luta de novo o mesmo adversário; game over vai pelas telas do jogo a uma partida nova, sem
  savestate, e a fase sai do adversário na tela (`p2char`). Detalhe em `docs/LIVE.md`. O treino segue voltando estado.

### Ajuste de velocidade de aprendizado (ki-zero → ki-zero-b)

Medido no `ki-zero` (904.136 passos, 64 min, 235,7 decisões/s, 31 reinícios de emulador por timeout do Lua com a CPU
em 85–87%, `llama-server` de outra sessão no topo):

| Medida (por 100 lutas) | 0–100 | 200–300 | 300–400 | 400–500 | 500–600 |
|---|---|---|---|---|---|
| Vitórias contra o Jago | 15/35 | 51/100 | 54/100 | 46/77 | 16/38 |
| Dano causado (termo `hit`) | 80 | 113 | 113 | 115 | 100 |
| Dano sofrido (termo `hurt`) | −117 | −111 | −113 | −108 | −113 |

- Entropia da política em 3,74 com 63 ações (máximo ln 63 = 4,14): depois de 880 mil passos ela ainda joga quase ao
  acaso, e contra o Jago parou em ~50% por 450 mil passos. `--ent-coef` 0,01 → 0,005, retomando do `model.zip` (run
  `ki-zero-b`, 120 min, 8 envs, gamma 0,995).
- O dano causado subiu 80 → 115 e o sofrido não caiu nada no run inteiro: peso do golpe sofrido 0,5 → 0,6 por ponto
  de vida (recarga a quente, `reward_revision` nova). Pior caso parado: −144 (golpes) −20 (barra) −40 (derrota) −7
  (tempo), abaixo da derrota que lutou.
- Mais envs não entram: a CPU já está cheia e os timeouts do Lua crescem com carga.

- Pedido do dono "bonificação melhor para usar os golpes aprendidos": termo `special_hit`, dano causado enquanto o
  estado do P1 (0x06C3) está num especial paga +1 por ponto, além do 0,5 do golpe comum (3× no total). Medido antes:
  o dano do especial cai dentro do estado do golpe (Endokuken passo 6 de 14, Wind Kick 4 de 12, Tiger Fury 2 de 21).
  Só acerto paga (apertar no vazio não), e o teto é o dano da luta. Entrou a quente no `ki-zero-b` aos 1.010.616 passos.

- Pedido do dono "quanto mais combos, mais pontos": termo novo `chain` no motor (`reward.py`). Golpe que acerta até
  4 passos depois do anterior paga 5 × (tamanho da sequência − 1), com teto de 8 por golpe. A janela foi medida com a
  política de 05/12 13h (`artifacts/route/ki/combo2`, 4.000 passos, 74 golpes): nenhum golpe seguido sai com menos de 4
  passos, e o contador de combo do jogo (0x0DE4) chega a 2 em intervalos de 4. Entrou no run `ki-zero-c`, retomado
  do `ki-zero-b`, porque o código antigo não conhecia o tipo.

Resultado (PEND-053, fechada): KEEP do `ent_coef` 0,005, `special_hit` e `combo` (especial em 0 → 47% das lutas, combo
0 → 16 por luta, entropia 3,7 → 3,0); REVERT do golpe sofrido 0,6 → 0,5, porque não baixou o dano sofrido contra o
Jago (223 → 217 hp por luta, vitória 53% → 53%).

### Golpe no vento e chegar perto (ki-zero-d, `reward_revision` 2)

Pedido do dono "fica batendo no vento sem punição, precisa querer chegar perto". Sonda com o checkpoint 2.401.872
(12 lutas, 15.214 passos, Snes9x direto): 95% dos passos com botão de ataque, 38% do tempo a 120 px ou mais do
adversário, onde ataque acerta 1,7% (120–160 px) e 0% acima; os acertos ficam a 24–82 px (p5–p95).

- `approach` (delta, −0,02): potencial pela distância `min(|p2x − p1x|, 240)`. Chegar perto paga, afastar cobra o
  mesmo: ir e voltar não rende.
- `whiff_far` (miss, −0,008): ataque a mais de 110 px sem acerto em 20 passos. Teto 0,008 × 4.000 passos = 32,
  abaixo da derrota (40).

| Por adversário (`episodes.jsonl`) | Antes (400 lutas) | Depois (252 lutas) |
|---|---|---|
| Jago: vitória / dano sofrido por luta | 49% / −132 | 53% / −106 |
| Sabrewulf: vitória / dano sofrido | 60% / −133 | 66% / −99 |

Golpe no vento custa −3,0 a −3,2 por luta e o potencial de aproximação rende +4,1 a +4,4: KEEP.

### Parede, distância, vento e apanhar seguido (ki-zero-f, 05/12 15h20)

Pedido do dono "fica colado nas paredes e batendo no nada; perto ganha, longe muito tempo perde, chutou o nada perde,
apanhou várias vezes perde". Sonda do checkpoint 3.679.720 (uma luta por fase, 9.771 passos): 31% do tempo com
`p1x <= 290` (a parede da esquerda é 271 em todos os cenários medidos andando; a da direita só passou de 1.000 no
Eyedol, 1.008), trechos acima de 110 px com mediana 23 e máximo 241 passos, ataque em 98% dos passos; acerto 15% até
80 px, 5% de 80 a 110 px e 0,2–1,4% acima.

| Termo | Tipo | Peso | Quando |
|---|---|---|---|
| `close` | step | +0,004 | até 80 px, os dois vivos |
| `far_long` | miss | −0,005 | passo acima de 110 px que não chega a 80 px em 40 passos |
| `cornered` | step | −0,003 | `p1x <= 290` ou `>= 1000` |
| `whiff_far` | miss | −0,008 → −0,01 | ataque acima de 90 px (era 110) sem acerto em 20 passos |
| `hurt_chain` | chain | −2 | golpes sofridos com até 6 passos entre si: −2 × (sequência − 1) |

Pior caso dos custos por passo somados ~92 por luta, abaixo do custo de perder (golpes 120 + barra 20 + derrota 40).
Primeira luta com os termos: `close` +2,8, `far_long` −0,5, `cornered` −0,4, `whiff_far` −3,9, `hurt_chain` −14.

Medida depois de ~45 min (checkpoint 5.413.768 de ki-zero-i, mesma sonda, `kipos_cmp.py`): parede 31,2 → 38,5%,
acima de 110 px 44,2 → 42,2%, até 80 px 37,8 → 39,8%, ataque 97,7 → 98,0%, dano causado por 100 passos 11,6 → 14,0,
sofrido 23,9 → 24,2. A parede por luta oscila demais com uma luta só (Thunder 5 → 61%, Fulgore 80 → 37%). Vitórias
no treino por adversário não caíram: Jago 62% (ki-zero-f, 444 lutas) → 72% (ki-zero-i, 350), Sabrewulf 72 → 66%
(94 e 109 lutas), Thunder 2 → 6%. KEEP os cinco termos. O `cornered` custa só ~1,1 por luta e não move a política,
mas já está no teto: parado 4.000 passos na parede dá tempo −20 + `cornered` −12 = −32, abaixo da derrota (−40).

### Soco no ar: botão apertado sem sentido (ki-zero-i, 05/12)

Pedido do dono "ainda fica dando soco no ar; penalidade por apertar botões sem sentido". Mesma sonda (checkpoint
5.413.768, 10.716 passos): ataque em 97–98% dos passos em toda distância; sequências de passos com ataque com mediana 24
e máximo 560; ações mais usadas "agacha esq A" (30%) e "pula esq A" (17%). Acerto em até 5 passos por ataque: 19% até
40 px, 12% de 40 a 80, 5% de 80 a 110, 0,6–0,7% acima. O `whiff_far` custava ~4 por luta, contra ~75 dos acertos.
54 das 63 ações têm botão de ataque, então apertar é o padrão de uma política quase uniforme.

| Termo | Tipo | Peso | Quando |
|---|---|---|---|
| `whiff_far` | miss | −0,01 → −0,02 | ataque acima de 90 px sem acerto em 20 passos |
| `whiff` | miss | −0,006 (novo) | ataque em qualquer distância sem acerto em 20 passos; um acerto limpa as pendentes |

Pior caso por passo somado 156 por luta (tempo 20, `far_long` 20, `cornered` 12, `whiff_far` 80, `whiff` 24), abaixo
do custo de perder (180); não apertar não custa nada nos dois. Só nomes que já existiam: treino e live recarregaram a
quente (primeiras lutas: `whiff` −0,8 a −1,1, `whiff_far` −6 a −8).

Medida (checkpoint 8.582.992, ~600 lutas de treino depois): ataque 98,0 → 92,9%, acima de 110 px 97,8 → 91,8%, dano
causado por 100 passos 14,0 → 12,9; vitória contra o Jago 63% (634 lutas) → 39% (304). Escolha do dono: `whiff_far`
volta a −0,01 e o `whiff` (−0,006) fica; pior caso somado 116 por luta. Nova medida: PEND-055.

### Apanhando: golpe sofrido mais caro (ki-zero-l, 05/12)

Dano causado 12,9 × sofrido 25,3 por 100 passos; perto (até 80 px) ela recua em 0,1% dos passos. Teste forçando
recuar perto (`ki_block_probe.py`, 2 lutas por fase, checkpoint 8.582.992): dano sofrido nos 4 passos seguintes 2,24
com a política (n = 1.677), 1,57 recuando (n = 235), 1,84 agachando para trás (n = 187). `hurt` 0,5 → 0,6 por ponto de
vida: apanhar custa mais do que acertar rende. Não é custo por passo parado; a derrota fica mais cara (golpes 144).
Medida junto com o alívio do `whiff_far`: PEND-055.

### Soco no vento de novo: `whiff` mais caro (ki-zero-l, 05/12 18h38)

O dono ainda vê golpe no vento. `whiff` −0,006 → −0,01 (ataque sem acerto em 20 passos, qualquer distância); o
`whiff_far` fica em −0,01. Pior caso por passo somado 132 por luta (tempo 20, `far_long` 20, `cornered` 12,
`whiff_far` 40, `whiff` 40), abaixo do custo de perder (golpes 144 + barra 20 + derrota 40); não apertar segue sem
custo. Treino e live recarregaram a quente (`reward-changes.jsonl` dos dois). Medida: PEND-055.

### Combo exponencial (05/12 18h51)

Pedido do dono: bônus maior por combo, exponencial a cada golpe a mais. O `chain` ganhou `growth`: com ele, o 2º golpe
da sequência paga 1 × peso e cada golpe seguinte multiplica o anterior por `growth`, até `CHAIN_GROWTH_CAP` (32) ×
peso por golpe; sem ele, continua linear (2º 1, 3º 2, ... até 8). KI: peso 5 → 10, `growth` 2: 2 golpes +10, 3 +30,
4 +70, 5 +150, teto 320 por golpe a partir do 7º. Antes (ki-zero-l, últimas 500 lutas): combo 7,7 por luta em
média, máximo 145, quase só sequência de 2. O bônus só sai com dano e fica limitado pela vida do adversário; não mexe
no pior caso de ficar parado. Campo novo: processo antigo ignora `growth` e recarrega só o peso; o treino reiniciou
para valer (ki-zero-m). Medida: PEND-055.

### Auditoria da recompensa do KI (05/12 19h15)

Pergunta do dono: a recompensa está registrando certo? `ki_reward_audit.py` joga uma luta por fase (11) com o
checkpoint 10.361.416 do ki-zero-m no Snes9x direto e grava sinais e termos de cada passo; `ki_audit_check.py`
recalcula pela RAM.

| Termo | Esperado pela RAM | Pago |
|---|---|---|
| `hit` (0,5 por ponto) | 1.399 de dano causado → 699,5 | 699,5 |
| `hurt` (0,6 por ponto) | 2.601 de dano sofrido → −1.560,6 | −1.560,6 |
| `bar_won` / `bar_lost` | 6 barras tiradas / 11 perdidas | 180 / −220 |
| `win` / `loss` / `finish` | 1 vitória (Jago, com finalização) / 10 derrotas | 80 / −400 / 10 |

Na troca de barra a vida lida no passo é 0 antes de voltar a 120, então o último golpe de cada barra conta. O
combo exponencial paga (160 numa luta com sequência de 5). O que não estava certo era o peso: ataque em 94,5% dos
passos vivos e 74% das tentativas sem acerto, mas o `whiff` custava ~6,5 por luta contra ~64 de `hit`; apertar sem
parar compensava. `whiff` −0,01 → −0,03. Não apertar não custa nada, então ficar parado segue abaixo da derrota.
`hurt_chain` (−502 nas 11 lutas, um terço do `hurt`) fica: pedido do dono contra apanhar seguido. Medida: PEND-055.

### Apanhando: trocar golpe dava lucro (05/12 19h43)

Nas mesmas 11 lutas, cada ponto de dano causado rendia 0,85 (`hit` 699,5 + `special_hit` 237 + `combo` 250 sobre
1.399) e cada ponto sofrido custava 0,79 (`hurt` 1.560,6 + `hurt_chain` 502 sobre 2.601): trocar golpe compensava, e o
combo exponencial aumentou o ganho. `hurt` 0,6 → 0,9: custo por ponto sofrido 1,09. Perder custa 276 (golpes 216 +
barra 20 + derrota 40); o pior caso de ficar parado fica em 52 (tempo 20, `far_long` 20, `cornered` 12), porque os termos
de botão não pagam sem apertar. A quente no treino e na live. Medida: PEND-055.

### Pulando demais (05/12 19h50)

11 lutas com o checkpoint 11.461.240 do ki-zero-m: cima em 31,9% dos passos vivos (sequências com mediana 1 e máximo
16). Nos 6 passos seguintes, pulando ela causa 0,74 e sofre 1,71 de dano; no chão causa 0,96 e sofre 1,79: o pulo
ataca 23% pior e não protege. Termo novo `jump`: −0,02 por passo apertando cima com os dois vivos (~ −6 por luta no
ritmo atual). Não apertar não custa nada; o pior caso de ficar parado segue 52. Nome novo no fim de `rewards`: treino
e live recarregaram a quente. Medida: PEND-055.

### Canto: paredes por cenário (05/12 20h03)

A regra `p1x <= 290 ou >= 1000` supunha as mesmas paredes em todo cenário e pegava 4,3% dos passos. Paredes medidas
pelos x em que o P1 fica travado por muitos passos (11 lutas do checkpoint 11.661.208, `ki_reward_audit.py`) e andando
esquerda/direita da largada de cada fase (`ki_walls.py`):

| Adversário (p2char) | Esquerda | Direita |
|---|---|---|
| Jago 0, T.J. Combo 1, Fulgore 5, Sabrewulf 7, Riptor 9 | 271/272 | 751 (859 passos travado contra o Jago) |
| Spinal 2, Cinder 6, Orchid 8 | 387/388–403 | 891 |
| Glacius 4 | 272 | 879/880 |
| Eyedol 10 | 271 | 1.008 |
| Thunder 3 | 272 | não confirmada (sem canto à direita) |

Canto = até 18 px da parede: 39,1% dos passos vivos. No canto ela sofre 1,28 de dano em 6 passos contra 1,89 fora e
causa 0,96 contra 1,07: com `hurt` 0,9, esconder no canto compensava, e −0,003 não pesava. `cornered` −0,003 → −0,04.
Pior caso de ficar parado 200 por luta (tempo 0,005 + `far_long` 0,005 + `cornered` 0,04 por passo, 4.000 passos),
abaixo do custo de perder (276). `kipos_cmp.py` mede o canto por cenário (kipos3: 27,5%) e o pulo (31,8%).

### Danger: a vitória só vale quando o adversário cai

Quando a última barra zera, o KI abre a janela "Danger" (tela vermelha, ~47 passos): um golpe derruba
(finalização), senão o adversário cai sozinho ou volta com 1 de vida e a luta segue. A regra antiga (`p2hp == 0`)
dava vitória no começo da janela: a campanha montada pela busca gravou uma "vitória" contra o T.J. Combo que ele
virou, e o treino pagava +80 sem a IA aprender a finalizar.

- Sinais: `p2danger` 0x0E08 e `p1danger` 0x0E04 (1 na janela; o do P1 também pisca no atordoamento, por isso só vale
  com a vida em 0) e `danger_left` 0x10C8 (quadros restantes, 190 → 0). Conferidos no quadro: Glacius caindo,
  T.J. Combo voltando, Glacius e T.J. Combo com o Jago batendo na janela, derrotas para o Thunder e o Sabrewulf.
- Fim: vitória quando o Danger do P2 acaba com `p2hp` 0; derrota quando o do P1 acaba com `p1hp` 0; troca de luta sem
  Danger visto fica como reserva. Medido nos estados reais (`ki_end_check.py`): Glacius parado → vitória no passo 57;
  batendo → vitória no 22; T.J. Combo parado → volta e a luta acaba em derrota (passo 188); batendo → vitória no 22.
- `finish` (step, +10): o Danger do P2 acaba com `danger_left` ainda acima de 0 (o golpe derrubou antes do tempo).
  A live registra o mesmo como golpe `Finalização` (`kind: "finisher"`, que acerta no próprio passo).
