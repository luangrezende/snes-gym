# Pendências

## Abertas

### PEND-037 — DKC: treino parado pelo dono com o Coral ainda travado e a Jungle do fim caindo
- Prioridade: P2
- Categoria: treino
- Data: 2026-12-03
- Local: %LOCALAPPDATA%/SnesGym/runs/dkc-aovivo-20261203-1541-arquivo3 (model.zip 16:17), configs/games/donkey-kong-country.json
- Problema: o dono parou tudo às 16:18 ("depois vemos isso"). O Coral segue preso em x 1792 depois de ~70 mil tentativas: o arquivo de células saturou em 44 células sem nenhuma novidade, e as mortes do canto de cima são a lula roxa (Squidge) num beco encostado na parede (scratchpad canto/*.png). A Jungle perto do fim caiu de 24/24 (15:53) para 0/31 (16:15) e "perdeu Kong" subiu de 5% para 19%, sem causa achada (o corte de subida da R95 foi revertido na R97).
- Impacto: a IA não passa da fase 4 e pode estar esquecendo o fim da Jungle
- Evidência: ajustes.log R89–R98 no scratchpad da sessão; episodes.jsonl do arquivo3
- Origem: sessão snes-gym 03/12
- Como fechar: retomar do model.zip do arquivo3 com o dono escolhendo o próximo passo para o Coral; antes, medir a Jungle do fim (largada jungle-hijinx-fim) com o modelo de 15:53 e o de 16:17 e ver se a queda é da rede ou da amostra; aceite: Jungle do fim de volta a ~60%+
- Medido 2026-12-05 (mesma largada, mesmos seeds, 20 tentativas, 1 emulador; `jungle_end_eval.py` no scratchpad da sessão 6c): Jungle do fim 15:52 (`model_18884848`) 19/20, 15:54 9/20, 16:05 2/20, 16:16 2/20, final 1/20, então a queda é da rede e começou antes do único ajuste do período (climb 0,05 → 0,01 às 16:05). Do começo de cada fase, 15:52 × final: Jungle 0/20 nos dois (mediana 1.700 × 1.600 px), Ropey 499 × 848 px, Coral 205 × 40 px; Reptile não medida (timeout do Lua com a CPU cheia).
- Decisão do dono 2026-12-05: retomar do `checkpoints/model_18884848_steps.zip` (15:52) quando o treino e a live do KI pararem; para o Coral, gravar largadas depois do muro (`tools/goal_search.py dkc <states>/dkc-coral-capers-auto1792-up1250.State --goal "x > 2200" --fail "lives < lives_prev" --save <states>/dkc-coral-capers-alem-muro.State`) e pô-las na fase Coral Capers antes de retomar.
- Estado 2026-12-08 (aberta, depende do dono): o `model_18884848_steps.zip` escolhido não existe mais; as pastas `checkpoints` de todos os runs foram podadas em 07/12 15:33 (limpeza de disco), ficando só o último de cada run, e nenhum código do snes-gym apaga checkpoint. Jungle do fim medida de novo (mesma largada, seeds 0–19, 1 emulador, `jungle_end_eval.py`): `arquivo2/model.zip` (15:41, de onde o arquivo3 partiu) 14/20, mediana 911 px; `arquivo2/checkpoints/model_18558028` 9/20; `arquivo3/model.zip` 1/20 (igual a 05/12); Rival `champion.zip` 0/20. A mistura do treino não mudou na queda: Coral 67% dos passos e revisão 33% em toda janela de 8 min do arquivo3, então a perda é deriva da rede com o Coral dominando o lote (clip_fraction 0,37–0,53 com clip 0,1), não troca de amostra. `tools/goal_search.py` quebrava com `--fail "lives < lives_prev"` (sem `_prev`); corrigido com teste (`tests/test_goal_search.py`). A busca partindo de `auto1792-up1250` não sai de x 1792 em 140 rodadas só com `--progress x`; com `--progress "x - y"` de `auto2000-up1503`, 600 rodadas sem chegada (x fica em 1792, y oscila 9665–9683); nenhum estado gravado. Para fechar: o dono escolhe de onde retomar (sugestão: `arquivo2/model.zip`, único sobrevivente acima de 60% na Jungle do fim) e como passar o muro do Coral (rota manual com `tools/route.py` ou largada gravada à mão depois do muro), então retomar e medir a Jungle do fim; aceite segue ~60%+ e Coral passando de x 1792.

### PEND-040 — SMW: o primeiro treino aprendeu a esperar o tempo acabar
- Prioridade: P2
- Categoria: treino
- Data: 2026-12-04
- Local: configs/games/super-mario-world.json (rewards); %LOCALAPPDATA%/SnesGym/runs/smw-yi1-zero
- Problema: 860 mil passos, 3.494 tentativas, nenhuma chegada. Até a tentativa ~1.744 a mediana era ~390 px e o máximo 3.513 px; depois o desfecho "tempo esgotado" passou a dominar (316 de 436 num bloco) e a mediana caiu para ~290 px, antes do primeiro Koopa. Esperar custa "Parado" −0,1 por passo depois de 50 mais o fim por tempo −30 (≈ −50), perto da morte (−60), e o avanço até o Koopa paga pouco (~0,1 × 90 px).
- Impacto: a IA não passa da YI1 e a live mostra o Mario parado
- Evidência: episodes.jsonl do smw-yi1-zero (blocos de 436 tentativas: timeout 0 → 3 → 0 → 5 → 50 → 316 → 291 → 282); promotion.jsonl: candidatos de 700–850 mil passos com 291–308 px; Rival v3 (150 mil passos) 403 px
- Solução sugerida: aplicar a regra "esconder ≈ morrer < avançar" do DKC: pagar a chegada até o Koopa e o pulo sobre ele (avanço mais alto no começo ou marco a cada 100 px), sem castigar mais o tempo esgotado; largadas no meio da fase (`checkpoint_every`) para o começo não ser a única prática. Treinar do zero com a config nova
- Origem: sessão snes-gym 03/12
- Como fechar: treino novo em que "tempo esgotado" fica abaixo de 10% das tentativas e a mediana passa de 1.000 px; aceite final: Rival termina a YI1
- Estado 2026-12-05: saldo medido no episodes.jsonl do smw-yi1-zero (3.494 tentativas): esconder até o tempo acabar rendia −34 em média (mediana 286 px) e tentar e morrer perto do Koopa −57 (200–400 px) a −49 (400–600 px), porque a morte repetida no mesmo ponto pesa −88,6 em média; só morrer depois de ~800 px empatava. Config aplicada no preset e no game.json de dados, como no DKC: `timeout` −30 → −90 (≈ morte repetida) e campanha de uma fase com largadas a cada 400 px (`checkpoint_every`, `focus_share` 0,5, `death_share` 0,4); `snes-gym game check smw` ready. Falta o treino do zero com a config nova (CPU ocupada pelo treino do KI); aceite segue o mesmo.
- Decisão do dono 2026-12-05: treinar quando o treino e a live do KI pararem (8+ emuladores): `uv run snes-gym train smw --minutes 120 --tag yi1-saldo` do zero; aceite segue o mesmo.
- Estado 2026-12-08 (aberta: falta treino para a mediana e o Rival): o `timeout` −90 não bastou. O run `smw-yi1-saldo` (do zero, 8 emuladores) voltou a esperar em 12 min: da largada, timeout 0 → 32 por 100 tentativas e mediana 368 → 295 px, embora o tempo esgotado rendesse −104 contra −82 da morte. Causa: o fim por tempo chega 250–340 passos depois e, com γ 0,99, pesa ~5% no momento da escolha; esperar custava só o "Parado" (−0,1 depois de 50 passos), ≈ −13,6 descontado contra −60 de morrer. Correção no preset e no game.json de dados: "Parado" começa em 30 passos e pesa −1,0 (esperar ≈ −74,9 descontado); teste `tests/test_reward.py::test_smw_preset_waiting_at_the_first_koopa_is_worth_no_more_than_dying_there` falha com o valor antigo e passa com o novo. Treino do zero `smw-yi1-parado` (120 min, 8 emuladores, 3,89 M passos): tempo esgotado 67% (smw-yi1-zero, últimas 1.000) → 0–1%; da largada, mediana 316 px, máximo 4.808 px e a primeira chegada; Rival promovido v3 403 px → v7 3.389 px. O que segura agora é o inimigo de x ≈ 320–430 (mortes em 300–320 px de progresso; pular nos primeiros quadros da `smw-yi1-auto404` mata, andar passa). Como fechar: continuar o treino (`uv run snes-gym train smw --minutes 120 --envs 8 --resume champion --tag yi1-parado2`) até a mediana da largada passar de 1.000 px; aceite final segue o Rival terminar a YI1.

### PEND-049 — sf2t: experimento de curriculum (review_weights × controle × minibatch 512) não rodado
- Prioridade: P3
- Categoria: treino
- Data: 2026-12-05
- Local: tools/experiment_game.py, tools/eval_opponents.py, docs/TRAINING-OPTIMIZATION.md (Fase 5)
- Problema: `campaign.review_weights` e `campaign.target` estão implementados e testados, mas o efeito no treino não foi medido; o dono trocou a prioridade para o Killer Instinct
- Impacto: o modelo segueb esqueceu quase todos os adversários do meio (Ryu 0/20, Ken 2/20, Sagat 0/20) e a revisão ponderada segue EXPERIMENTAL
- Evidência: artifacts/bench/eval-segueb-sample.json (20 lutas × 12 adversários, Wilson 95%)
- Origem: missão de otimização do treino 05/12
- Como fechar: cópias sf2tx-ctl / sf2tx-cur / sf2tx-b512, 4 envs cada, 45 min, `--no-auto-promote`, retomando do segueb; `eval_opponents` de cada uma; KEEP/REVERT no relatório
- Decisão do dono 2026-12-05: rodar quando o treino e a live do KI pararem (CPU em 97% com 50 núcleos Snes9x do KI). Viável no Snes9x direto: o sf2t tem as 12 largadas em states/snes9x. Roteiro: `tools/experiment_game.py sf2t sf2tx-ctl`, `sf2tx-cur` (pesos 1 − vitórias da eval-segueb-sample.json, piso 0,1: por `--set campaign.review_weights=...` ou `tools/eval_opponents.py sf2tx-cur <segueb model.zip> --review-weights`, que grava no game.json da cópia) e `sf2tx-b512`; `snes-gym train <cópia> --minutes 45 --envs 4 --backend snes9x --no-auto-promote --resume <runs/sf2t-segueb/model.zip>` (b512 com `--batch-size 512`), as três juntas; depois `tools/eval_opponents.py <cópia> <model.zip> --fights 20 --out artifacts/bench/eval-<cópia>.json` e KEEP/REVERT na Fase 5

### PEND-055 — KI: medir os ajustes de recompensa de 05/12 com a sonda (KEEP/REVERT)
- Prioridade: P2
- Categoria: treino
- Data: 2026-12-05
- Local: configs/games/killer-instinct.json (rewards: whiff −0,03, whiff_far −0,01, hurt 0,9, jump −0,02, cornered −0,04 por cenário, combo exponencial peso 10); scripts em `%LOCALAPPDATA%\SnesGym\reports\ki-probe`
- Problema: soco no ar, pulo demais, apanhar e ficar no canto; os termos entraram a quente em 05/12 (16h58–20h03), um por pedido do dono, e nenhum teve medida pareada: a sonda das 19h50 caiu por timeout do Lua e o dono encerrou treino e live às 20h20 (ki-zero-m, model.zip das 20h09, 11.830.720 passos)
- Impacto: sem a medida não se sabe se a IA deixou de socar o vento e de apanhar sem a vitória contra o Jago cair
- Evidência (linha de base): ki-zero-l (checkpoint 8.582.992, 18h20): ataque 98,0 → 92,9 %, ataque acima de 110 px 97,8 → 91,8 %, parede 38,5 → 14,3 %, dano sofrido por 100 passos 24,2 → 25,3, vitória no treino contra o Jago 63 % → 39 % (pode ser transitório); auditoria do ki-zero-m (10.361.416, 19h15): ataque 94,5 %, 74 % sem acerto; cima em 31,9 % dos passos; canto por cenário 27,5 % e pulo 31,8 % em kipos3
- Origem: pedido do dono 05/12 ~16h55
- Como fechar: o último checkpoint do ki-zero-m tem só ~6 min dos pesos finais (último ajuste 20h03): retomar ~1 h de treino e então `.venv/Scripts/python.exe -I %LOCALAPPDATA%/SnesGym/reports/ki-probe/ki_pos_probe.py <checkpoint mais novo do ki-zero-m> kipos5.npz` e `kipos_cmp.py kipos3.npz kipos5.npz`; vitórias por adversário com `tools/eval_opponents.py`. Aceite único (kipos5 contra kipos3): ataque abaixo de 94,5 %, canto por cenário, pulo e dano sofrido por 100 passos (abaixo de 25,5) caem, combos de 3+ golpes sobem e a vitória contra o Jago não cai (referência 63 % no treino); se cair, aliviar o termo que a derrubou

### PEND-020 — DKC: outras salas bônus e outros animais
- Prioridade: P4
- Categoria: funcionalidade
- Data: 2026-12-02
- Local: configs/games/donkey-kong-country.json
- Problema: O dono quer bônus por explorar a fase e pegar tudo. Feito: letras K/O/N/G e palavra KONG completa (0x057F, verificadas), Rambi com o DK (`animal` 0x0E67; o 0x12B7 era falso positivo na Ropey) e a sala bônus que o Rambi abre (`bonus` 0x0032). Falta: conferir `bonus` nas outras salas bônus e `animal` com o Diddy montado e com Enguarde/Winky/Expresso. Altura do Kong feita em 02/12 (`y` 0x1AF3, prêmio record "Subida").
- Impacto: outra sala bônus ou outro animal pode usar outro byte e não pagar (falso negativo; não paga errado)
- Evidência: scratchpad dk_jump.py/dkjump (K no passo 107), dk_reward_check2.py; dk_tour.py: letra O no ar no passo 282, não coletada. 03/12: o dono viu a live pegar o Enguarde na Coral (caixote no fundo do poço) e `animal` não pagou em 504 tentativas do treino nem em 300 da live; candidatos 0x0E65/0x0E69/0x0E6B (slot 0/2/3 da mesma tabela) ficaram 0 em 58 tentativas da política em emulador à parte e em 2731 amostras do emulador 1 do treino, porque nenhuma montou o Enguarde
- Solução sugerida: Largadas antes de cada sala bônus e de cada animal das fases da campanha, diff da WRAM nesses passos; aceite: GameEnv paga nos passos certos e 0 nas fases sem o evento
- Origem: sessão snes-gym 02/12
- Como fechar: savestate com o Diddy ou o DK montado no Enguarde (gravar na live quando acontecer, ou roteiro de botões a partir de uma largada do poço só para conferir) e ler 0x0E65..0x0E6B; aceite: um byte muda ao montar e volta ao desmontar, conferido no quadro
- Andamento (02/12 20h10): nos 3 últimos treinos `bonus` pagou só na Jungle Hijinx (33×) e `animal` nenhuma vez fora dela; Pega Kong pagou 4× na Coral (barril do DK, sinal 0x0579). As outras salas e animais ficam em fases que a IA ainda não alcança ou não explora; conferir quando aparecerem no episodes.jsonl (termo zerado onde o quadro mostra o evento)

### PEND-023 — DKC: conferir largadas e fim das fases 3 e 4 da campanha
- Prioridade: P3
- Categoria: funcionalidade
- Data: 2026-12-02
- Local: configs/games/donkey-kong-country.json (campaign), states/dkc-reptile-rumble.State
- Problema: A largada da Reptile Rumble e da Coral Capers é gravada sozinha quando um emulador termina a fase anterior (record_next_level). Duas gravações falsas já aconteceram (fim falso ao entrar pelo mapa; corrigido no reward.py). O fim por cleared >= 16 só foi conferido na Jungle Hijinx; Coral Capers é na água (Enguarde) e pode marcar diferente.
- Impacto: Largada errada faz o treino praticar a fase errada; fim que não dispara deixa a IA presa na fase
- Evidência: scratchpad look/reptile-falso.State e look2/reptile-falso2.State (eram a Ropey, x 6161/6168); campaign.jsonl do run registra next_level
- Solução sugerida: Quando campaign.jsonl mostrar next_level para a Reptile/Coral, abrir o quadro do state (dk_look.py) e conferir que é a fase certa; na primeira vitória de cada fase, conferir cleared >= 16 no quadro da placa EXIT. Aceite: quadro da fase certa e fim só na saída
- Origem: sessão snes-gym 02/12
- Estado 2026-12-02 19h: largadas da Reptile Rumble (17:07) e da Coral Capers (17:16) conferidas pelo quadro; a falsa da Reptile está renomeada como inválida. Falta só o fim da Coral (cleared >= 16 na primeira vitória dela, quadro da placa) e a largada da Barrel Cannon Canyon que essa vitória grava.
- Estado 2026-12-02 22h: o topo do poço da Coral (x 1770, y 9729) não é a saída: cleared vai 1→9 (bit 3 = morte) com as vidas intactas e o jogo volta ao mapa no nó da Coral; uma regra de fim por bit 3 virou fim falso e foi revertida em 3 min, sem largada falsa gravada. Do mapa depois da Coral, o `between` (espera, B) entra de novo na Coral e o `enter_check` aprovaria (anda 304): a fase 5 precisa de `levels[4].enter` com o caminho no mapa (Direita/Cima/Baixo não andam ali; Esquerda vai à Reptile), só descobrível com a primeira vitória real. Evidência: scratchpad dk_top.py, dk_next.py, dk_mapdir2.py, next-look/mapa-apos-coral.State; explorador go-explore (explore-coral, explore-top) sem cleared >= 16. Reconferido: depois do evento do topo e depois de uma morte por inimigo o mapa fica igual (nenhuma direção abre caminho novo; Esquerda vai à Reptile nos dois), então o topo não é a saída. Explorador saindo das células do topo (885 rodadas, 158 células) ficou em x 0–1792, y 9682–10785 sem cleared >= 16: a saída não está ao alcance de ações aleatórias, fica para a IA achar. As mortes que a prendiam no topo eram de um inimigo roxo que sumia na percepção cinza; o DKC passou para cor (scratchpad death-obs/ep0.png mostra o cinza). Trava feita: o record_next_level descarta (`"result": "same_level"`) a entrada que larga no mesmo progresso do começo da fase que acabou (no emulador, a reentrada cai em x 0, y 10729, igual à largada da Coral; as outras largam em 84, 5954 e 266); vale a partir do próximo treino iniciado. Fechar: na primeira vitória da Coral (cleared >= 16 no campaign.jsonl), conferir o quadro da placa e gravar o `enter` da Barrel Cannon Canyon pelo mapa antes de deixar o record_next_level gravar.
- Estado 2026-12-07: segue aberta. Nenhum `campaign.jsonl` (runs e live/dkc) tem `next_level` saindo da Coral; a última entrada é Reptile → Coral. O treino do DKC está parado pelo dono com a Coral travada (PEND-037), então o fim da fase 4 só se confere quando ele retomar o treino.

### PEND-041 — SMW: campanha YI2 → YI3 → YI4
- Prioridade: P3
- Categoria: funcionalidade
- Data: 2026-12-04
- Local: configs/games/super-mario-world.json (campaign); %LOCALAPPDATA%/SnesGym/games/smw/states
- Problema: para a live passar fase a fase falta a campanha. Feito: largadas `smw-yi2.State` (level 42) e `smw-yi3.State` (level 39, gravada pelo caminho do mapa a partir da chegada da YI2), as duas carregam e andam; a chegada da YI2 dá `goal` 251 em x ~4827. Da YI1 o mapa leva à Yellow Switch Palace (fora da rota), por isso a campanha começa na YI2.
- Impacto: live e treino ficam presos à fase única
- Evidência: notes do preset; tools/route.py carregando smw-yi3.State (level 39, x 16 → 307 correndo)
- Solução sugerida: `campaign.levels` YI2, YI3, YI4 com `between` [nada 300 passos, B 1 passo, nada 50 passos] (1.200 quadros até o mapa parar na fase seguinte, conferido de YI2 para YI3); `tools/goal_search.py` na YI3 para conferir a chegada e gravar a largada da YI4 pelo mesmo caminho; `enter_check` Right para descartar entrada parada
- Origem: sessão snes-gym 03/12
- Como fechar: live entra sozinha da YI2 na YI3 depois de uma chegada; aceite: `campaign.jsonl` com `next_level` e a largada da YI4 gravada
- Estado 2026-12-05 (sessão 6c): a campanha da PEND-040 já existe com a YI1 como fase única. Ordem decidida pelo dono: fazer quando o KI parar. Passos: `tools/goal_search.py smw <states>/smw-yi1.State --goal "goal > 0" --fail "anim == 9" --save yi1-fim.State` e `tools/route.py` dali até a YI2 pelo mapa (o Mario anda sozinho até a Yellow Switch Palace) para o `enter` da YI2; o mesmo da YI3 para gravar `smw-yi4.State` com o `between` sugerido; então `campaign.levels` YI1 → YI2 → YI3 → YI4. Com a live e o treino do KI na máquina, os emuladores ocultos (prioridade abaixo do normal) estouram o timeout de 5 s do Lua (duas tentativas na YI3).

### PEND-042 — Versus 2P do Street Fighter II Turbo (sf2t) não montado
- Prioridade: P3
- Categoria: geral
- Data: 2026-12-04
- Local: configs/games/street-fighter-2-turbo.json
- Problema: O público jogar contra a IA no 2P (motivo da escolha do SF2) ainda não existe: falta a largada do V.S. Battle (título, Turbo, V.S. BATTLE, dois controles) e o bloco versus com a IA no P2 (lado direito, sinais de vida e rounds do P1/P2 trocados)
- Impacto: Sem partida humano contra IA no sf2t
- Evidência: preset sem bloco versus; dono decidiu em 2026-12-04 deixar para quando a IA jogar bem o 1P
- Solução sugerida: Gravar a largada do V.S. Battle com tools/route.py, no Snes9x a porta 2 já vem com Joypad e `right_port` a fixa e montar versus; aceite: snes-gym play sf2t com humano no P1 e IA no P2
- Origem: jogo novo sf2t
- Decisão do dono 2026-12-05: a condição do 1P está cumprida (a live chegou ao Sagat, 11º adversário, em 05/12; o Rival avaliado passa 2 lutas e o modelo segueb esqueceu adversários do meio, Ryu 0/20); montar quando o treino e a live do KI pararem, junto com a sessão dona do preset sf2t. Agora os emuladores ocultos estouram o timeout do Lua com a CPU cheia.
- Passos: (1) `tools/route.py sf2t` do boot até TURBO → V.S. BATTLE e gravar `sf2t-vs-start.State` no primeiro quadro em que o relógio vira 0x98; a escolha do P2 pede apertar na porta 2, e o route.py hoje só aperta na porta do `--player` da instância (acrescentar `--player`, que `session.instance` já aceita); (2) bloco `"versus": { "state": "sf2t-vs-start.State", "player": 2, "viewport": <a mesma do 1P>, "right_port": true }`; (3) conferir na partida que a IA no lado direito joga (no 1P ela já troca de lado nos pulos). O `Versus` não troca sinais de P1/P2; a partida não usa RAM na decisão, só o placar da tela precisaria deles.

### PEND-050 — Otimização do treino: treino curto do sf2t no Snes9x, F3, F6 e painel Training Performance
- Prioridade: P4
- Categoria: performance
- Data: 2026-12-05
- Local: docs/TRAINING-OPTIMIZATION.md (F2, Fases não feitas); src/snes_gym/training/train.py
- Problema: a vazão do laço Python está feita (expressões em closures, 24 envs, `--vec processes` ~+45 % sobre threads; KI 512 → 682–728 decisões/s; detalhe em TRAINING-OPTIMIZATION, "Onde vai o tempo da coleta"). Sobram: (a) treino curto do sf2t no Snes9x direto (15 largadas prontas em `states/snes9x/`): a tentativa sf2tx-s9x-pend050 deu 0,9 passos/s na janela 17h01–17h17 em que a máquina paginou (falta de memória, não o código; `bench_env.py --envs 1` no Snes9x dá 325 decisões/s); (b) F3, perfis CPU/GPU e varredura de envs, que pedem a máquina livre; (c) F6 e o painel Training Performance, depois da PEND-049
- Impacto: sem F3, F6 e o painel não há perfil nem painel de vazão; o resto da vazão já foi ganho
- Evidência: docs/TRAINING-OPTIMIZATION.md (F2, ki-zero-d); run sf2tx-s9x-pend050 (exit 0, 540 passos)
- Origem: missão de otimização do treino 05/12
- Como fechar: `snes-gym train sf2t --backend snes9x --minutes 10 --resume <sf2t-segueb/model.zip> --no-auto-promote` sem erro com a máquina livre; depois F3 e, após a PEND-049, F6 e o painel; aceite: decisões/s antes × depois no relatório

## Resolvidas
