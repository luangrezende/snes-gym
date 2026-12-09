# Live

`snes-gym live <jogo>` (ou **Assistir → Ao vivo** no app) põe o Rival jogando em tempo real, com som, e serve um
overlay local para o Browser Source do OBS.

## Quando abre

A live só abre quando a IA joga o mínimo: o Rival termina a largada na avaliação ou chega ao `live.min_progress` do
jogo (no editor, **Geral → Live: progresso mínimo do Rival**). Antes disso o comando sai com BLOCKED e diz quanto falta.
`--force` abre mesmo assim, para testar a cena. `--model latest` (com `--force`) joga o checkpoint mais novo do treino
em andamento e troca a cada checkpoint: é a live de uma IA começando do zero, que espera o primeiro checkpoint com o
overlay já no ar. `--model best` joga o checkpoint do treino que chegou mais longe: cada tentativa do treino conta
para o último checkpoint gravado antes dela, a nota é até onde a melhor chegou (como a curva) e só entra checkpoint
com 20 tentativas medidas; empate fica com o mais novo. `campaign.measured_since` (data ISO) tira da escolha da
melhor versão e do tamanho estimado de fase não terminada as tentativas medidas antes dela (a curva continua com elas). Tempo, tentativas, curva e a melhor versão contam só a rede em uso: do treino mais novo, seguindo de qual
modelo cada um retomou, até o último treino sem `--resume`; retomar de um modelo antigo deixa de fora o ramo abandonado.

```json
"live": { "min_progress": 2000 }
```

O DKC pede 2.000 px, acima da mediana da política aleatória (1.609 px). Com campanha, a live começa na fase em que o treino está e nunca volta de fase; `"from_start": true` em `live` faz ela começar na primeira fase e repetir a fase que perdeu (refaz a campanha inteira a cada abertura).

`live.on_loss` faz a derrota ter consequência na tela principal: em vez de recarregar a largada, a live atravessa as telas do próprio jogo (no SF2 Turbo: fala do vencedor, contagem do continue, Start, seleção, VS) e luta de novo pela mesma fase. Cada item é um botão por `steps` passos; `until` (expressão dos sinais da RAM) solta assim que vale; `every` toca os botões um passo a cada tantos, em vez de segurar (menu que só lê o botão quando ele desce, tela que aparece numa hora incerta). Se uma espera com `until` não se cumpre, é game over:

- `live.game_over` (KI): as telas do próprio jogo da tela principal até a primeira luta de uma partida nova, sem savestate. A live sofre a derrota inteira: partida nova, adversários sorteados de novo. Se nem essas telas acharem uma luta, a live carrega a largada da primeira fase (evento `rescue` no `campaign.jsonl`) para não parar.
- `live.game_over_back: 1` (pede `from_start` e campanha): volta uma fase e carrega o começo dela.
- sem nenhum dos dois: carrega a largada da fase, como antes.

Jogo que sorteia a ordem das fases (adversários de luta) marca cada fase com `when`: depois de cada continue, vitória ou game over, a live vê na RAM quem está na tela e usa essa fase; adversário fora da campanha aparece como "Adversário fora da campanha". Vencida a última fase, a live segue para a próxima luta do próprio jogo (o `between` da campanha), sem voltar à largada da primeira. No Killer Instinct, `p2char` (0x0252): Jago 0, T.J. Combo 1, Spinal 2, Thunder 3, Glacius 4, Fulgore 5, Cinder 6, Sabrewulf 7, Orchid 8, Riptor 9, Eyedol 10, todos com fase; a ordem só é fixa saindo do power-on. Nesses jogos a barra de cima mostra "Luta N", a posição na partida atual (1 na partida nova, +1 a cada vitória, igual no continue, guardada no `resume.json`), e não o número da fase na lista. O Torneio segue a mesma partida: as lutas na ordem em que vieram, numeradas, a atual destacada, e os adversários que faltam esmaecidos no fim (a ordem também vai no `resume.json`); os textos dizem "luta" em vez de "fase", e a Evolução mostra a porcentagem de vitórias do treino por trecho (a posição na lista não é distância no jogo).

No Killer Instinct o `on_loss` espera os 4 sinais zerarem (tela escura antes do GAME OVER), toca Start+Y a cada 8 passos por 150 passos (o CONTINUE? aparece 10–20 passos depois do zero e a contagem dura ~230; Y confirma o Jago na escolha) e espera a mesma luta. Um Start só, num passo fixo, às vezes caía antes do CONTINUE? e era ignorado: era o game over que aparecia na live. O `game_over` toca as mesmas teclas da tela principal ou da demonstração até a luta. Só a live usa; o treino segue voltando estado. `live` só vale quando o worker reabre.

Com `from_start`, a live grava no começo de cada luta `resume.State` e `resume.json` (a fase) na pasta da live: se o worker reabrir (código novo, queda), ela volta nessa luta e não refaz as fases já vencidas. Para recomeçar da primeira fase de propósito, apague os dois arquivos antes de reabrir.

`live.intro` faz a live abrir do console ligado: com a live começando na primeira fase e sem retomada, ela carrega
`live.intro_state` (gravado logo depois de ligar o console) e atravessa as telas do próprio jogo (logos, menu,
seleção) com os mesmos itens de `on_loss` até a primeira luta, tudo no vídeo da live; depois a rede joga. Se uma
espera com `until` não se cumpre, carrega a largada como antes. No Killer Instinct são ~1.840 quadros (~31 s):

```json
"live": { "from_start": true, "intro_state": "ki-boot.State", "intro": [
  { "buttons": [], "steps": 225 }, { "buttons": ["Start"], "steps": 1 }, { "buttons": [], "steps": 30 },
  { "buttons": ["Start"], "steps": 1 }, { "buttons": [], "steps": 30 }, { "buttons": ["Start"], "steps": 1 },
  { "buttons": [], "steps": 30 }, { "buttons": ["Y"], "steps": 1 },
  { "buttons": [], "steps": 400, "until": "p1hp == 120 and p2hp == 120" } ] }
```

Para a abertura aparecer na transmissão, a live tem de abrir junto com ela: aberta antes, a intro já passou.

```json
"live": { "from_start": true, "on_loss": [
  { "buttons": [], "steps": 1000, "until": "p1hp == 0 and p2hp == 0" },
  { "buttons": [], "steps": 150 }, { "buttons": ["Start"], "steps": 2 },
  { "buttons": [], "steps": 100 }, { "buttons": ["B"], "steps": 2 },
  { "buttons": [], "steps": 1000, "until": "p1hp == 176 and p2hp == 176" } ] }
```

A live roda com prioridade acima do normal e os emuladores do treino abaixo dele: com o treino ocupando todos os núcleos, o vídeo da live segue a 60 fps. Um Rival novo promovido por um treino entra
no episódio seguinte, sem reabrir a live.

## Overlay

`http://127.0.0.1:18765/` (outra porta com `--port`), feito para 1920 × 1080:

- à esquerda, a tela do jogo em 4:3;
- no meio da tela, um aviso por 3,5 s: "Novo recorde!" (ao passar do recorde e no fim da tentativa), "Quase!" (parou
  a menos de 3% dele), "Fase vencida!" e "IA atualizada!" (a live trocou para outra versão do treino, com até onde
  ela chega); com a página aberta no meio de uma tentativa, só compara a partir da próxima;
- na legenda da faixa do treino, "próxima versão em m:ss": quando o treino grava o próximo checkpoint (um intervalo de
  `checkpoint_every` depois do último, na velocidade atual). Gravar não é a live trocar: com `--model best` ela troca
  só quando uma versão medida chega mais longe, e aí vem o "IA atualizada!";
- embaixo da tela, os pontos da tentativa: o total, os 3 ganhos e as 3 punições que mais pesaram, em colunas de largura
  fixa; um termo só toma a vaga de outro se ficar bem maior; termo de evento (marco, bananas, morte) acende no passo em que paga;
  vaga sem termo pagando mostra um termo zerado do mesmo lado, para a faixa não ficar vazia;
- jogo com `moves` ou `combo` no game.json troca essa faixa por blocos separados por divisória: "Pontos agora" grande
  com o perdido e o ganho na luta lado a lado em letra miúda (−x +y), somados a cada passo desde o começo da luta
  (termo que paga e cobra não se anula); "Golpes que ela aprendeu", um chip por golpe (apagado com cadeado
  até acertar, depois com a contagem de acertos; o 1º acerto dá o banner "Aprendeu o Tiger Fury!"); "Combo", o combo em
  andamento com 2 golpes ou mais, senão o maior já feito e quantos ("Combo de 4 golpes!" ao fechar um); golpe é uma
  expressão dos sinais, também com `_prev` (`{"name": "Tiger Fury", "when": "p1move == 67", "kind": "special"}`) e
  acerta se `combo.dealt` (dano causado) subir em até 6 passos; `kind: "finisher"` acerta no passo em que o `when`
  passa a valer (no KI: a janela Danger acaba com o adversário sem vida e tempo sobrando, o golpe derrubou); combo são golpes com no máximo
  `combo.gap` passos entre si (padrão 5; no KI 4, 0,27 s: golpe seguido não sai em menos), registrado a partir de `combo.min_hits` (padrão 2), e
  `combo.taken` (dano sofrido) subir encerra o combo. A contagem fica em
  `moves.json` na pasta da live e atravessa sessões; nada disso entra na recompensa nem na observação;
- no canto direito dessa faixa, o placar do dia: "Vitórias hoje", "Derrotas", "Sequência" ("3 vitórias" ou "2 derrotas", a letra encolhe até caber) e "Mais
  difícil: Sabrewulf (2 derrotas)", contado do `episodes.jsonl` da live desde a meia-noite;
- à direita, o nome do jogo com o selo "SNES" com o console Super Famicom visto de cima em pixel art e dois
  blocos separados: a tentativa atual, sem título, e **Treino** (o histórico);
- na tentativa: selos com ícone, "Fase N: nome" (com campanha), "Tentativa N" e, com uma caveira, quantas
  vezes a IA da live já morreu nessa fase (todas as lives, contadas do `episodes.jsonl` da live; some com zero); quanto da fase ela já percorreu, em % (o tamanho da fase é a
  distância mediana de chegada das tentativas de treino que a terminaram saindo do começo; sem nenhuma, a de quem
  terminou saindo de uma largada gravada no caminho, somada ao progresso dela; fase que nenhum treino terminou usa a média das medidas, ou a tentativa mais distante saída do começo dela se for maior; sem nenhuma medida fica em px); com `campaign.checkpoint_climb` a distância de cada tentativa é o avanço em x mais a altura subida (o recorde do termo de altura), para o poço vertical da Coral Capers contar; no canto, "N fases vencidas" desde que a live abriu (bandeira, some com
  zero) e o recorde da fase com um troféu; "O que ela vê" (os olhos da IA), o quadro que a rede recebe, em cor ou cinza como o `perception.grayscale` do jogo (em 2×, com amarelo onde a última camada
  convolucional da policy mais acende, média curta entre quadros, e uma mira que desliza até o centro desse brilho e
  some sem ponto forte; worker antigo sem esse mapa mostra o que se moveu no empilhamento) e, ao lado, os botões da ação mais provável (sem
  o nome dela), o estilo de luta e as outras duas ações com a chance em %. O estilo ("Buscando especial", "Atacando",
  "Pulando", "Agachada", "Se movendo", "Parada") é o que dominou os botões nos últimos 5 s (ataque a partir de 40%;
  "Buscando especial" por 5 s depois de um golpe de `moves` usado) e só troca depois de 3 s no mesmo; e um controle do Super Famicom visto de frente em pixel art (logo "Nintendo / SNES-GYM") que acende o que a
  IA aperta;
- com campanha, em Treino: "Torneio", uma fase por casa com a barra de vitórias do treino (toda a linhagem desde o
  zero; checkpoint em quarentena fora), a fase da live com contorno amarelo e o muro (fase com mais tentativas) em
  vermelho; o cabeçalho mostra as vitórias do treino contra o adversário da luta atual ("Riptor: 24 vitórias em
  400"), ou do muro quando a fase atual não está na lista; vencer o muro na live troca o banner de fase vencida por
  "Venceu o Ryu!";
- embaixo de "O que ela vê", os especiais do jogo (ações com sequência, agrupadas pela primeira palavra do nome): o
  já acertado na live com a contagem, o que falta apagado com cadeado; o primeiro acerto dá o banner "Descobriu o
  Hadouken!". Acerto é um termo de variação pagar prêmio em até 20 passos depois do especial; a contagem fica em
  `specials.json` na pasta da live e atravessa sessões;
- nos rótulos dos emuladores do treino, a porcentagem de vitórias de cada personalidade na última hora (a partir de
  5 tentativas; cada personalidade larga de um ponto diferente, então a porcentagem não compara uma com a outra);
- em Treino, ao lado da Evolução: "Rede neural", o recorte da rede que decide agora: 6 canais da última convolução
  ("vê"), os 10 neurônios da camada densa que mais pesam nas ações ("pensa") e as 4 ações mais prováveis ("aperta",
  a escolhida com anel amarelo); cada ligação é peso × ativação deste quadro (verde empurra, vermelho segura), e
  neurônios e canais saem pela influência média recente para o desenho não pular a cada quadro;
- em Treino: "Evolução", desde que a IA começou do zero: com campanha, até onde no jogo a melhor tentativa de
  cada trecho chegou saindo do começo de uma fase ("Fase 4 · 28%"); sem
  campanha, a distância mediana e quantas vezes ela vai mais longe que no início; no título, um relógio com o tempo somado de todos os treinos do jogo
  (corre enquanto há treino) e o total de tentativas.

Logs da live em `%LOCALAPPDATA%\SnesGym\live\<jogo>\` (`episodes.jsonl`, `campaign.jsonl`, `reward-changes.jsonl`,
`moves.json`, `resume.json`), fora de `runs\` para não entrar nas curvas do treino. Ensaio com `--port` grava na mesma
pasta: com a live no ar, a fase e o placar dele viram os da live. Ensaie só com a live parada e limpe a pasta depois.

Recado do dono: `snes-gym live-say <jogo> "texto"` põe um selo de aviso (ícone de alerta amarelo) embaixo da tela do
jogo, até 140 caracteres numa linha, e ela fica até trocar o texto; `snes-gym live-say <jogo>` sem texto tira. O comando grava
`%LOCALAPPDATA%\SnesGym\live\<jogo>\aviso.txt` (dá para editar o arquivo à mão; apagar tira o recado) e a live
lê o arquivo a cada 0,5 s, sem reiniciar.

Meta de inscritos: `snes-gym live-goal <jogo> 12 20` põe "12/20 inscritos" com uma barrinha no canto de cima à
direita da tela do jogo; `snes-gym live-goal <jogo>` sem números tira. O número é o que o dono digitar (não consulta o
YouTube); o comando grava `meta.txt` na mesma pasta do recado, lido do mesmo jeito.

Ajuste durante a live: mudar peso, ligar/desligar, criar ou tirar recompensa no game.json (pelo app ou à mão) vale
no treino no passo seguinte e aparece no topo da live por alguns segundos ("Peso ajustado: Letra KONG +8 → +8,5",
"Recompensa nova: …", "Recompensa desligada: …", "Regra ajustada: …" quando muda só a condição, a janela ou a escalada), com um sininho. O som sai pelo navegador da fonte: no OBS,
"Controlar áudio pelo OBS" (`reroute_audio`) ligado na fonte do overlay põe o sininho na transmissão.

O desenho do controle sai de `tools/pixel_pad.py`, que regrava o trecho entre `pad:begin` e `pad:end` do
`overlay.html` e do `pause.html`.

A tela vem de `/video` (PNG em `multipart/x-mixed-replace`) com todo quadro do emulador, 60 fps, o teto do SNES; a
IA continua decidindo a cada `action_repeat` quadros. O resto do painel anda pelo SSE.

Com `?screen=off` a área da tela fica transparente, para usar a captura da janela do EmuHawk (60 fps) por baixo. O
servidor só escuta em 127.0.0.1 e só serve a página, `/state` (JSON), `/events` (SSE), `/video` e `/treino`: uma
faixa JPEG com os 5 primeiros emuladores do treino em andamento lado a lado (128×112 cada, o tamanho na tela; cantos e vão
recortados por máscara no overlay, com o papel de cada um embaixo), em multipart como o vídeo, a cada quadro novo (até 30 por segundo, o que o treino grava). Os quadros vêm da memória
compartilhada `snesgym-<jogo>-treino` que o treino grava; sem treino, ou com o treino parado há 2 s, não sai quadro.

## Página do treino

`snes-gym train-view <jogo>` abre no navegador `http://127.0.0.1:18766/` (`--port`, `--no-open`): todos os emuladores
do treino em andamento jogando, cada um com o seu papel (ou o nome e a cor da personalidade), e em cima tentativas, passos/s das últimas atualizações do PPO,
avanço mediano e maior avanço e quanto morreu, travou e venceu nas últimas 200 tentativas. Só lê a memória de quadros e
os arquivos do run; não precisa da live nem do OBS. Os quadros chegam numa grade única (`/grade`, uma conexão só) e a
página recorta cada emulador: 4 por linha na tela larga, 2 abaixo de 900 px, 1 abaixo de 360 px.

## Som

A live abre o EmuHawk com som numa config própria (`emuhawk-live.ini`); os outros modos seguem mudos. `--mute` tira
o som. No OBS, capture o áudio do aplicativo EmuHawk.

## OBS

Se depois de recarregar a fonte o overlay aparecer pequeno num canto (o OBS às vezes não reinjeta o CSS do zoom no
fim do carregamento), regravar o mesmo CSS nas propriedades da fonte volta o zoom, sem mudar nada.

`uv run python tools/obs_scenes.py` grava a coleção de cenas **SNES Gym** no OBS (`basic/scenes/SNES_Gym.json`;
aparece em **Coleção de cenas** quando o OBS abre de novo). Não mexe no perfil: conta do YouTube, chave e codificador
seguem os do dono. As páginas são de 1920 × 1080; num canvas maior (o do perfil em uso, ou `--canvas 2560x1440`) o
navegador do OBS renderiza no tamanho do canvas com zoom, para o texto sair nítido. Cenas, com atalho
Ctrl+Alt+1/2/3:

1. **Começando**: `pause.html?modo=inicio`.
2. **Ao vivo**: o overlay e o **Som do jogo**, captura de áudio do programa `EmuHawkLive.exe`. A live roda o EmuHawk
   por essa cópia (o motor a cria e mantém igual ao `EmuHawk.exe`); os emuladores do treino abrem a mesma janela com o
   mesmo título, e só pelo nome do programa o OBS acha a live sem pegar um deles.
3. **Pausa**: `pause.html` ("Já voltamos": a IA está sendo atualizada), com a mesma fonte do overlay por baixo, coberta.
   Assim o overlay segue ativo durante a pausa: reabrir a live, recarregar a fonte e conferir pela captura da fonte
   (`save_source_screenshot` de "Overlay da live") que o jogo aparece antes de voltar para Ao vivo. Fonte de navegador
   fora do programa não renderiza, e a captura dela mostra o último quadro velho.

Áudio do PC e microfone entram mudos na coleção: só o som do jogo vai para a transmissão até o dono ligar o resto.

Opcional na cena Ao vivo: Window Capture do EmuHawk sob o overlay, com `?screen=off` na URL.

`snes-gym live-session <jogo> [argumentos do live]` (ex.: `live-session dkc --force --model best`) segura a live no ar:
reabre o worker se ele cair (espera 1, 2, 4… até 30 s quando ele sai logo depois de abrir) e, ao criar o arquivo
`restart` em `%LOCALAPPDATA%\SnesGym\live\<jogo>\`, troca o processo para carregar código novo; o arquivo `stop` encerra
a sessão. O overlay reconecta sozinho e, enquanto o worker sobe (~6 s: o EmuHawk abre junto com o import do torch e a carga do modelo; caiu
depois de rodar, reabre na hora), mostra "A IA está sendo atualizada. Volta a
jogar em instantes." no lugar da tela, sem trocar de cena.

A tela de pausa serve para quando a live ainda não começou ou quando é preciso mexer em algo sem que o público veja.
A página não fala com o servidor da live, então a live pode cair, reiniciar ou nem estar aberta por baixo. O controle
em pixel art aperta uma sequência em loop para mostrar que a transmissão não travou; o desenho é o mesmo do overlay
(`tools/pixel_pad.py` grava os dois). Os atalhos Ctrl+Alt+1/2/3 trocam de cena sem abrir a janela do OBS.

Para o Claude configurar o OBS sozinho existe o caminho por MCP: obs-websocket v5 (porta 4455, com senha) e o servidor
MCP auditado `xDarkzx/OBS_MCP` no commit `09a71a6`, com a senha entregue por `aet mcp run obs --env OBS_PASSWORD`
(credencial DPAPI `mcp:obs`, nunca em arquivo) e as ferramentas de transmitir, gravar e mudar a chave de transmissão
negadas. Instalar o MCP e guardar a senha dependem do dono.
