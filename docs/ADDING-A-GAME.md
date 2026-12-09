# Jogo novo

Passo a passo para pôr um jogo de SNES para treinar, do cartucho ao treino. O exemplo é o Super Mario World
(`configs/games/super-mario-world.json`), montado assim do zero. Os comandos rodam na raiz do repositório com o
EmuHawk configurado (`snes-gym config set --emuhawk ...`).

## 1. Criar o jogo

```powershell
uv run snes-gym game new --name "Super Mario World" --id smw --rom "D:\roms\Super Mario World.sfc"
```

Cria `<dados>/games/smw/game.json` com o SHA-1 da ROM. Os endereços de RAM só valem para essa ROM: anote no preset a
versão (região, revisão) e compare o SHA-1 com o No-Intro.

## 2. Gravar a largada

`tools/route.py` roda um roteiro de botões no EmuHawk do jogo, mostra os sinais e grava quadros e savestates. Cada
passo é `Botões*quadros` (`-` = nada), `snap:nome`, `save:arquivo`, `load:arquivo`, `mem` ou `every:N`.

```powershell
# SMW: título, arquivo A, 1 jogador, mensagem da casa do Yoshi, mapa, Esquerda até a YI1, B, entrada da fase
uv run python tools/route.py smw -*600 Start*4 -*120 B*4 -*60 B*4 -*60 B*4 -*900 B*10 -*200 Left*30 -*90 B*4 -*200 `
  snap:largada mem save:C:/Users/<você>/AppData/Local/SnesGym/games/smw/states/smw-yi1.State
```

- Quadros e savestates vão para `artifacts/route/` (fora do Git). Olhe o PNG antes de gravar a largada.
- Grave no primeiro quadro em que o personagem já obedece, com o relógio do jogo cheio.
- O caminho do savestate não pode ter espaço (o protocolo separa por espaço).
- Botão segurado por mais quadros não é aperto novo: menus e pulos precisam soltar entre um aperto e outro.

## 3. Achar e conferir os endereços

Mapa de RAM da comunidade (Data Crystal, SMW Central) é ponto de partida, não prova. Cada endereço do preset precisa
de uma observação no emulador com a ROM do `rom_sha1`, escrita em `notes`: o que foi feito, o valor antes e depois,
e o quadro em que muda.

```powershell
# endereço candidato com --probe; every:32 mostra os valores a cada 32 quadros
uv run python tools/route.py smw load:<largada> every:32 Right+Y*600 --probe 0x0071:u8 --probe 0x13BF:u8
```

O que conferir em todo jogo:

| Sinal | Como provar |
|---|---|
| posição (progresso) | cresce segurando direita, para parado, e o valor na chegada |
| morte | muda no passo do golpe; vidas muitas vezes só caem depois da animação (SMW: `anim` 0x0071 = 9 no golpe, `lives` só no mapa) |
| chegada | muda no passo em que a fase acaba, e não antes (passo 4) |
| coletáveis, power-up | sobem no quadro em que o item some da tela e não mudam sem ele |

Quando a doc não ajuda, compare dumps da WRAM (`BizHawkLink.dump_memory`) antes e depois do evento.

## 4. Conferir a chegada

Ninguém joga a fase à mão. `tools/goal_search.py` chega ao fim por busca com savestates: tenta trechos curtos com as
ações do game.json, segue pelo que mais avança sem morrer e volta alguns pontos quando todos morrem.

```powershell
uv run python tools/goal_search.py smw <largada.State> --goal "goal > 0" --fail "anim == 9" --save C:/tmp/fim.State
```

Ele mostra os sinais no passo da chegada e por `--after` quadros depois (transição e mapa). No SMW a YI1 acaba em
~70 rodadas: `goal` 0x1493 vai a 254 na fita (x 4824) e `exit` 0x0DD5 vai a 1 no fade. Os sinais da chegada também
servem para medir o caminho até a fase seguinte (passo 7).

Em jogo de luta, `tools/fight_campaign.py` monta a campanha inteira: vence cada luta pela mesma busca, deixa o jogo
seguir até a luta seguinte e grava a largada no primeiro quadro em que o P1 obedece (segurar direita muda o x), com
um quadro `.png` para dar nome ao adversário. Se depois da vitória da busca não vier outra luta (o jogo não confirmou: no KI, uma troca no último golpe vira GAME OVER), refaz a busca com outra semente (`--attempts`). A busca conta a derrota antes da chegada quando as duas valem no mesmo quadro. Ex. do Killer Instinct:

```powershell
uv run python tools/fight_campaign.py ki <largada.State> --fights 12 --prefix ki --out artifacts/route/ki/camp `
    --win "p2lost >= 1 and p2hp == 0 and p1hp > 0" --lose "p1lost >= 1 and p1hp == 0" --progress "p2lost * 120 + 120 - p2hp" `
    --fresh "p1hp == 120 and p2hp == 120 and p1lost == 0 and p2lost == 0"
```

## 5. Montar o preset

Copie um preset parecido de `configs/games/` e ajuste:

- **Ações**: combinações que um jogador usa (correr, pular para frente, pular parado, voltar). Depois do primeiro
  treino, ação nova só no **fim** da lista: o treino alarga a rede ao retomar; tirar ou reordenar quebra os modelos.
  Comando que é uma sequência (golpe especial de luta) vira uma ação com `sequence`: cada trecho segura seus botões
  por `frames` quadros (1 a 16) e `buttons` fica só para o overlay acender. Ex. do hadouken do Ryu virado para a
  direita: `[{"buttons": ["Down"], "frames": 2}, {"buttons": ["Down", "Right"], "frames": 2}, {"buttons": ["Right", "L"], "frames": 3}]`.
- **Viewport e percepção**: corte o HUD; use cor (`grayscale: false`). No DKC um inimigo roxo sumia no cinza.
- **Progresso**: o sinal de posição, com `max_jump` para ignorar teleporte (morte, cano, sala bônus).
- **Fim**: `failed` no sinal de morte (`lives < lives_prev` pega a morte que vem depois de uma vida extra),
  `finished` no da chegada.
- **Recompensas**: comece pequeno (avanço, marco, tempo, parado, morte, fim, fim rápido, coletáveis) e acrescente
  depois.

Regras que o DKC e o SMW ensinaram:

- **Esconder < avançar.** Ficar parado até o tempo acabar não pode valer mais que tentar. O primeiro treino do SMW
  aprendeu a esperar: o desfecho "tempo esgotado" (−30 mais "Parado") saía mais barato que morrer (−60) e, depois de
  ~2.000 tentativas, quase todas acabavam paradas antes do primeiro Koopa.
- **Parado não pode custar mais que morrer**, senão ela aprende a se matar quando trava. As duas regras juntas: o
  que separa as duas é pagar o avanço, não aumentar castigo.
- **Termo que paga sem avançar vira fazenda** (exploração por tentativa, item perto da largada).
- Termos que se compensam (pega/perde parceiro) têm o mesmo peso, senão vale perder para pegar de novo.

Importe e valide:

```powershell
uv run snes-gym game import configs/games/super-mario-world.json --force --rom "D:\roms\Super Mario World.sfc"
uv run snes-gym game check smw
```

## 6. Linha de base

```powershell
uv run snes-gym baseline smw --episodes 3 --max-steps 400            # ações sorteadas
uv run snes-gym baseline smw --episodes 1 --max-steps 300 --action 2 # só "correr"
```

Confere que morte e progresso disparam onde o quadro mostra (SMW: aleatória morre a ~383 px; só correr morre no
primeiro Koopa a 76 px) e dá a régua para comparar o treino.

## 7. Treinar e fazer campanha

```powershell
uv run snes-gym train smw --minutes 120 --envs 8
uv run snes-gym train-view smw    # todos os emuladores numa página
```

Cada EmuHawk usa ~850 MB de RAM; com 32 GB e a live aberta, 8 emuladores é o teto prático.

Para várias fases, `campaign.levels` lista a largada de cada uma e `between` (ou o `enter` da fase) leva do fim de
uma ao começo da seguinte pelo mapa; a live usa esse caminho ao vivo. No SMW, depois de vencer uma fase pela
primeira vez, o Mario anda sozinho no mapa até a próxima: da chegada da YI2 bastam ~1.200 quadros parados e B para
entrar na YI3. Detalhes da campanha em `docs/ARCHITECTURE.md`.
