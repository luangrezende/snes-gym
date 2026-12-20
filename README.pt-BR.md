# SNES Gym

[English](README.md)

Treine uma rede neural para jogar no emulador de SNES. Acompanhe os quadros que ela recebe, os botões que escolhe e até onde chega a cada tentativa.

[Tela de treino](docs/images/training.png) · [Editor de recompensas](docs/images/rewards.png) · [Guia de treino](docs/training.pt-BR.md)

<p align="center">
  <img src="docs/images/training.gif" width="448" alt="Partida de Donkey Kong Country ao lado dos quadros de entrada, das probabilidades de ação e do histórico de treino">
</p>

As barras mostram as duas ações mais prováveis durante a partida gravada. A curva resume 4.952 episódios de treino.

## O que faz

- Define a área visível, os botões, as recompensas e as posições de partida de cada jogo.
- Permite ajustar os pesos durante o treino e observar [vários emuladores juntos](docs/images/training-grid.jpg).
- Compara cada nova estratégia com a campeã salva, chamada de Rival. Veja os [resultados de três jogos](docs/training.md#recorded-runs).

## Início rápido

Use Windows 10 ou 11, Python 3.12, [uv](https://docs.astral.sh/uv/), SDK do .NET 11 e BizHawk 2.11.x. Recomenda-se uma GPU NVIDIA. Use uma ROM extraída do seu cartucho. O projeto não inclui ROM, BIOS ou estado salvo.

```powershell
git clone https://github.com/luangrezende/snes-gym.git
cd snes-gym
.\run.cmd
```

O comando instala as dependências, compila e abre o aplicativo. Em **Jogos**, importe uma [configuração pronta](configs/games) e escolha a ROM correspondente. Em **Configurar**, jogue alguns segundos e salve uma posição de partida.

Se preferir a linha de comando, troque os dois caminhos pelos do seu PC. O exemplo usa Donkey Kong Country (USA, Rev 2).

```powershell
uv run snes-gym config set --emuhawk "C:\BizHawk\EmuHawk.exe"
uv run snes-gym game import configs\games\donkey-kong-country.json --rom "D:\roms\Donkey Kong Country.sfc"
uv run snes-gym doctor
uv run snes-gym game check dkc
```

Resolva as pendências indicadas por `game check`. Abra **Treino** ou execute `uv run snes-gym train dkc --minutes 30` para iniciar. O [guia de treino](docs/training.pt-BR.md) reúne os comandos, as opções de campanha e os arquivos de configuração.

## Como funciona

A rede recebe apenas os pixels da área selecionada e escolhe os botões do controle. O emulador avança e o treinador calcula uma recompensa com os sinais do jogo. O algoritmo PPO usa essas tentativas para ajustar a estratégia. Os valores da RAM entram nas métricas e na recompensa, sem compor a imagem que a rede vê.

[Arquitetura](docs/ARCHITECTURE.md) · [Novo jogo](docs/ADDING-A-GAME.md) · [Transmissão](docs/LIVE.md) · [Exemplo de configuração](docs/training.md#a-game-definition)

## Desenvolvimento

```powershell
uv sync --extra ml
uv run ruff check .
uv run ruff format --check .
uv run pytest               # sem emulador/ROM os testes reais ficam SKIP, nunca PASS
dotnet test SnesGym.slnx    # inclui o render headless das telas
```

Veja [CONTRIBUTING.md](CONTRIBUTING.md).

## Uso responsável

Só emulação e multiplayer local privado. Sem bot em partida pública, sem contornar anti-cheat, sem escrever na
memória do jogo para jogar, sem rewind, turbo ou savestate a favor da IA numa partida contra humano.

## Licença

[MIT](LICENSE). Os jogos e personagens pertencem aos respectivos donos. As demonstrações ilustram a saída do emulador.
