# SNES Gym

[Português](README.pt-BR.md)

Train a neural network to play a SNES game in an emulator. Watch the frames it sees, the buttons it chooses and how far it gets over repeated attempts.

[Training screen](docs/images/training.png) · [Reward editor](docs/images/rewards.png) · [Training guide](docs/training.md)

<p align="center">
  <img src="docs/images/training.gif" width="448" alt="An agent plays Donkey Kong Country beside its input frames, action probabilities and training history">
</p>

The bars show the two most likely actions during a recorded run. The curve summarizes 4,952 training episodes.

## What it does

- Define the visible area, available buttons, rewards and starting states for each game.
- Adjust reward weights while training and watch several [emulators side by side](docs/images/training-grid.jpg).
- Compare a new policy with the saved champion, called the Rival. See [recorded results](docs/training.md#recorded-runs) for three games.

## Quick start

Use Windows 10 or 11, Python 3.12, [uv](https://docs.astral.sh/uv/), the .NET 11 SDK and BizHawk 2.11.x. An NVIDIA GPU is recommended. Supply your own cartridge dump. The project includes no ROMs, BIOS files or saved game states.

```powershell
git clone https://github.com/luangrezende/snes-gym.git
cd snes-gym
.\run.cmd
```

The launcher installs the Python dependencies, builds the desktop app and opens it. In **Games**, import a [preset](configs/games) and select the matching ROM. In **Configure**, play a few seconds and save a starting state.

For the command-line route, replace the two paths below with your local paths. This preset expects Donkey Kong Country (USA, Rev 2).

```powershell
uv run snes-gym config set --emuhawk "C:\BizHawk\EmuHawk.exe"
uv run snes-gym game import configs\games\donkey-kong-country.json --rom "D:\roms\Donkey Kong Country.sfc"
uv run snes-gym doctor
uv run snes-gym game check dkc
```

Resolve any missing requirements shown by `game check`. Open **Training** to start a run, or use `uv run snes-gym train dkc --minutes 30`. The [training guide](docs/training.md#command-line) covers the baseline, checkpoints and live view.

## How it works

The policy receives only the pixels inside its viewport. It chooses a controller action, the emulator advances, and the trainer uses game signals to calculate a reward. Proximal policy optimization (PPO) updates the policy from these attempts. RAM values inform rewards and measurements, never the visual input.

### A game definition

Each game has a JSON file describing its inputs, actions and scoring. Read the [annotated example](docs/training.md#a-game-definition) or [add a game](docs/ADDING-A-GAME.md).

[Architecture](docs/ARCHITECTURE.md) · [Live overlay](docs/LIVE.md) · [BizHawk notes](docs/BIZHAWK.md) · [Implementation status](docs/IMPLEMENTATION-STATUS.md)

## Development

```powershell
uv sync --extra ml
uv run ruff check .
uv run ruff format --check .
uv run pytest               # without emulator/ROM the real tests are SKIP, never PASS
dotnet test SnesGym.slnx    # includes the headless render of the screens
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Responsible use

Emulation and private local multiplayer only. No bots in public matches, no anti-cheat evasion, no writing to game
memory to play, no rewind, turbo or savestates in the AI's favor in a match against a human.

## License

[MIT](LICENSE). Games and characters belong to their respective owners. The demonstrations illustrate emulator output. Use the software only for local emulation and private play.
