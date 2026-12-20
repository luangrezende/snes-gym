# Training reference

[Back to SNES Gym](../README.md) · [Português](training.pt-BR.md)

## Recorded runs

These results describe individual runs, not guarantees for a new training session.

| Game | Status |
|---|---|
| Super Mario Kart (USA), Mario Circuit 1 Time Trial | Rival finishes the 5 laps in ~80 s; 2-player race against you |
| Donkey Kong Country (USA, Rev 2), campaign from Jungle Hijinx to Barrel Cannon Canyon | Learning from scratch; clears the first three levels, stuck at Coral Capers (level 4) |
| Super Mario World (USA), Yoshi's Island 1 | First run (860k steps) reached 3,513 of ~4,830 px, then learned to wait for the timer instead of trying; reward balance under review |

## Desktop app

In the app: **Games** adds a game (empty or from a preset), **Configure** edits it with a live preview of the
emulator (you play, it shows what the network would see and the RAM values, and saves start states), **Training**
starts and follows a run, **Watch** shows the AI playing (the newest checkpoint of a running training, else the Rival), live with an OBS overlay or racing you, **Environment**
checks the setup.

[Training screen](images/training.png) · [Emulator grid](images/training-grid.jpg) · [Reward editor](images/rewards.png)

## Command line

```powershell
uv run snes-gym game new --name "My Game" --rom D:\roms\game.sfc   # empty definition to edit
uv run snes-gym game check dkc                                      # what is still missing to train
uv run snes-gym baseline dkc                                        # random policy, for reference
uv run snes-gym train dkc --minutes 30                              # 4 EmuHawk by default (--envs); --resume champion continues from the Rival
uv run snes-gym train-view dkc                                      # every emulator of the running training on one page (127.0.0.1:18766)
uv run snes-gym rival dkc                                           # the current Rival and its history
uv run snes-gym live dkc                                            # Rival live with the OBS overlay (docs/LIVE.md)
uv run snes-gym live-session dkc                                    # live that reopens by itself; live-say / live-goal put text on it
```

Data (settings, games, savestates, runs, Rivals) lives in `%LOCALAPPDATA%\SnesGym` or in `SNES_GYM_HOME`.

## A game definition

```json
{
  "id": "dkc",
  "actions": [{ "name": "run", "buttons": ["Right", "Y"] }, { "name": "jump", "buttons": ["B"] }],
  "viewport": [0, 0, 1, 1],
  "perception": { "width": 96, "height": 84, "grayscale": false, "stack": 8 },
  "signals": [{ "name": "x", "address": "0x088B", "kind": "u16le" }, { "name": "lives", "address": "0x0575", "kind": "u8" }],
  "progress": { "value": "x", "label": "pixels", "max_jump": 64, "stuck_steps": 200 },
  "rewards": [
    { "id": "progress", "kind": "progress", "weight": 0.1 },
    { "id": "death", "kind": "end", "outcome": "failed", "weight": -20 }
  ],
  "end": [{ "when": "lives < 5", "outcome": "failed" }],
  "start_states": ["dkc-jungle-hijinx.State"]
}
```

- **Signals** read WRAM (or other BizHawk domains) or derive from other signals with a small expression language
  (arithmetic, comparisons, `and`/`or`, `abs`/`min`/`max`; no `eval`). Rules and terms also see each signal at the
  episode start (`lives_start`) and at the previous step (`lives_prev`), so a death after an extra life still counts.
  They also see the buttons held in the step (`pressed_Right`, `pressed_B`, ...), for rules like pushing without moving.
- **Reward terms**: `progress` (pays forward movement), `milestone` (every N units), `regress`, `stall`, `step`
  (per step, optionally `when`; with `value`, pays the expression instead of 1), `delta` (change of an expression, gain/loss), `record` (pays only when an expression passes its best of the
  episode, e.g. height; a new record also resets the stall counter), `visit` (each new cell of side `every` of the
  positions `at` visited in the episode, any direction, where `when` holds, e.g. `x >= x_start + progress - 400` to
  pay only near the front; with `"shared": true` it pays only a cell no environment of the training has seen yet in that level, kept in `states/novelty.json` across restarts, and only such a cell resets the stall counter), `end` (finished, failed, or timeout: stuck for `stuck_steps`). An `end` term with
  `"repeat": {"at": ["x", "y"], "radius": 64, "add": 0.25, "max": 1.0, "window": 200}` costs more each time the
  episode ends again near where it ended before (dying to the same enemy): +`add`× weight per earlier end within
  `radius` among the last `window`, up to +`max`× weight; the memory survives episodes and weight reloads. A `delta`
  term takes the same `repeat`: losing the partner again where it was lost before costs more.
- **Progress** is an odometer: jumps larger than `max_jump` (death, warp) are ignored; `hold_when` pauses it (e.g.
  off-track in a race).
- Full presets with the RAM provenance: [`configs/games`](../configs/games). A new game step by step (start state,
  RAM checks, reaching the goal by savestate search): [docs/ADDING-A-GAME.md](../docs/ADDING-A-GAME.md).

## Training a campaign

A game with `campaign.levels` trains level by level. Whoever finishes a level records the start of the next one through
the game's own map, and starts are saved along the way of the level not yet cleared, so the hard part is practised
without replaying the beginning. Cleared levels keep a share of the attempts so the single network does not forget them.

- **Roles** (`campaign.roles`) fix where each emulator starts: the level start, the furthest starts, right before the
  spot where deaths pile up, the starts saved before a rare find (partner, animal, bonus room), cleared levels, or the
  **cell archive**.
- **Cell archive** (`archive_term`, Go-Explore style): every new cell of a `visit` term where the AI survives a moment
  becomes a start, up to `archive_variants` per cell with the enemies elsewhere; the `archive` role starts from the cells
  picked least and visited least near the furthest one.
- **Personas** give groups of emulators their own reward multipliers (a collector, a hunter, a speedrunner, an
  explorer); the network gets one input plane per persona, so it knows which one is playing. Live, evaluation and the
  Rival play with no persona. Each has a colour that marks its emulator on the training page.
- The frame stack can grow and personas can be added at the end when resuming a run without losing what was learned;
  so can new actions at the end of `actions`.

## How it works

```text
EmuHawk (Snes9x)                             Python (snes_gym)
 └─ src/lua/bridge.lua  ── TCP loopback ──▶  bridge       short commands, correlated ids, timeout, protocol v2
        │ comm.mmfScreenshot()               perception   viewport crop, resize, grayscale, frame stack
        └──── named memory (PNG) ──────────▶ env          Gymnasium env: actions → buttons, RAM signals → reward
                                             reward       reward engine with live reload of game.json
                                             training     PPO (SB3), telemetry and the Rival
Desktop (.NET 11 + Avalonia) ◀── JSON lines / run files ──┘
```

- **The network only gets pixels** from its viewport. RAM values feed the reward and the metrics, never the
  observation.
- **The EmuHawk launched by the engine** is muted (except live) and runs inside a Windows Job Object: it dies together with the
  process that opened it.
- **Rival**: each run ends with an evaluation against the current champion; only a better one is promoted.

More: [adding a game](../docs/ADDING-A-GAME.md), [architecture](../docs/ARCHITECTURE.md), [live](../docs/LIVE.md), [status](../docs/IMPLEMENTATION-STATUS.md), [BizHawk notes](../docs/BIZHAWK.md).
