# backrooms-rl

RL speedrun agent for [UNMARKED TAPE](https://bootoshi.ai/backrooms/), trained
with [PufferLib](https://puffer.ai). Game rewards are the RL rewards. Game
deaths are the punishments.

## How it works

The browser game can't feed an RL training loop - PPO wants millions of steps
and a browser gives you sixty a second. So the game's core sim lives here as
an exact Python port:

- `src/backrooms_rl/rng.py` - mulberry32, bit-for-bit with the JS
- `src/backrooms_rl/maze.py` - maze generator, identical RNG consumption order
- `src/backrooms_rl/sim.py` - player physics + stalker AI, same constants
- `src/backrooms_rl/env.py` - PufferEnv wrapper: observations, actions, rewards

**Parity is tested against the real game**: `tests/test_maze_parity.py` runs
the actual TS through bun and asserts the Python grids match cell for cell.
Same seed = same maze in both worlds, which means a policy trained here can be
ghost-replayed inside the real renderer.

## The MDP

- **Obs (30 floats)**: 16 lidar rays, exit compass (bearing + euclid + BFS
  distance), entity state (bearing, distance, line of sight, chasing), stamina,
  speed, yaw anchor
- **Actions**: forward/back x strafe x turn x sprint at 20 Hz
- **Reward**: +progress toward exit (BFS cells), -time, +30 escape, -30 caught

## Run

```sh
# clone side by side with the game - the parity tests run its real TS via bun
git clone https://github.com/kingbootoshi/backrooms
git clone https://github.com/kingbootoshi/backrooms-rl
cd backrooms-rl

uv sync
uv run pytest                      # parity + smoke
uv run python train.py            # 20M steps on the lobby
uv run python train.py --level dark   # level 3 rules: 6s grace, relentless
uv run python watch.py experiments/<run>/model_*.pt --ascii
```

## Watch it inside the real game

```sh
uv run python dump_replay.py experiments/<run>/model_*.pt --level lobby \
    --want win --out ../backrooms/public/replays/lobby.json
cd ../backrooms && bun dev
# open http://localhost:5173/?replay=lobby
```

The game regenerates the agent's exact maze from the seed in the tape and
drives the camera from its footsteps, with live policy telemetry overlaid -
value estimates, action probabilities, the lidar the agent navigated by.

## Results (model_004882, 60M steps each)

| level | grace | win rate | mean escape | deaths |
|-------|------:|---------:|------------:|-------:|
| lobby | 42s   | 70%      | 22.5s       | 30%    |
| dark  | 6s    | 30%      | 20.0s       | 70%    |

The dark level's entity wins 7 of 10 even after sixty million steps of
practice. The maze can be learned. The thing in it cannot.

Trained and tested on an M3 Max (16 cores). Pure-Python sim does ~7.5k
steps/sec per env; 12 workers saturate it nicely for an overnight run.
