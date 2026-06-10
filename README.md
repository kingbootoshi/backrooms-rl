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
uv sync
uv run pytest                      # parity + smoke
uv run python train.py            # 20M steps on the lobby
uv run python train.py --level dark   # level 3 rules: 6s grace, relentless
uv run python watch.py experiments/<run>/model_*.pt --ascii
```

Trained and tested on an M3 Max (16 cores). Pure-Python sim does ~7.5k
steps/sec per env; 12 workers saturate it nicely for an overnight run.
