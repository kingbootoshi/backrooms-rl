"""UNMARKED TAPE as a PufferLib environment.

The deal Saint asked for: game rewards are the RL rewards, game deaths are
the punishments. The agent's job is to speedrun the maze - find the exit
before the thing on the tape finds it.

Each BackroomsEnv hosts `num_sims` independent runs (PufferLib's multi-agent
convention) so one worker process feeds many transitions per step.

Observation (float32, 30 dims):
  [0:16]  16 lidar rays (normalized distance to wall, max 24m)
  [16:20] exit compass: sin/cos of relative bearing, euclid dist, BFS dist
  [20:26] entity: active, line-of-sight, sin/cos rel bearing, dist, chasing
  [26:28] stamina, current speed
  [28:30] sin/cos of absolute yaw (orientation anchor)

Actions: MultiDiscrete [forward(3), strafe(3), turn(3), sprint(2)]
Decisions at 20 Hz, same physics constants as the browser game.
"""

import random

import gymnasium
import numpy as np
import pufferlib

from .maze import CELL, SIZE, Maze
from .sim import LEVEL_MAZES, LEVEL_STALKERS, Player, Stalker

DT = 1.0 / 20.0
N_RAYS = 16
RAY_MAX = 24.0
TURN_RATE = 3.2  # rad/s
EPISODE_SECONDS = 180.0
MAX_STEPS = int(EPISODE_SECONDS / DT)

WIN_REWARD = 30.0
DEATH_REWARD = -30.0
PROGRESS_SCALE = 0.25  # per BFS cell of progress toward the exit
STEP_PENALTY = 0.004  # speedrun pressure

OBS_DIM = N_RAYS + 4 + 6 + 2 + 2

RAY_ANGLES = np.linspace(0, 2 * np.pi, N_RAYS, endpoint=False)


class Run:
    """One independent episode: maze + player + stalker + counters."""

    def __init__(self, level: str, py_rng: random.Random, fixed_seed: int | None):
        seed = fixed_seed if fixed_seed is not None else py_rng.getrandbits(31)
        self.maze = Maze(seed, **LEVEL_MAZES[level])
        self.seed = seed
        self.player = Player(self.maze, yaw=py_rng.random() * np.pi * 2)
        self.stalker = Stalker(self.maze, LEVEL_STALKERS.get(level, LEVEL_STALKERS["lobby"]), py_rng)
        self.exit_x, self.exit_z = self.maze.cell_center(self.maze.exit)
        self.steps = 0
        self.ep_return = 0.0
        spawn_idx = self.maze.spawn.z * SIZE + self.maze.spawn.x
        self.prev_bfs = int(self.maze.exit_dist[spawn_idx])

    def step(self, a: np.ndarray) -> tuple[float, bool, bool, bool, bool]:
        """Returns (reward, terminal, truncated, win, death)."""
        forward = (0.0, 1.0, -1.0)[a[0]]
        strafe = (0.0, -1.0, 1.0)[a[1]]
        turn = (0.0, TURN_RATE, -TURN_RATE)[a[2]]
        sprint = bool(a[3])

        self.player.update(DT, forward, strafe, sprint, turn)
        fx, fz = self.player.forward_vec()
        self.stalker.update(DT, self.player.x, self.player.z, fx, fz)
        self.steps += 1

        reward = -STEP_PENALTY
        c = self.maze.world_to_cell(self.player.x, self.player.z)
        bfs = int(self.maze.exit_dist[c.z * SIZE + c.x])
        if bfs >= 0:
            reward += (self.prev_bfs - bfs) * PROGRESS_SCALE
            self.prev_bfs = bfs

        win = death = False
        dx = self.player.x - self.exit_x
        dz = self.player.z - self.exit_z
        if (dx * dx + dz * dz) ** 0.5 < 1.5:
            reward += WIN_REWARD
            win = True
        elif self.stalker.killed:
            reward += DEATH_REWARD
            death = True

        terminal = win or death
        truncated = self.steps >= MAX_STEPS
        self.ep_return += reward
        return reward, terminal, truncated, win, death

    def observe(self, out: np.ndarray) -> None:
        p = self.player
        mz = self.maze

        for i in range(N_RAYS):
            world_ang = p.yaw + RAY_ANGLES[i]
            out[i] = mz.raycast(p.x, p.z, -np.sin(world_ang), -np.cos(world_ang), RAY_MAX) / RAY_MAX

        ex = self.exit_x - p.x
        ez = self.exit_z - p.z
        edist = (ex * ex + ez * ez) ** 0.5
        rel = self._rel_bearing(ex, ez)
        out[16] = np.sin(rel)
        out[17] = np.cos(rel)
        out[18] = min(1.0, edist / (SIZE * CELL))
        out[19] = min(1.0, max(0.0, self.prev_bfs / 120.0))

        s = self.stalker
        if s.active:
            sx = s.x - p.x
            sz = s.z - p.z
            sdist = (sx * sx + sz * sz) ** 0.5
            los = mz.has_line_of_sight(p.x, p.z, s.x, s.z)
            srel = self._rel_bearing(sx, sz)
            out[20] = 1.0
            out[21] = 1.0 if los else 0.0
            out[22] = np.sin(srel)
            out[23] = np.cos(srel)
            out[24] = min(1.0, sdist / 30.0)
            out[25] = 1.0 if s.state == s.CHASING else 0.0
        else:
            out[20:26] = 0.0

        out[26] = p.stamina / 6.0
        out[27] = p.speed_norm
        out[28] = np.sin(p.yaw)
        out[29] = np.cos(p.yaw)

    def _rel_bearing(self, wx: float, wz: float) -> float:
        target = np.arctan2(wx, wz)
        facing = np.arctan2(-np.sin(self.player.yaw), -np.cos(self.player.yaw))
        d = target - facing
        return (d + np.pi) % (2 * np.pi) - np.pi


class BackroomsEnv(pufferlib.PufferEnv):
    def __init__(self, level: str = "lobby", num_sims: int = 16, seed: int = 0,
                 buf=None, fixed_seed: int | None = None, log_interval: int = 64):
        self.single_observation_space = gymnasium.spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.single_action_space = gymnasium.spaces.MultiDiscrete([3, 3, 3, 2])
        self.num_agents = num_sims
        super().__init__(buf)

        self.level = level
        self.fixed_seed = fixed_seed
        self.py_rng = random.Random(seed)
        self.log_interval = log_interval
        self._stats: list[tuple[float, int, float, float]] = []
        self.runs = [Run(level, self.py_rng, fixed_seed) for _ in range(num_sims)]

    def reset(self, seed=0):
        for i, run in enumerate(self.runs):
            run.observe(self.observations[i])
        return self.observations, []

    def step(self, actions):
        infos = []
        for i, run in enumerate(self.runs):
            reward, terminal, truncated, win, death = run.step(actions[i])
            self.rewards[i] = reward
            self.terminals[i] = terminal
            self.truncations[i] = truncated and not terminal
            if terminal or truncated:
                self._stats.append((run.ep_return, run.steps, float(win), float(death)))
                if len(self._stats) >= self.log_interval:
                    arr = np.array(self._stats)
                    infos.append({
                        "episode_return": float(arr[:, 0].mean()),
                        "episode_length": float(arr[:, 1].mean()),
                        "win_rate": float(arr[:, 2].mean()),
                        "death_rate": float(arr[:, 3].mean()),
                        # speedrun metric: mean win time in seconds, when any
                        "win_seconds": float(arr[arr[:, 2] > 0, 1].mean() * DT) if arr[:, 2].any() else 0.0,
                    })
                    self._stats.clear()
                self.runs[i] = run = Run(self.level, self.py_rng, self.fixed_seed)
            run.observe(self.observations[i])
        return self.observations, self.rewards, self.terminals, self.truncations, infos

    def close(self):
        pass

    def render(self):
        """ASCII top-down of run 0: walls, player P, stalker S, exit E."""
        run = self.runs[0]
        mz = run.maze
        pc = mz.world_to_cell(run.player.x, run.player.z)
        sc = mz.world_to_cell(run.stalker.x, run.stalker.z)
        lines = []
        for z in range(SIZE):
            row = []
            for x in range(SIZE):
                if (x, z) == (pc.x, pc.z):
                    row.append("P")
                elif run.stalker.active and (x, z) == (sc.x, sc.z):
                    row.append("S")
                elif (x, z) == (mz.exit.x, mz.exit.z):
                    row.append("E")
                else:
                    row.append("#" if mz.grid[z * SIZE + x] else ".")
            lines.append("".join(row))
        return "\n".join(lines)
