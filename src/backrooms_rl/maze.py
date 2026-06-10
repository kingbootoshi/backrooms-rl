"""Exact Python port of the game's maze generator (src/world/maze.ts).

RNG consumption order matches the TS line for line, so a given seed produces
the identical grid, spawn, exit, and exit facing as the browser game.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from .rng import Rng, mulberry32, rand_int

SIZE = 64  # cells per side
CELL = 4.0  # meters per cell
WALL_H = 3.2

FLOOR = 0
WALL = 1

NEIGHBORS = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass(frozen=True)
class Cell:
    x: int
    z: int


class Maze:
    def __init__(self, seed: int, slab_count: int = 430, pillar_chance: float = 0.55):
        self.rng: Rng = mulberry32(seed)
        self.slab_count = slab_count
        self.pillar_chance = pillar_chance
        self.grid = np.zeros(SIZE * SIZE, dtype=np.uint8)
        self._generate()
        self.spawn = Cell(SIZE >> 1, SIZE >> 1)
        self._carve_spawn()
        self._enforce_connectivity()
        self.exit = self._pick_exit()
        self.exit_facing = self._pick_exit_facing()
        # RL extra: flood distances FROM the exit, for O(1) reward shaping.
        self.exit_dist = self._flood_distances(self.exit)

    # ---- queries -------------------------------------------------------------

    def is_wall(self, cx: int, cz: int) -> bool:
        if cx < 0 or cz < 0 or cx >= SIZE or cz >= SIZE:
            return True
        return self.grid[cz * SIZE + cx] == WALL

    @staticmethod
    def world_to_cell(wx: float, wz: float) -> Cell:
        return Cell(int(np.floor(wx / CELL)), int(np.floor(wz / CELL)))

    @staticmethod
    def cell_center(c: Cell) -> tuple[float, float]:
        return ((c.x + 0.5) * CELL, (c.z + 0.5) * CELL)

    def has_line_of_sight(self, ax: float, az: float, bx: float, bz: float) -> bool:
        dx = bx - ax
        dz = bz - az
        dist = (dx * dx + dz * dz) ** 0.5
        if dist < 1e-4:
            return True
        steps = int(np.ceil((dist / CELL) * 3))
        sx = dx / steps
        sz = dz / steps
        x, z = ax, az
        for _ in range(steps + 1):
            c = self.world_to_cell(x, z)
            if self.is_wall(c.x, c.z):
                return False
            x += sx
            z += sz
        return True

    def raycast(self, ox: float, oz: float, dx: float, dz: float, max_dist: float) -> float:
        """Distance to first wall along (dx, dz) from (ox, oz). DDA on the grid."""
        # normalize
        n = (dx * dx + dz * dz) ** 0.5
        if n < 1e-9:
            return max_dist
        dx, dz = dx / n, dz / n
        cx = int(np.floor(ox / CELL))
        cz = int(np.floor(oz / CELL))
        step_x = 1 if dx > 0 else -1
        step_z = 1 if dz > 0 else -1
        # distance along ray to next x/z cell boundary
        tx = ((cx + (step_x > 0)) * CELL - ox) / dx if dx != 0 else float("inf")
        tz = ((cz + (step_z > 0)) * CELL - oz) / dz if dz != 0 else float("inf")
        dtx = CELL / abs(dx) if dx != 0 else float("inf")
        dtz = CELL / abs(dz) if dz != 0 else float("inf")
        t = 0.0
        while t < max_dist:
            if tx < tz:
                t = tx
                tx += dtx
                cx += step_x
            else:
                t = tz
                tz += dtz
                cz += step_z
            if self.is_wall(cx, cz):
                return min(t, max_dist)
        return max_dist

    def find_path(self, frm: Cell, to: Cell) -> list[Cell]:
        if self.is_wall(to.x, to.z) or self.is_wall(frm.x, frm.z):
            return []
        start = frm.z * SIZE + frm.x
        goal = to.z * SIZE + to.x
        if start == goal:
            return []
        prev = np.full(SIZE * SIZE, -1, dtype=np.int32)
        q = deque([start])
        prev[start] = start
        grid = self.grid
        while q:
            cur = q.popleft()
            if cur == goal:
                break
            cx = cur % SIZE
            cz = cur // SIZE
            for ox, oz in NEIGHBORS:
                nx, nz = cx + ox, cz + oz
                if nx < 0 or nz < 0 or nx >= SIZE or nz >= SIZE:
                    continue
                ni = nz * SIZE + nx
                if prev[ni] != -1 or grid[ni] == WALL:
                    continue
                prev[ni] = cur
                q.append(ni)
        if prev[goal] == -1:
            return []
        path = []
        cur = goal
        while cur != start:
            path.append(Cell(cur % SIZE, cur // SIZE))
            cur = int(prev[cur])
        path.reverse()
        return path

    def random_floor_near(self, near: Cell, min_dist: float, max_dist: float) -> Cell | None:
        for _ in range(80):
            ang = self.rng() * np.pi * 2
            d = min_dist + self.rng() * (max_dist - min_dist)
            # JS Math.round semantics (floor(x + 0.5)), not Python banker's rounding
            x = int(np.floor(near.x + np.cos(ang) * d + 0.5))
            z = int(np.floor(near.z + np.sin(ang) * d + 0.5))
            if not self.is_wall(x, z):
                return Cell(x, z)
        return None

    # ---- generation ----------------------------------------------------------

    def _generate(self) -> None:
        g = self.grid
        for i in range(SIZE):
            g[i] = WALL
            g[(SIZE - 1) * SIZE + i] = WALL
            g[i * SIZE] = WALL
            g[i * SIZE + SIZE - 1] = WALL
        for _ in range(self.slab_count):
            horizontal = self.rng() < 0.5
            length = rand_int(self.rng, 2, 9)
            x0 = rand_int(self.rng, 1, SIZE - 2)
            z0 = rand_int(self.rng, 1, SIZE - 2)
            for i in range(length):
                x = x0 + i if horizontal else x0
                z = z0 if horizontal else z0 + i
                if 0 < x < SIZE - 1 and 0 < z < SIZE - 1:
                    g[z * SIZE + x] = WALL
        for z in range(2, SIZE - 2):
            for x in range(2, SIZE - 2):
                if x % 5 == 2 and z % 5 == 2 and self.rng() < self.pillar_chance:
                    g[z * SIZE + x] = WALL

    def _carve_spawn(self) -> None:
        for z in range(-1, 2):
            for x in range(-1, 2):
                self.grid[(self.spawn.z + z) * SIZE + (self.spawn.x + x)] = FLOOR

    def _enforce_connectivity(self) -> None:
        reachable = self._flood_distances(self.spawn)
        unreachable = (self.grid == FLOOR) & (reachable == -1)
        self.grid[unreachable] = WALL

    def _pick_exit(self) -> Cell:
        dist = self._flood_distances(self.spawn)
        mx = int(dist.max())
        threshold = int(np.floor(mx * 0.85))
        candidates = np.nonzero(dist >= threshold)[0]
        pick = int(candidates[rand_int(self.rng, 0, len(candidates) - 1)])
        return Cell(pick % SIZE, pick // SIZE)

    def _pick_exit_facing(self) -> Cell:
        for ox, oz in NEIGHBORS:
            if self.is_wall(self.exit.x + ox, self.exit.z + oz):
                return Cell(ox, oz)
        return Cell(1, 0)

    def _flood_distances(self, frm: Cell) -> np.ndarray:
        dist = np.full(SIZE * SIZE, -1, dtype=np.int32)
        start = frm.z * SIZE + frm.x
        dist[start] = 0
        q = deque([start])
        grid = self.grid
        while q:
            cur = q.popleft()
            cx = cur % SIZE
            cz = cur // SIZE
            for ox, oz in NEIGHBORS:
                nx, nz = cx + ox, cz + oz
                if nx < 0 or nz < 0 or nx >= SIZE or nz >= SIZE:
                    continue
                ni = nz * SIZE + nx
                if dist[ni] != -1 or grid[ni] == WALL:
                    continue
                dist[ni] = dist[cur] + 1
                q.append(ni)
        return dist
