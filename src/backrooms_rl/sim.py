"""Headless port of the game sim: player movement + stalker AI.

Faithful to src/player/player.ts and src/entity/stalker.ts (hunt mode).
No rendering, no audio - just the state that decides whether you live.
The stalker's stochastic choices use the maze's shared RNG stream plus a
dedicated Python RNG for the bits the game draws from Math.random().
"""

import random
from dataclasses import dataclass

import numpy as np

from .maze import CELL, Cell, Maze

EYE_HEIGHT = 1.62
RADIUS = 0.42
WALK_SPEED = 3.1
SPRINT_SPEED = 5.3
STAMINA_MAX = 6.0

SIGHT_RANGE = 24.0
KILL_RANGE = 1.05


@dataclass(frozen=True)
class StalkerSpec:
    """Mirror of the game's StalkerSpec (hunt mode only - glimpse never kills)."""

    grace: float
    hunt_duration: float
    cooldown: float
    stalk_speed: float
    chase_speed: float
    watched_factor: float


# The three levels' hunt parameters, from src/story/levels.ts.
LEVEL_STALKERS = {
    "lobby": StalkerSpec(42, 90, 26, 2.7, 4.7, 0.32),
    "dark": StalkerSpec(6, 100000, 6, 3.4, 5.1, 0.5),
}

LEVEL_MAZES = {
    "lobby": dict(slab_count=430, pillar_chance=0.55),
    "maintenance": dict(slab_count=520, pillar_chance=0.35),
    "dark": dict(slab_count=380, pillar_chance=0.7),
}


class Player:
    def __init__(self, maze: Maze, yaw: float):
        cx, cz = maze.cell_center(maze.spawn)
        self.maze = maze
        self.x = cx
        self.z = cz
        self.yaw = yaw
        self.stamina = STAMINA_MAX
        self.speed_norm = 0.0

    def update(self, dt: float, forward: float, strafe: float, sprinting: bool, turn: float) -> None:
        self.yaw += turn * dt

        wants_sprint = sprinting and forward > 0
        if wants_sprint and self.stamina > 0:
            self.stamina = max(0.0, self.stamina - dt)
        else:
            self.stamina = min(STAMINA_MAX, self.stamina + dt * 0.7)
        exhausted = self.stamina <= 0.01
        speed = SPRINT_SPEED if (wants_sprint and not exhausted) else WALK_SPEED

        mag = (forward * forward + strafe * strafe) ** 0.5
        vx = vz = 0.0
        if mag > 0:
            nf, ns = forward / mag, strafe / mag
            sin, cos = np.sin(self.yaw), np.cos(self.yaw)
            vx = (-sin * nf + cos * ns) * speed
            vz = (-cos * nf - sin * ns) * speed

        self.x = self._resolve_axis(self.x + vx * dt, self.z, True)
        self.z = self._resolve_axis(self.z + vz * dt, self.x, False)
        self.speed_norm = (speed if mag > 0 else 0.0) / SPRINT_SPEED

    def forward_vec(self) -> tuple[float, float]:
        # three.js camera looks down -Z; the game moves forward as (-sin, -cos)
        return (-np.sin(self.yaw), -np.cos(self.yaw))

    def _resolve_axis(self, target: float, other: float, is_x: bool) -> float:
        px = target if is_x else other
        pz = other if is_x else target
        min_cx = int(np.floor((px - RADIUS) / CELL))
        max_cx = int(np.floor((px + RADIUS) / CELL))
        min_cz = int(np.floor((pz - RADIUS) / CELL))
        max_cz = int(np.floor((pz + RADIUS) / CELL))
        result = target
        for cz in range(min_cz, max_cz + 1):
            for cx in range(min_cx, max_cx + 1):
                if not self.maze.is_wall(cx, cz):
                    continue
                lo = (cx if is_x else cz) * CELL
                hi = lo + CELL
                perp_lo = (cz if is_x else cx) * CELL
                perp_hi = perp_lo + CELL
                if other + RADIUS <= perp_lo or other - RADIUS >= perp_hi:
                    continue
                if result + RADIUS > lo and result - RADIUS < hi:
                    result = lo - RADIUS if result < (lo + hi) / 2 else hi + RADIUS
        return result


class Stalker:
    """Hunt-mode stalker: dormant -> stalking -> chasing -> cooldown."""

    DORMANT, STALKING, CHASING, COOLDOWN = 0, 1, 2, 3

    def __init__(self, maze: Maze, spec: StalkerSpec, py_rng: random.Random):
        self.maze = maze
        self.spec = spec
        self.py_rng = py_rng
        self.state = self.DORMANT
        self.state_timer = spec.grace
        self.x = -100.0
        self.z = -100.0
        self.path: list[Cell] = []
        self.repath_timer = 0.0
        self.lost_sight_timer = 0.0
        self.elapsed = 0.0
        self.threat = 0.0
        self.killed = False

    @property
    def active(self) -> bool:
        return self.state in (self.STALKING, self.CHASING)

    def update(self, dt: float, px: float, pz: float, fwd_x: float, fwd_z: float) -> None:
        self.elapsed += dt
        self.state_timer -= dt

        if self.state in (self.DORMANT, self.COOLDOWN):
            self.threat = 0.0
            if self.state_timer <= 0:
                self._spawn(px, pz)
            return

        dx = px - self.x
        dz = pz - self.z
        dist = (dx * dx + dz * dz) ** 0.5
        has_los = self.maze.has_line_of_sight(self.x, self.z, px, pz)

        self.threat = max(0.0, min(1.0, 1 - dist / 30)) * (1.0 if self.state == self.CHASING else 0.7)

        if self.state == self.STALKING and has_los and dist < SIGHT_RANGE:
            self.state = self.CHASING
            self.lost_sight_timer = 0.0
        elif self.state == self.CHASING:
            if not has_los:
                self.lost_sight_timer += dt
                if self.lost_sight_timer > 7:
                    self.state = self.STALKING
            else:
                self.lost_sight_timer = 0.0

        if self.state_timer <= 0 and self.state == self.STALKING and dist > 22:
            self._despawn()
            return

        if dist < KILL_RANGE:
            self.killed = True
            return

        if dist > 1e-6:
            to_ex, to_ez = dx / dist, dz / dist
        else:
            to_ex = to_ez = 0.0
        watched = has_los and dist < 30 and (fwd_x * to_ex + fwd_z * to_ez) > 0.58

        self.repath_timer -= dt
        if self.repath_timer <= 0:
            self.repath_timer = 0.45 if self.state == self.CHASING else 1.2
            my_cell = self.maze.world_to_cell(self.x, self.z)
            player_cell = self.maze.world_to_cell(px, pz)
            if self.state == self.CHASING:
                target = player_cell
            else:
                target = self.maze.random_floor_near(player_cell, 2, 6) or player_cell
            self.path = self.maze.find_path(my_cell, target)

        ramp = min(1.3, (self.elapsed / 300) * 1.3)
        speed = (self.spec.chase_speed + ramp) if self.state == self.CHASING else self.spec.stalk_speed
        if watched:
            speed *= self.spec.watched_factor

        if self.path:
            nxt = self.path[0]
            tx = (nxt.x + 0.5) * CELL
            tz = (nxt.z + 0.5) * CELL
            mx = tx - self.x
            mz = tz - self.z
            md = (mx * mx + mz * mz) ** 0.5
            if md < 0.35:
                self.path.pop(0)
            else:
                step = min(speed * dt, md)
                self.x += (mx / md) * step
                self.z += (mz / md) * step
        elif self.state == self.CHASING and has_los and dist > 1e-6:
            step = speed * dt
            self.x += (dx / dist) * step
            self.z += (dz / dist) * step

    def _spawn(self, px: float, pz: float) -> None:
        player_cell = self.maze.world_to_cell(px, pz)
        for _ in range(40):
            cell = self.maze.random_floor_near(player_cell, 8, 14)
            if cell is None:
                continue
            cx, cz = self.maze.cell_center(cell)
            if self.maze.has_line_of_sight(cx, cz, px, pz):
                continue
            self.x, self.z = cx, cz
            self.state = self.STALKING
            self.state_timer = self.spec.hunt_duration
            self.path = []
            self.repath_timer = 0.0
            return
        self.state_timer = 5.0

    def _despawn(self) -> None:
        self.state = self.COOLDOWN
        self.state_timer = max(10.0, self.spec.cooldown - self.elapsed / 30)
        self.threat = 0.0
